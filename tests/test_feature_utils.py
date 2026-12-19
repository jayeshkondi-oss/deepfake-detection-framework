import json

import numpy as np
import pytest

from deepfake.training.feature_utils import (
    apply_temperature_array,
    best_threshold,
    binary_metrics,
    build_groups,
    fit_temperature,
    group_split,
    nll,
    roc_auc,
    source_of,
)


def test_auc_known_values():
    assert roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert roc_auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert roc_auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == pytest.approx(0.5)  # ties
    assert roc_auc([0.1, 0.9, 0.4, 0.6], [0, 1, 0, 1]) == 1.0
    assert np.isnan(roc_auc([0.1, 0.2], [1, 1]))


def test_auc_matches_bruteforce_on_random_data():
    rng = np.random.default_rng(0)
    s = np.round(rng.random(200), 1)           # many ties
    y = rng.integers(0, 2, 200)
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert roc_auc(s, y) == pytest.approx(brute)


def test_binary_metrics():
    m = binary_metrics([0.1, 0.4, 0.6, 0.9], [0, 0, 1, 1], 0.5)
    assert m["accuracy"] == 1.0 and m["recall_real"] == 1.0 and m["recall_fake"] == 1.0
    m = binary_metrics([0.9, 0.9, 0.1, 0.1], [0, 0, 1, 1], 0.5)
    assert m["accuracy"] == 0.0 and m["balanced_accuracy"] == 0.0


def test_source_and_groups(tmp_path):
    assert source_of("abc", 0) == "real"
    assert source_of("thb_x_1", 1) == "thb_fake"
    assert source_of("zzz", 1) == "other_fake"

    meta = {"r1.mp4": {"label": "REAL"},
            "f1.mp4": {"label": "FAKE", "original": "r1.mp4"},
            "f2.mp4": {"label": "FAKE", "original": "r1.mp4"}}
    p = tmp_path / "metadata.json"
    p.write_text(json.dumps(meta))
    g = build_groups(["r1", "f1", "f2", "thb_a_1"], [str(p)])
    assert g[0] == g[1] == g[2] == "r1" and g[3] == "thb_a_1"
    assert build_groups(["a", "b"]) == ["a", "b"]
    paired = build_groups(["dfdc_004", "dfdc_982", "dfdc_004_982", "dfdc_982_004",
                           "ff_004", "ff_982", "ff_004_982"])
    assert len(set(paired)) == 1


def test_group_split_never_separates_groups_and_is_balanced():
    rng = np.random.default_rng(0)
    labels, groups = [], []
    for k in range(80):                       # 80 real videos, each with 1-3 fakes
        labels.append(0); groups.append(f"g{k}")
        for _ in range(int(rng.integers(1, 4))):
            labels.append(1); groups.append(f"g{k}")
    labels = np.array(labels)

    train, val, test = group_split(labels, groups, seed=1)
    all_idx = np.concatenate([train, val, test])
    assert sorted(all_idx.tolist()) == list(range(len(labels)))        # partition

    where = {}
    for name, part in (("tr", train), ("va", val), ("te", test)):
        for i in part:
            where.setdefault(groups[i], set()).add(name)
    assert all(len(v) == 1 for v in where.values())                    # no leakage

    for part, frac in ((train, .70), (val, .15), (test, .15)):
        assert abs(len(part) / len(labels) - frac) < 0.06
        assert 0.15 < labels[part].mean() < 0.95                       # both classes present


def test_group_split_rejects_impossible():
    with pytest.raises(ValueError):
        group_split([0, 1], ["a", "b"], fractions=(0.5, 0.25, 0.25))


def test_extraction_skips_ff_aliases_only_when_matching_dfdc_file_exists(tmp_path):
    from extract_features import select_files

    for label, names in {
        "real": ("dfdc_004", "ff_004", "ff_005"),
        "fake": ("dfdc_004_982", "ff_004_982", "ff_005_999", "user_ai_upload_001"),
    }.items():
        folder = tmp_path / label
        folder.mkdir()
        for name in names:
            (folder / f"{name}.pt").touch()

    selected = select_files(tmp_path, None)
    assert [(label, path.stem) for path, label, _ in selected] == [
        ("real", "dfdc_004"), ("real", "ff_005"),
        ("fake", "dfdc_004_982"), ("fake", "ff_005_999"),
    ]


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 2, n)
    true_logit = (y * 2 - 1) * 1.0 + rng.normal(0, 1.5, n)             # noisy evidence
    overconf = 1 / (1 + np.exp(-true_logit * 4))                        # model 4x too sure
    t = fit_temperature(overconf, y)
    assert 3.0 < t < 5.5
    assert nll(apply_temperature_array(overconf, t), y) < nll(overconf, y)
    assert fit_temperature(1 / (1 + np.exp(-true_logit)), y) == pytest.approx(1.0, abs=0.25)


def test_best_threshold_finds_shifted_boundary():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(300), np.ones(300)].astype(int)
    p = np.r_[rng.uniform(0.0, 0.7, 300), rng.uniform(0.6, 1.0, 300)]
    thr = best_threshold(p, y)
    assert 0.55 <= thr <= 0.75
    assert best_threshold([0.2, 0.8], [0, 1]) == 0.5                   # tie -> 0.5

