// Run with: node tests/check_ui_uncertainty.js
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync('src/deepfake/web/templates/index.html', 'utf8');
const helper = html.match(/function showInconclusive\(threshPct\) \{[\s\S]*?\n        \}/);
const liveUpdate = html.match(/function updateVerdictForThreshold\(newThresh\) \{[\s\S]*?\n        \}/);
assert.ok(helper && liveUpdate, 'inconclusive display and live update functions exist');

const names = [
  'verdictBanner', 'verdictBadge', 'verdictTitle', 'verdictPill',
  'verdictPillText', 'verdictPrimaryLabel', 'verdictPrimaryVal',
  'whySection', 'whyIcon', 'whyTitle', 'whyVerdictPill',
];
const ui = Object.fromEntries(names.map(name => [name, {}]));
vm.runInNewContext(`${helper[0]}\n${liveUpdate[0]}\nupdateVerdictForThreshold(0.7)`, {
  ...ui,
  liveThresholdDisplay: {},
  quickThreshold: {},
  executiveSummaryText: {},
  currentResultData: { fake_pct: 45.36, threshold_pct: 50, uncertain: true },
  renderTimelineSegments() {},
  renderExtractedFramesGallery() {},
  updateLivePlaybackHUD() {},
});

assert.equal(ui.verdictBadge.textContent, 'INCONCLUSIVE');
assert.equal(ui.whyVerdictPill.textContent, 'INCONCLUSIVE — review warnings');
assert.match(ui.verdictPillText.textContent, /45\.36%.*below.*70%.*not a reliable verdict/);
assert.equal(ui.verdictPrimaryLabel.textContent, 'Model Fake Score');
