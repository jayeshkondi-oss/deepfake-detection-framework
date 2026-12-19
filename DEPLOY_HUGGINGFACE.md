# 100% Free Deployment: Hugging Face Spaces (Gradio + ZeroGPU 48GB VRAM)

> This guide is for the demo, not retraining. The current free ZeroGPU quota is
> too short for batch training. Use [kaggle_train.ipynb](kaggle_train.ipynb)
> for the free GPU training workflow. See the
> [ZeroGPU limits](https://huggingface.co/docs/hub/spaces-zerogpu).

This guide shows you how to deploy your **DeepForensics AI** framework to **Hugging Face Spaces** for **100% FREE** with **NVIDIA RTX PRO 6000 GPU acceleration (ZeroGPU)** and a permanent public HTTPS URL.

---

## Why Hugging Face Spaces with ZeroGPU?
| Feature | Hugging Face Spaces (ZeroGPU) | Render / Railway Free Tier |
| :--- | :--- | :--- |
| **Cost** | **100% Free Forever ($0)** | Paid after trial / limited credits |
| **Compute** | **NVIDIA RTX PRO 6000 (48 GB VRAM)** | 512 MB CPU (Crashes with Out-of-Memory) |
| **Model Size** | **Supports up to 50 GB** via Git LFS | Max 100 MB on GitHub |
| **Public URL** | Permanent `https://<user>-<space>.hf.space` | Sleeps or requires custom domain |
| **AI Agents** | Automatic `/agents.md` & MCP tool schema | Manual setup required |

---

## Option 1: 1-Click Automated Deploy (Recommended)

We have created an automated deployment script that creates the Space on your account and uploads the project along with the trained 982MB PyTorch weights (`best_model.pt`) using Hugging Face's Git LFS chunked uploader.

1. **Get your free Hugging Face Write Token**:
   - Go to [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
   - Click **Create new token** &rarr; Select Type: **Write** &rarr; Copy the token (`hf_...`).

2. **Run the 1-Click Deployer**:
   - Double-click `deploy_to_huggingface.bat` in this folder (or run `.venv\Scripts\python.exe deploy_to_hf.py` in PowerShell/terminal).
   - Paste your token when prompted.
   - Enter your desired Space name (e.g. `deepforensics-detector`).

3. **Done!** The script creates the Space and uploads all files and models.
   - Hugging Face will boot the application within 30-60 seconds.
   - Your live public app will be available at:
     `https://<username>-deepforensics-detector.hf.space`

---

## Option 2: Manual Space Creation via Browser

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. Configure your Space:
   * **Space name**: `deepforensics-detector`
   * **License**: `MIT`
   * **Space SDK**: **Gradio**
   * **Space Hardware**: **ZeroGPU (NVIDIA RTX 6000 48GB - Free)**
   * **Visibility**: **Public**
3. Click **Create Space**.
4. In your terminal, run:
   ```bash
   git remote add hf https://huggingface.co/spaces/<your-username>/deepforensics-detector
   git push hf main --force
   ```

---

## Running Locally

If you want to run the full FastAPI web dashboard locally:
```bash
.venv\Scripts\python.exe -m uvicorn fastapi_app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

To run the Gradio interface locally:
```bash
.venv\Scripts\python.exe app.py
```
