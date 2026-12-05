# HybSens — Underwater Image Enhancement

A standalone, CPU-only Gradio demo for the local **HybSensFast + Restormer** model. Upload an underwater photo, run enhancement, compare the result side by side or with a slider, and download the enhanced PNG.

The folder contains everything needed to run the demo: model source, an epoch 26 checkpoint, example photos, interface, and Docker configuration. No files from the parent project are needed. Python dependencies are downloaded during installation/build; model weights and examples are bundled for runtime use.

## Run with Docker

Install and start Docker Desktop using **Linux containers**, then run from this folder:

```sh
docker compose up --build -d
```

Open **http://localhost:7860**. The first build downloads Python dependencies and the CPU-only PyTorch wheel. No GPU or NVIDIA runtime is required.

```sh
docker compose logs -f
docker compose down
```

Alternatively:

```sh
docker build -t hybsens-demo .
docker run --rm -p 7860:7860 hybsens-demo
```

The container runs as a non-root user and exposes port 7860. For a Docker hosting service, build this directory and configure its HTTP port as 7860. Start with approximately 4 GB of available RAM and measure on the actual host; simultaneous image inference is limited to one request.

If the build reports `TLS handshake timeout` while contacting `auth.docker.io`, it has failed before building the application. Retry downloading the base image, then build again:

```sh
docker pull python:3.12-slim
docker compose up --build -d
```

FastAPI and Starlette are pinned in `requirements.txt` to the tested versions. Keep these pins when rebuilding: newer FastAPI releases introduced a telemetry dependency incompatibility observed during container startup.

## Run locally

Use **Python 3.12**. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe app.py
```

On Linux:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.txt
.venv/bin/python app.py
```

Open **http://127.0.0.1:7860**. Stop with Ctrl+C. Local runs bind to loopback by default; Docker binds to `0.0.0.0`.

## Using the demo

1. Click **Upload Image** to choose a JPG/PNG, or select one of the three bundled examples.
2. Select **256 px · Fast** or **512 px · Detailed**. This caps the longest edge; the aspect ratio is preserved, and smaller images are not enlarged.
3. Click **Enhance Image**. A processing state appears while the CPU runs the actual checkpoint.
4. Inspect the enhanced image or switch to **Comparison Slider**. The slider compares the resized input against the output at identical dimensions.
5. Download the result as PNG, or click **Clear** to start again.

Both preview panels show the same processing dimensions, with matching centering and aspect ratio. The original file is retained separately so changing the processing size always starts from the upload. The comparison slider clips two full-frame image layers on one shared canvas; moving the handle never resizes or shifts either layer. The output/download uses the selected processing resolution, not the full upload resolution. Timing includes image loading, preprocessing, and model inference; it excludes browser upload/download and PNG saving.

Uploads are limited to 20 MB and 20 megapixels. Small or odd-sized images are padded internally to satisfy the model, then cropped back. Temporary Gradio files are checked for cleanup every ten minutes once they are more than one hour old. Active download links can therefore expire. The demo does not maintain a permanent image history.

## Configuration

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `GRADIO_SERVER_NAME` | `127.0.0.1` locally; `0.0.0.0` in Docker | Bind address |
| `GRADIO_SERVER_PORT` | `7860` | HTTP port |
| `MAX_IMAGE_SIDE` | `512` | Initial processing option: 256 or 512 |
| `TORCH_NUM_THREADS` | `4` | CPU threads per inference |
| `MODEL_PATH` | `checkpoints/uw_epoch_26.pth` beside the source | Optional compatible checkpoint |
| `GRADIO_TEMP_DIR` | OS temporary directory / `hybsens` | Temporary uploads and results |

The model is loaded once at startup with `map_location="cpu"`, strict weight matching, evaluation mode, and inference mode. This demo does not train the model or calculate benchmark metrics. The epoch 26 file was selected because it is available in the source project; it is not claimed to be the best validation checkpoint.

## Publish the folder to Git

Create an empty repository on your Git hosting provider, then run **inside `hybsens-demo`**:

```sh
git init
git add .
git commit -m "Add CPU Gradio demo and Docker packaging"
git branch -M main
git remote add origin YOUR_REPOSITORY_URL
git push -u origin main
```

The approximately 7.6 MB checkpoint is intentionally included. `.venv`, caches, logs, and environment files are ignored. The original training folders and other checkpoints stay outside this repository. Replace the project/team text in `app.py` before submitting if desired.

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Checks load the real checkpoint on CPU, verify small/odd/thin images, EXIF rotation, invalid input handling, PNG output, streamed UI status, and Gradio construction. A live HTTP/API smoke check should also be performed when deploying. Docker build/runtime validation requires a running Docker engine.

## Files and credits

```text
app.py                   Gradio UI and interaction states
styles.css               Responsive ocean-blue theme
inference.py             CPU loading, preprocessing, inference
models/                  Local HybSensFast–Restormer architecture
checkpoints/             Bundled epoch 26 weights
assets/                  Local sample photos and attribution
tests/                   Inference and UI smoke tests
Dockerfile / compose.yaml
requirements*.txt
```

Model source was copied from the local `HybSensFast_Restormer/HybSensFast-Restormer/models` directory. The original CXH-Research MIT license is preserved in `LICENSE`; the local architecture includes Restormer modifications. The included checkpoint was copied from the local project's `checkpoints/uw_epoch_26.pth`.

Research reference: Guo et al., [Underwater Image Restoration Through a Prior Guided Hybrid Sense Approach and Extensive Benchmark Analysis](https://doi.org/10.1109/TCSVT.2025.3525593). Example image sources and public-domain declarations are recorded in [assets/ATTRIBUTION.md](assets/ATTRIBUTION.md).
