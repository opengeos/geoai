# QGIS Plugin for GeoAI

[![QGIS](https://img.shields.io/badge/QGIS-plugin-orange.svg)](https://plugins.qgis.org/plugins/geoai)
[![image](https://img.shields.io/badge/YouTube-Tutorials-red)](https://www.youtube.com/playlist?list=PLAxJ4-o7ZoPcvENqwaPa_QwbbkZ5sctZE)
[![DOI](https://joss.theoj.org/papers/10.21105/joss.09605/status.svg)](https://doi.org/10.21105/joss.09605)

A [QGIS plugin](https://plugins.qgis.org/plugins/geoai) that brings the [geoai](https://github.com/opengeos/geoai) models into dockable panels (Tree Segmentation, Water Segmentation, Change Detection, Moondream VLM, Segment Anything, Semantic Segmentation, Instance Segmentation, and AI Processing Monitor) and a native **QGIS Processing Toolbox Provider** so you can keep QGIS as your main workspace while running GeoAI models interactively, in batch, or inside the Graphical Modeler. It supports QGIS 3.28+ and QGIS 4.0 (PyQt6) on Linux, Windows, and macOS. For better performance, it is recommended to use a GPU with CUDA support. Apple Silicon users can use the Apple MPS backend for GPU acceleration. If no GPU is available, the plugin will run on CPU.

!!! example "Related Examples"
    - [QGIS Processing Provider](examples/qgis_processing_provider.md)

## Quick Start

- Install the QGIS plugin from the QGIS Plugin Manager. Alternatively, you can download the plugin from [here](https://qgis.gishub.org/plugins/geoai.zip) and install it manually.
- Enable the GeoAI plugin in QGIS.
- Open an AI tool panel (such as **Semantic Segmentation**, **Segment Anything**, or **Moondream**); the built-in installer will guide you through one-click dependency setup.
- Try the sample datasets below.

## Video Tutorials

### Installation Tutorial

You can follow this [video tutorial](https://youtu.be/L90id_ESQME) to install the GeoAI QGIS Plugin on Linux and Windows:

[![installation](https://github.com/user-attachments/assets/3cda92c0-4de9-4cad-81c8-ddb3c790be91)](https://youtu.be/L90id_ESQME)

### Usage Tutorial

Check out this [short video demo](https://youtu.be/Esr_e6_P1is) and [full video tutorial](https://youtu.be/8-OhlqeoyiY) on how to use the GeoAI plugin in QGIS.

[![demo](https://github.com/user-attachments/assets/5aabc3d3-efd1-4011-ab31-2b3f11aab3ed)](https://youtu.be/8-OhlqeoyiY)

## Requirements

- QGIS 3.28 or later, including **QGIS 4.0 (PyQt6)** dual compatibility
- Python 3.12+ (Built-in Dependency Installer recommended; Pixi optional for custom CUDA setups)
- PyTorch (CUDA for NVIDIA GPUs, Apple MPS for Apple Silicon, or CPU fallback)
- `geoai-py`, `segment-geospatial` (`samgeo`), `deepforest`, `omniwatermask`, and `torchange` packages (installed automatically by the Built-in Dependency Installer)

## Features

Each tool lives inside a dockable panel that can be attached to either side of the QGIS interface, so you can keep layers, maps, and models visible simultaneously.

### Tree Segmentation Panel (DeepForest)

- **Model Tab**: Load pretrained [DeepForest](https://deepforest.readthedocs.io) models from Hugging Face for tree crown, bird, livestock, nest, and dead tree detection
- **Predict Tab**: Run predictions on single images or large geospatial tiles with configurable patch size, overlap, IoU threshold, and score filtering
- **Output Tab**: Save detection results as georeferenced vector (GeoPackage, Shapefile, GeoJSON) or raster (GeoTIFF), and export training data in COCO or YOLO format

### Water Segmentation Panel (OmniWaterMask)

- **Water Body Detection**: Automated water body segmentation from satellite and aerial imagery using the [OmniWaterMask](https://github.com/DPIRD-DMA/OmniWaterMask) model
- **Band Configuration**: Configurable band ordering for multispectral images (RGBN, BGRN, etc.)
- **Patch-based Inference**: Sliding window inference with configurable patch size, overlap, and batch size
- **OSM Integration**: Optional OpenStreetMap data for refinement (water features, buildings, roads)
- **Output Options**: Save results as raster (GeoTIFF) or vector (GeoPackage, Shapefile) with optional smoothing and minimum polygon size filtering

### Change Detection Panel (AnyChange and ChangeStar)

- **Method Selection**: Detect general changes with training-free [AnyChange](https://github.com/Z-Zheng/pytorch-change-models), or building changes with [ChangeStar](https://github.com/Z-Zheng/ChangeStar)
- **Threshold Control**: Set the AnyChange angle manually or automatically; configure the ChangeStar probability threshold, model, tile size, and overlap
- **Output Options**: Save the change mask as raster (GeoTIFF) and, optionally, one polygon per detected change (GeoPackage, GeoJSON, Shapefile)

!!! warning "ChangeStar weights are non-commercial"
    The `EVER-Z/Changen2-ChangeStar1x256` weights used by ChangeStar are licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and are restricted to non-commercial use.

### Moondream Vision-Language Model Panel

- **Caption**: Generate descriptions of geospatial imagery (short, normal, or long)
- **Query**: Ask questions about images using natural language
- **Detect**: Detect and locate objects with bounding boxes
- **Point**: Locate specific objects with point markers

### Segment Anything Panel (SamGeo)

- **Model Tab**: Load SAM3 with configurable backend and device settings
- **Text Tab**: Segment objects using text prompts (e.g., "tree", "building", "road")
- **Interactive Tab**: Segment using point prompts (foreground/background) or box prompts drawn on the map
- **Batch Tab**: Process multiple points interactively or from vector files/layers
- **Output Tab**: Save results as raster (GeoTIFF) or vector (GeoPackage, Shapefile) with optional regularization (orthogonalize polygons, filter by minimum area)

### Semantic Segmentation Panel (Combined Training & Inference)

- **Tab 1 - Create Training Data**: Export GeoTIFF tiles from raster and vector data
- **Tab 2 - Train Models**: Train custom segmentation models (U-Net, DeepLabV3+, FPN, etc.)
- **Tab 3 - Run Inference**: Apply trained models to new imagery and vectorize results. Vector outputs can optionally be smoothed or simplified for immediate use in GIS workflows.

### Instance Segmentation Panel (Mask R-CNN)

- **Tab 1 - Create Training Data**: Export GeoTIFF tiles from raster and vector data with instance-level masks in PASCAL_VOC format, with configurable tile size, stride, and buffer radius
- **Tab 2 - Train Models**: Train Mask R-CNN instance segmentation models with configurable number of channels, classes, batch size, epochs, learning rate, and validation split
- **Tab 3 - Run Inference**: Apply trained Mask R-CNN models to new imagery and vectorize results with optional smoothing

### Accuracy Assessment Panel (Raster & Vector)

- **Raster Tab**: Evaluate predicted classification rasters against ground-truth layers with configurable band, class count/names, `ignore_index`, boundary tolerance (`Boundary F1/IoU`), and optional probability raster (`ECE`)
- **Vector Tab**: Evaluate predicted polygons against ground-truth vector layers with configurable IoU threshold, optional class fields, Hausdorff boundary distance, and optional styled `TP`/`FP`/`FN` diagnostic layer loaded onto the map
- **Export**: View summary metrics, per-class tables, and the confusion matrix in the panel and export results directly to **JSON** or **CSV**

### AI Processing Monitor Panel

- **Unified Cross-Panel Task Tracking**: Open **GeoAI → AI Processing Monitor** to observe tasks across all 8 GeoAI dock panels (Tree Segmentation, Water Segmentation, Change Detection, Moondream VLM, Segment Anything, Semantic Segmentation, Instance Segmentation, and Accuracy Assessment) as well as native **QGIS Processing Toolbox** algorithms without blocking the QGIS map canvas
- **Lifecycle and Progress**: Displays task states (`QUEUED`, `RUNNING`, `COMPLETED`, `FAILED`, `CANCELLED`), monotonic elapsed time, start and end timestamps, percentage progress bars when reported by workers, and indeterminate progress indicators for message-only operations
- **Live Worker GPU/VRAM Telemetry and Cancellation**: Reports real-time GPU memory (`allocated`, `reserved`, `peak_allocated`, and total VRAM) plus worker process RAM directly from the isolated subprocess worker, categorizes failures with preserved technical tracebacks, supports cooperative cancellation via the **Cancel Task** button, and lets you remove finished entries with **Clear finished**

### QGIS Processing Toolbox Provider

- **Native Processing Integration (`GeoAIProcessingProvider`)**: Registered automatically with QGIS (`hasProcessingProvider=yes`, provider ID `geoai`), exposing 15 algorithms across seven groups (**Deep Learning**, **Vector Post-processing**, **Training Data**, **Accuracy Assessment**, **SAR**, **Time Series**, and **Pansharpening**) directly inside the **Processing Toolbox**
- **Graphical Modeler, Batch Processing, and PyQGIS**: Chain GeoAI algorithms with native QGIS, GDAL, and GRASS tools in the Graphical Modeler, run them in Batch Processing mode, or invoke them from the QGIS Python Console with `processing.run("geoai:...", ...)`
- **Isolated Subprocess Execution and Unified Monitoring**: Every Processing algorithm executes inside the managed GeoAI virtual environment subprocess (`~/.qgis_geoai/`), forwards progress and cancellation to `QgsProcessingFeedback`, and appears automatically in the **AI Processing Monitor** panel

### Isolated Managed Subprocess Architecture

- **Clean Process Isolation**: AI panels run model loading, inference, and training-tile export inside isolated worker subprocesses launched from the managed virtual environment (`~/.qgis_geoai/`) instead of importing PyTorch directly into the QGIS host process
- **Conflict Prevention**: Prevents PyTorch and OpenMP runtime collisions (such as `OMP: Error #15` aborts in conda-forge QGIS on macOS) and native library incompatibilities between QGIS and deep learning packages while keeping the desktop interface responsive

### GPU Memory Management

- **Clear GPU Memory**: Release GPU memory and clear CUDA cache for all loaded models

## Installation

There are two ways to set up the GeoAI plugin dependencies:

- **Option A - Built-in Dependency Installer** (simple, recommended for most users): The plugin includes a one-click installer that automatically creates an isolated Python environment at `~/.qgis_geoai/` and installs all required AI packages. See [Built-in Dependency Installer](#built-in-dependency-installer) below.
- **Option B - Pixi Environment** (advanced, recommended for GPU/CUDA users): Manually create a Pixi environment with full control over PyTorch and CUDA versions. See [Set up the environment with Pixi](#1-set-up-the-environment-with-pixi) below.

### Built-in Dependency Installer

Starting with v1.0.0, the GeoAI plugin includes a built-in dependency installer that handles all setup automatically. When you first open any GeoAI panel, the plugin detects whether the required AI packages are installed. If not, it shows a setup panel that:

- Detects your GPU (NVIDIA CUDA or Apple MPS) and configures PyTorch accordingly
- Creates an isolated Python virtual environment at `~/.qgis_geoai/`
- Installs all required packages (PyTorch, geoai, samgeo, deepforest, omniwatermask, torchange, transformers) with a single click
- Shows real-time progress during installation

![dependency installer](https://github.com/user-attachments/assets/d9021180-2ed6-461c-a30e-3b796dea9317)

Simply click **Install Dependencies** and wait for the installation to complete. Once finished, the GeoAI panels will be ready to use. This is a one-time setup.

**Custom installation location:** If you cannot write to `~/.qgis_geoai/` (e.g., in corporate environments with restricted home directories), set the `GEOAI_CACHE_DIR` environment variable to a writable directory before launching QGIS:

```bash
# Linux/macOS
export GEOAI_CACHE_DIR=/path/to/writable/directory

# Windows (Command Prompt)
set GEOAI_CACHE_DIR=D:\geoai_cache

# Windows (PowerShell)
$env:GEOAI_CACHE_DIR = "D:\geoai_cache"
```

**Note:** If you need precise control over CUDA versions or want to use the latest PyTorch builds, use the Pixi-based installation below instead.

### 1. Set up the environment with Pixi

Installing the GeoAI QGIS plugin can be challenging due to the complicated pytorch/cuda dependencies. Conda or mamba might take a while to resolve the dependencies, while pip might fail to install the dependencies properly. It is recommended to use [pixi](https://pixi.prefix.dev/latest) to install the dependencies to avoid these issues.

#### 1) Install Pixi

#### Linux/macOS (bash/zsh)

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

Close and re-open your terminal (or reload your shell) so `pixi` is on your `PATH`. Then confirm:

```bash
pixi --version
```

#### Windows (PowerShell)

Open **PowerShell** (preferably as a normal user, Admin not required), then run:

```powershell
powershell -ExecutionPolicy Bypass -c "irm -useb https://pixi.sh/install.ps1 | iex"
```

Close and re-open PowerShell, then confirm:

```powershell
pixi --version
```

---

#### 2) Create a Pixi project

Navigate to a directory where you want to create the project and run:

```powershell
pixi init geo
cd geo
```

---

#### 3) Configure `pixi.toml`

Open `pixi.toml` in the `geo` directory and replace its contents with the following depending on your system.

If you have a NVIDIA GPU with CUDA, run `nvidia-smi` to check the CUDA version.

> **Note:** QGIS is pinned to `3.44.*` on purpose. Do not lower it to `3.42.*`:
> with the dependencies below, that pin resolves to QGIS 3.42.2 (3.42.3 conflicts
> with the rest of the stack), and 3.42.2 shipped a Windows regression that makes
> saving any `.qgz` project fail with "Unable to perform zip"
> ([QGIS #61560](https://github.com/qgis/QGIS/issues/61560), fixed by
> [QGIS #61567](https://github.com/qgis/QGIS/pull/61567)). qgis.org reissued its
> 3.42.2 Windows installer with the fix, but conda-forge builds 3.42.2 from the
> original release, so the broken code is what you get. The bug is in QGIS itself
> and is unrelated to this plugin.
>
> If you already created the environment and hit this, update QGIS in place:
>
> ```bash
> cd geo
> pixi update qgis
> ```
>
> Check **Help → About** to confirm you are off 3.42.2. Until you can update,
> save with *Save As* → **QGIS Project File (\*.qgs)**; `.qgs` is uncompressed
> XML and never touches the zip path, so it is unaffected.

- For GPU with CUDA 12.x:

```toml
[workspace]
channels = ["https://prefix.dev/conda-forge"]
name = "geo"
platforms = ["linux-64", "win-64"]

[system-requirements]
cuda = "12.0"

[dependencies]
python = "3.12.*"
pytorch-gpu = ">=2.7.1,<3"
qgis = "3.44.*"
pyqt = "5.15.*"
geoai = ">=0.27.0"
segment-geospatial = ">=1.2.0"
sam3 = ">=0.1.0.20251211"
libopenblas = ">=0.3.30"
```

- For GPU with CUDA 13.x:

```toml
[workspace]
channels = ["https://prefix.dev/conda-forge"]
name = "geo"
platforms = ["linux-64", "win-64"]

[system-requirements]
cuda = "13.0"

[dependencies]
python = "3.12.*"
pytorch-gpu = ">=2.7.1,<3"
qgis = "3.44.*"
pyqt = "5.15.*"
geoai = ">=0.27.0"
segment-geospatial = ">=1.2.0"
sam3 = ">=0.1.0.20251211"
libopenblas = ">=0.3.30"
```

- For CPU:

```toml
[workspace]
channels = ["https://prefix.dev/conda-forge"]
name = "geo"
platforms = ["linux-64", "win-64"]

[dependencies]
python = "3.12.*"
pytorch-cpu = ">=2.7.1,<3"
qgis = "3.44.*"
pyqt = "5.15.*"
geoai = ">=0.27.0"
segment-geospatial = ">=1.2.0"
sam3 = ">=0.1.0.20251211"
libopenblas = ">=0.3.30"
```

---

#### 4) Install the environment

From the `geo` folder:

```powershell
pixi install
```

This step may take several minutes on first install depending on your internet connection and system.

---

#### 5) Verify PyTorch + CUDA

If you have a NVIDIA GPU with CUDA, run the following command to verify the PyTorch + CUDA installation:

```powershell
pixi run python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'))"
```

Expected output should be like this:

- `PyTorch: 2.9.1`
- `CUDA available: True`
- `GPU: NVIDIA RTX 4090`

If CUDA is `False`, check:

- `nvidia-smi` works in PowerShell
- NVIDIA driver is up to date

---

#### 6) Install DeepForest

DeepForest is not included in the GeoAI package, so you need to install it manually.

```bash
pixi run pip install deepforest
```

DeepForest might downgrade numpy to 1.26.4. You can use the following command to upgrade numpy to the latest version:

```bash
pixi run pip install -U numpy transformers
```

#### Request access to SAM 3

SAM 3 is hosted in a gated Hugging Face repository. Request access at <https://huggingface.co/facebook/sam3>, then authenticate from the Pixi project folder (the panel's **Log in** button needs the plugin-managed environment from Option A, so Pixi-only installs use the command line):

```bash
pixi run hf auth login
```

After authentication, you can download the SAM 3 model from Hugging Face:

```bash
pixi run hf download facebook/sam3
```

See [Hugging Face Authentication (SAM 3)](#hugging-face-authentication-sam-3) for token requirements and troubleshooting.

**Important Note**: The `meta` backend for SAM 3 requires an NVIDIA GPU with CUDA support ([source](https://github.com/facebookresearch/sam3/issues/164)). On CPU-only systems and Apple Silicon (MPS), use the `transformers` backend (the plugin selects `transformers` automatically when CUDA is unavailable). Note that text prompts, tiled text prompts, and box prompts work with `transformers`, while interactive point prompts require the `meta` backend with CUDA.

### 2. Install the QGIS plugin

Option A: use QGIS Plugin Manager (recommended):

GeoAI is available as a QGIS plugin in the official [QGIS plugin repository](https://plugins.qgis.org/plugins/geoai). To install:

1. Launch QGIS: `pixi run qgis`
2. Go to `Plugins` → `Manage and Install Plugins...`
3. Switch to the `All` tab, search for `GeoAI`, select it, and click `Install Plugin`

![](https://github.com/user-attachments/assets/b31d1d13-27ff-420a-84ab-9cc82ade9a8e)

If you encounter an error message like this after installing the plugin, click **Close** to dismiss the dialog. Next, in the QGIS Plugin Manager on the **Installed** tab, toggle the checkbox next to the **GeoAI** plugin to enable it. If the error dialog appears again, close it once more, then restart QGIS to reload the plugin. After restarting, the GeoAI plugin should appear in the QGIS toolbar.

![](https://github.com/user-attachments/assets/cb1be4f9-eaba-4c0c-9c48-f209d39b2d71)

Option B: use the helper script:

```bash
git clone https://github.com/opengeos/geoai.git
cd geoai/qgis_plugin
python install.py
```

This copies the plugin into the `default` profile of every QGIS major version whose settings directory exists (`QGIS4` and `QGIS3`; use `--profile NAME` for another profile). If QGIS 4 has not been launched yet so its settings directory does not exist, launch QGIS 4 once first or pass `--plugin-dir /path/to/plugins` explicitly (if neither settings directory exists, the script falls back to the QGIS 3 path). Re-run after pulling updates. Remove with (passing the same `--profile NAME` or `--plugin-dir DIR` flag if you used one during installation):

```bash
python install.py --remove
```

Option C: manual copy:

- Copy the `qgis_plugin/geoai` folder to your QGIS plugins directory:
    - Linux: `~/.local/share/QGIS/QGIS3/profiles/default/python/plugins/`
    - Windows: `C:\Users\<username>\AppData\Roaming\QGIS\QGIS3\profiles\default\python\plugins\`
    - macOS: `~/Library/Application Support/QGIS/QGIS3/profiles/default/python/plugins/`
    - QGIS 4 uses `QGIS4` instead of `QGIS3` in these paths.

### 3. Enable in QGIS

Launch QGIS: `pixi run qgis`

QGIS → `Plugins` → `Manage and Install Plugins...` → enable `GeoAI`. After updates, toggle the plugin off/on or restart QGIS to reload.

![](https://github.com/user-attachments/assets/1b6dab14-311d-4f62-85aa-1faed73ead5b)

## Hugging Face Authentication (SAM 3)

SAM 3 lives in a [gated Hugging Face repository](https://huggingface.co/facebook/sam3), so the plugin cannot download it until you authenticate. If you try to load SAM 3 without doing so, the model fails with an error saying you do not have access to the gated repo. SAM 1 and SAM 2 are not gated and need no authentication.

### Request access

Fill out the access form at <https://huggingface.co/facebook/sam3> while logged in to your Hugging Face account. Approval is not instant. Before continuing, revisit that page and confirm you see a banner stating that you have been granted access rather than the request form (having a token is not the same as having access).

### Create an access token

Go to <https://huggingface.co/settings/tokens> and create a token:

- A token of type **Read** works as-is.
- If you create a **Fine-grained** token instead, you must check **Read access to contents of all public gated repos you can access**. Without that permission, the download fails with the same gated-repo error even after your access request is approved.

### Authenticate

#### Easiest: log in from the Segment Anything panel (built-in installer only)

If you installed the dependencies with the built-in installer (Option A), open the **Segment Anything** panel, go to the **Model** tab and find the **Hugging Face** group. Paste your token in the token field (it is masked) and click **Log in**. The plugin saves the token with the plugin-managed Python environment, exactly like `hf auth login` would, and shows the account name once it works. The token is not stored in the QGIS project or written to the QGIS log. Then click **Load Model** again; no restart is needed. This works on every platform and is the simplest option on Windows.

The panel login needs the plugin-managed environment. If you installed only through Pixi (Option B), the panel reports that the dependencies are missing; log in from the command line instead, as described [below](#if-you-used-the-pixi-environment-option-b).

If `HF_TOKEN` is set in the environment QGIS was started from, it normally takes priority over a saved token. After a successful panel login the plugin ignores `HF_TOKEN` for the rest of that QGIS session, so the next model load uses the token you just saved.

If loading SAM 3 fails because access is denied, the panel tells you so and points you back to this field. If login succeeds but loading still fails, check that your access request on <https://huggingface.co/facebook/sam3> has been approved and, for fine-grained tokens, that the gated-repo permission above is enabled.

#### From the command line

The `hf` command is installed inside the plugin's Python environment, not on your system `PATH`. Running a bare `hf auth login` in a terminal fails with `'hf' is not recognized...` (Windows) or `command not found` (Linux/macOS) no matter which directory you are in. Use the method that matches how you installed the dependencies.

##### If you used the built-in dependency installer (Option A)

Call `hf` by its full path inside the managed environment at `~/.qgis_geoai/`. The environment folder is named after your QGIS Python version (for example, `venv_py3.12`); to see the exact path, use `GeoAI` menu → `Generate Diagnostics Report...` and look for **Virtual environment path**.

Windows (PowerShell, any directory):

```powershell
# List the environment folder name (e.g. venv_py3.12)
Get-ChildItem "$env:USERPROFILE\.qgis_geoai" -Filter "venv_py*"

# Authenticate, substituting the folder name from above
& "$env:USERPROFILE\.qgis_geoai\venv_py3.12\Scripts\hf.exe" auth login
```

Linux/macOS:

```bash
ls ~/.qgis_geoai            # e.g. venv_py3.12
~/.qgis_geoai/venv_py3.12/bin/hf auth login
```

Paste your token when prompted, then restart QGIS.

##### If you used the Pixi environment (Option B)

Run this from the Pixi project folder (the `geo` directory you created):

```bash
pixi run hf auth login
```

Optionally pre-download the model so the first run does not stall:

```bash
pixi run hf download facebook/sam3
```

#### Alternative: use an environment variable

Both installation methods pass the QGIS process environment through to the model process, so you can skip the CLI by setting `HF_TOKEN`. The catch is that the variable must exist in the environment that *launches* QGIS:

```powershell
# Windows (PowerShell) - persists for future sessions
setx HF_TOKEN "hf_your_token_here"
```

```bash
# Linux/macOS
export HF_TOKEN=hf_your_token_here
```

- On Windows, launch QGIS *after* running `setx`; an already-running QGIS will not pick it up.
- On Linux/macOS, exporting in `~/.bashrc` or `~/.zshrc` only covers QGIS started from a terminal in that shell. Desktop shortcuts and application launchers do not read shell startup files, so either start QGIS from that terminal or set the variable somewhere your desktop session reads it (for example `~/.profile` or `~/.config/environment.d/` on Linux, or `launchctl setenv HF_TOKEN <token>` on macOS).

If that is awkward, prefer the panel's **Log in** button or `hf auth login` above. By default they write the token to `~/.cache/huggingface/token`, which is read no matter how QGIS was started. If `HF_HOME` or `HF_TOKEN_PATH` is set, the token is stored in that location instead, so the panel, the `hf` command and every later QGIS launch must use the same Hugging Face cache settings to find it.

**Important Note**: The `meta` backend for SAM 3 requires an NVIDIA GPU with CUDA support ([source](https://github.com/facebookresearch/sam3/issues/164)). On CPU-only systems and Apple Silicon (MPS), use the `transformers` backend (the plugin selects `transformers` automatically when CUDA is unavailable). Note that text prompts, tiled text prompts, and box prompts work with `transformers`, while interactive point prompts require the `meta` backend with CUDA.

## Usage

### Tree Segmentation Panel (DeepForest)

The Tree Segmentation panel provides object detection in remote sensing imagery using pretrained deep learning models from the [DeepForest](https://deepforest.readthedocs.io) library.

#### Supported Pretrained Models

| Model                | Hugging Face ID                       | Description                                  |
| -------------------- | ------------------------------------- | -------------------------------------------- |
| Tree Crown Detection | `weecology/deepforest-tree`           | Detect individual tree crowns in RGB imagery |
| Bird Detection       | `weecology/deepforest-bird`           | Detect birds in aerial/satellite imagery     |
| Livestock Detection  | `weecology/deepforest-livestock`      | Detect livestock in aerial imagery           |
| Nest Detection       | `weecology/everglades-nest-detection` | Detect bird nests in Everglades imagery      |
| Dead Tree Detection  | `weecology/cropmodel-deadtrees`       | Detect dead trees in forest imagery          |

Sample dataset:
    - [OSBS-029.tif](https://data.source.coop/opengeos/geoai/OSBS-029.tif)

Steps:

1. Click the **Tree Segmentation** button in the GeoAI toolbar (or `GeoAI` menu → `Tree Segmentation`)
2. In the **Model** tab:
    - Select a pretrained model from the dropdown (e.g., Tree Crown Detection)
    - Configure device (auto, cuda, cpu)
    - Click "Load Model" to download and initialize the model
    - Select a raster layer or browse for an image file and click "Set Image from Layer" or "Set Image from File"

    ![](https://github.com/user-attachments/assets/a4b0c1d2-85e0-442d-9574-919f4bc59c67)

3. In the **Predict** tab:
    - Choose prediction mode:
        - **Single Image**: Predict on the entire image at once (best for small images)
        - **Large Tile**: Split large geospatial tiles into overlapping patches for prediction
    - When a large image is selected, the panel shows the pixel dimensions and recommends **Large Tile** mode for high-resolution imagery.
    - For Large Tile mode, configure:
        - **Patch Size**: Size of each prediction window (default 400px; experiment with 400-800 for 0.1m data)
        - **Patch Overlap**: Overlap between adjacent patches (default 0.25)
        - **IoU Threshold**: Overlap threshold for suppressing duplicate detections (default 0.15)
        - **Dataloader Strategy**: Memory management strategy (single, batch, or window)
    - Set the **Score Threshold** to filter low-confidence detections (default 0.3)
    - Click "Run Prediction"

    ![](https://github.com/user-attachments/assets/200782fe-290d-4882-9b8d-4dcaeafad1b0)

    ![](https://github.com/user-attachments/assets/3523f9d7-a8d4-4b9e-839b-6616730dd452)

4. In the **Output** tab:
    - Select output format:
        - **Vector**: GeoPackage, Shapefile, or GeoJSON (saves bounding boxes as polygons with score and label attributes)
        - **Raster**: GeoTIFF (rasterizes bounding boxes onto the source raster)
    - Click "Save Results" to export
    - To export training data for model fine-tuning:
        - Select **PASCAL_VOC**, **COCO**, or **YOLO** format
        - Choose an output directory
        - Click "Export Training Data"

    ![](https://github.com/user-attachments/assets/4a0ef60a-fb1f-4084-a65c-34b886c9ef01)

### Water Segmentation Panel (OmniWaterMask)

The Water Segmentation panel provides water body segmentation using [OmniWaterMask](https://github.com/DPIRD-DMA/OmniWaterMask), a sensor-agnostic tool that combines deep learning, NDWI calculations, and OpenStreetMap reference data to detect water bodies in satellite and aerial imagery.

Sample dataset: [S2A-L2A-20190318-N0211-R061-6Bands-S2.tif](https://data.source.coop/opengeos/geoai/S2A-L2A-20190318-N0211-R061-6Bands-S2.tif)

Steps:

1. Click the **Water Segmentation** button in the GeoAI toolbar (or `GeoAI` menu → `Water Segmentation`)
2. Select a raster layer or browse for an image file
3. Configure band ordering to match your imagery (e.g., RGBN for 4-band imagery)
4. Configure inference parameters:
    - **Patch Size**: Size of the sliding window for inference (default 512)
    - **Overlap Size**: Overlap between adjacent patches (default 256)
    - **Batch Size**: Number of patches to process in parallel
    - **Device**: auto, cuda, cpu, or mps
    - **Precision**: Inference precision (float32, float16, bfloat16)
5. Optionally enable OSM integration:
    - **Use OSM Water**: Incorporate OpenStreetMap water features
    - **Use OSM Buildings**: Use building footprints to refine results
    - **Use OSM Roads**: Use road data to refine results
6. Configure output options:
    - **Output Raster**: Path for the water mask GeoTIFF
    - **Output Vector**: Path for vectorized water polygons (GeoPackage or Shapefile)
    - **Min Size**: Minimum polygon area in pixels to filter small artifacts
    - **Smooth**: Enable polygon smoothing with configurable iterations
7. Click "Run" to start water segmentation

### Change Detection Panel (AnyChange and ChangeStar)

The Change Detection panel compares a before and an after image with either [AnyChange](https://github.com/Z-Zheng/pytorch-change-models), a zero-shot general change detection model built on SAM, or [ChangeStar](https://github.com/Z-Zheng/ChangeStar), a building change detection model.

Sample datasets: [las_vegas_naip_2019_a.tif](https://huggingface.co/datasets/giswqs/geospatial/resolve/main/las_vegas_naip_2019_a.tif) and [las_vegas_naip_2022_a.tif](https://huggingface.co/datasets/giswqs/geospatial/resolve/main/las_vegas_naip_2022_a.tif)

Steps:

1. Click the **Change Detection** button in the GeoAI toolbar (or `GeoAI` menu → `Change Detection`)
2. Select the **Before** and **After** raster layers. Both must use the same CRS; only the first three bands are used
3. Choose a **Method** and its settings:
    - **AnyChange** (default): choose the SAM model and change angle, or enable **Auto threshold**
    - **ChangeStar**: choose `s1_s1c1_vitb` (default) or `s1_s1c1_vitl`, then set the probability threshold, tile size, and overlap
4. Optionally enable **Generate change polygons** and set a minimum polygon area
5. Set the output paths (by default the results are saved next to the after image)
6. Click "Run Change Detection"

AnyChange resizes the overlapping area of the two images to 1024×1024 pixels, so the panel warns before running on larger images. Because AnyChange is zero-shot, expect coarse change masks that suit screening better than precise mapping. ChangeStar instead processes large images in overlapping tiles.

!!! warning "ChangeStar weights are non-commercial"
    ChangeStar downloads `EVER-Z/Changen2-ChangeStar1x256` weights. Those weights are licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and are restricted to non-commercial use.

### Moondream Vision-Language Model

The Moondream Vision-Language Model panel provides image captioning, question-answering, object detection, and point localization using the [Moondream](https://huggingface.co/vikhyatk/moondream2) model.

Sample dataset: [parking-lot.tif](https://data.source.coop/opengeos/geoai/parking-lot.tif)

Steps:

1. Click the **Moondream** button in the GeoAI toolbar (or `GeoAI` menu → `Moondream VLM`)
2. Load a Moondream model (default: vikhyatk/moondream2)
3. Select a raster layer or browse for an image file
4. Choose a mode:
    - **Caption**: Generate a description of the image
    - **Query**: Ask a question about the image
    - **Detect**: Detect objects by type (e.g., "building", "car")
    - **Point**: Locate specific objects
5. Click "Run"
6. Results are displayed and optionally added to the map. You can drag the panel to any side of QGIS to keep it out of the way while browsing results. Save the output table or vector layer if you want to reuse detections later.

    ![moondream](https://github.com/user-attachments/assets/bb800a04-b7c4-4fdd-a628-a48842d7eac5)

### Segment Anything Panel (SamGeo)

The Segment Anything panel provides object segmentation using the [Segment Anything](https://github.com/facebookresearch/segment-anything) model.

Sample dataset:

- [uc-berkeley.tif](https://data.source.coop/opengeos/geoai/uc-berkeley.tif)
- [wa-building-image.tif](https://data.source.coop/opengeos/geoai/wa-building-image.tif)
- [wa-building-centroids.geojson](https://data.source.coop/opengeos/geoai/wa-building-centroids.geojson)
- [wa-building-bboxes.geojson](https://data.source.coop/opengeos/geoai/wa-building-bboxes.geojson)

Steps:

1. Click the **Segment Anything** button in the GeoAI toolbar (or `GeoAI` menu → `Segment Anything`)
2. In the **Model** tab:
    - Select the SAM model version (SamGeo3/SAM3, SamGeo2/SAM2, or SamGeo/SAM1)
    - Configure backend (meta or transformers) and device (auto, cuda, cpu)
    - For SAM 3, paste a Hugging Face token in the **Hugging Face** group and click **Log in** if you have not authenticated yet (see [Hugging Face Authentication (SAM 3)](#hugging-face-authentication-sam-3))
    - Click "Load Model" to initialize the model
    - Select a raster layer or browse for an image file and click "Set Image"

    ![](https://github.com/user-attachments/assets/600b0879-f851-4423-b668-cb9e8df28425)

3. Choose a segmentation method:
    - **Text Tab**: Enter text prompts describing objects to segment (e.g., "tree, building"). For large GeoTIFFs, check **Process in tiles (large images)** and set the tile size and overlap (defaults 1024 / 128 pixels) to segment the image tile by tile and limit GPU memory use. Confidence scores are not available for tiled runs.

        ![](https://github.com/user-attachments/assets/da2c17fc-4633-488d-ba44-00f1cd97555c)

    - **Interactive Tab**:
        - Click "Add Foreground Points" or "Add Background Points" and click on the map
        - Or click "Draw Box" and drag a rectangle on the map
        - Click "Segment by Points" or "Segment by Box"

        ![](https://github.com/user-attachments/assets/6730737d-62fc-438a-bff5-cffb685d391e)

    - **Batch Tab**: Add multiple points interactively or load from a vector file/layer

        ![](https://github.com/user-attachments/assets/104ec741-44cc-404a-9213-36cf78456171)

4. In the **Output** tab:
    - Select output format (Raster GeoTIFF, Vector GeoPackage, or Vector Shapefile)
    - For vector output, optionally enable regularization:
        - Check "Regularize polygons (orthogonalize)"
        - Set Epsilon (simplification tolerance) and Min Area (filter small polygons)
    - Leave the output path empty to save next to the source image as `<image>_sam_masks.<ext>` (`_1`, `_2`, ... are added instead of overwriting; a temporary file is used if that folder is not writable)
    - Click "Save Masks" to export results
    - Vector outputs include a `score` field (SAM's predicted confidence for the mask each polygon came from). It is added only when all three hold: the run was not tiled, "Unique values for each object" is checked, and the model reports per-mask scores (SAM 3 with samgeo 1.4.2 or newer). Outputs also get a `source` field (the image file name) and a `prompt` field (for example `text: tree`, `point`, `box` or `batch points`)

    ![](https://github.com/user-attachments/assets/5c80cc57-3870-4a20-bb74-73e394ef22a6)

### Semantic Segmentation Panel (Create Data, Train, Inference)

Sample datasets:

- [naip-rgb-train.tif](https://data.source.coop/opengeos/geoai/naip-rgb-train.tif)
- [naip-test.tif](https://data.source.coop/opengeos/geoai/naip-test.tif)
- [naip-train-buildings.geojson](https://data.source.coop/opengeos/geoai/naip-train-buildings.geojson)

Steps:

1. Download the sample datasets (links above) or prepare your own imagery/vector labels. Store them in a folder that is accessible to pixi project.
2. Click the **Semantic Segmentation** button in the GeoAI toolbar (or `GeoAI` menu → `Semantic Segmentation`)
3. Use the tabs at the top of the panel to switch between:
    - **Create Training Data**: Select input raster and vector labels, configure tile size and stride, and export tiles to a directory.
    - **Train Model**: Select the images and labels directories, choose model architecture (U-Net, DeepLabV3+, etc.), configure training parameters, and start training.
    - **Run Inference**: Select input raster layer or file, specify the trained model path, configure inference parameters, run inference, and optionally vectorize the results.

    ![data](https://github.com/user-attachments/assets/121fcfa8-6f9b-4413-9419-af666698c053)

    ![train](https://github.com/user-attachments/assets/dfeefb86-ebf7-467c-a5ff-794cde80a7cb)

    ![inference](https://github.com/user-attachments/assets/f0945c01-0fcb-4607-9226-4a3b2bcb05e1)

### Instance Segmentation Panel (Mask R-CNN)

Sample datasets:

- [field boundaries](https://data.source.coop/opengeos/geoai/field-boundaries.zip)

Steps:

1. Click the **Instance Segmentation** button in the GeoAI toolbar (or `GeoAI` menu → `Instance Segmentation`)
2. Use the tabs at the top of the panel to switch between:
    - **Create Training Data**: Select input raster and vector labels, configure tile size, stride, and buffer radius, choose metadata format (PASCAL_VOC), and export instance segmentation tiles to a directory.
    - **Train Model**: Select the images and labels directories, configure model parameters (number of channels, number of classes, batch size, epochs, learning rate, validation split), and start Mask R-CNN training.
    - **Run Inference**: Select input raster layer or file, specify the trained model path, configure inference parameters, run inference, and optionally vectorize the results with smoothing.

### QGIS Processing Toolbox Provider

When the GeoAI plugin is enabled, `GeoAIProcessingProvider` (`hasProcessingProvider=yes`) registers the **GeoAI** provider in the native **Processing Toolbox** (`Processing` → `Toolbox` → `GeoAI`). Every algorithm runs in the isolated managed virtual environment subprocess, supports cooperative cancellation, forwards progress to `QgsProcessingFeedback`, and is tracked automatically in the **AI Processing Monitor**.

#### Available Processing Algorithms

| Algorithm ID | Display Name | Group | Description |
| ------------ | ------------ | ----- | ----------- |
| `geoai:semantic_segmentation` | Semantic Segmentation | Deep Learning | Run sliding-window semantic segmentation on an input raster using a trained PyTorch model (`unet`, `unetplusplus`, `deeplabv3`, `deeplabv3plus`, `fpn`, `pspnet`, `linknet`, `manet`, `pan`). |
| `geoai:object_detection` | Object Detection | Deep Learning | Detect objects on a georeferenced raster using a trained Mask R-CNN checkpoint with sliding-window inference. |
| `geoai:instance_segmentation` | Instance Segmentation | Deep Learning | Perform instance-level Mask R-CNN segmentation on a raster, writing an instance ID GeoTIFF with configurable confidence and NMS IoU thresholds. |
| `geoai:image_classification` | Image Classification | Deep Learning | Classify a geospatial raster into thematic classes using a trained TorchGeo / PyTorch Lightning checkpoint. |
| `geoai:regularize_buildings` | Regularize Building Footprints | Vector Post-processing | Align polygon edges to parallel, perpendicular, and optional 45-degree directions while preserving circular structures. |
| `geoai:mask_to_vector` | Mask to Vector Polygons | Vector Post-processing | Convert a binary or multi-class segmentation mask raster into vector polygons (GeoJSON, GeoPackage, or Shapefile) with area filtering, simplification, or building orthogonalization. |
| `geoai:export_training_tiles` | Export Training Tiles | Training Data | Slice a raster and optional vector or raster labels into georeferenced GeoTIFF chips with `PASCAL_VOC`, `COCO`, or `YOLO` metadata. |
| `geoai:raster_accuracy_assessment` | Raster Accuracy Assessment | Accuracy Assessment | Compute pixel confusion matrix, Overall Accuracy, Cohen's Kappa, Producer's/User's Accuracy, IoU, F1, Boundary F1/IoU, and optional ECE to JSON/CSV. |
| `geoai:vector_accuracy_assessment` | Vector Accuracy Assessment | Accuracy Assessment | Perform 1-to-1 IoU polygon matching with Precision/Recall/F1, over/under-segmentation error, splits/merges, Hausdorff distance, JSON/CSV reports, and optional TP/FP/FN diagnostic polygons. |
| `geoai:sar_speckle_filter` | SAR Speckle Filter | SAR | Apply Lee, simplified 8-direction Refined Lee, median, or boxcar speckle filtering to calibrated SAR GeoTIFFs. |
| `geoai:sar_indices` | SAR Dual-Pol Indices | SAR | Compute `vv_vh_ratio`, `vh_vv_ratio`, `ndi`, or `rvi` dual-polarization SAR indices in linear power scale. |
| `geoai:sar_flood_detection` | SAR Flood Detection | SAR | Map open-water and double-bounce flood extent with Otsu, `tiled_otsu`, log-ratio, Z-score, hysteresis/hole fill, dual-pol VV+VH, DEM slope masking, and permanent water exclusion. |
| `geoai:temporal_gap_fill` | Temporal Cloud Gap-Fill | Time Series | Interpolate cloudy or NoData gaps along an aligned multi-temporal GeoTIFF stack (`linear`, `nearest`). |
| `geoai:pansharpen` | Pansharpen Multispectral Image | Pansharpening | Fuse a multispectral GeoTIFF with a higher-resolution panchromatic band (`gram_schmidt`, `pca`, `ihs`, `brovey`). |
| `geoai:evaluate_pansharpening` | Evaluate Pansharpening Fidelity | Pansharpening | Compute Wald's protocol fidelity metrics (`SAM`, `ERGAS`, `RMSE`, `PSNR`, `CC`, `Q`, `SSIM`) and save a JSON report. |

#### Graphical Modeler, Batch Processing, and Python Console

Because these tools are standard `QgsProcessingAlgorithm` implementations, you can:

- Drag and drop GeoAI algorithms into the **QGIS Graphical Modeler** (for example, chaining `geoai:semantic_segmentation` → `geoai:mask_to_vector` → `geoai:regularize_buildings`).
- Click **Run as Batch Process...** in any algorithm dialog to process folders of rasters or vector layers.
- Script reproducible workflows directly in the **QGIS Python Console**:

```python
import processing

seg_result = processing.run(
    "geoai:semantic_segmentation",
    {
        "INPUT": "/path/to/naip.tif",
        "MODEL_PATH": "/path/to/unet_resnet34.pth",
        "ARCHITECTURE": 0,  # 0 = "unet"
        "ENCODER": "resnet34",
        "NUM_CHANNELS": 3,
        "NUM_CLASSES": 2,
        "WINDOW_SIZE": 512,
        "OVERLAP": 256,
        "BATCH_SIZE": 4,
        "OUTPUT": "/path/to/buildings_mask.tif",
    },
)

vec_result = processing.run(
    "geoai:mask_to_vector",
    {
        "INPUT": seg_result["OUTPUT"],
        "MIN_AREA": 10.0,
        "SIMPLIFY_TOLERANCE": 0.5,
        "ORTHOGONALIZE": False,
        "OUTPUT": "/path/to/buildings_raw.gpkg",
    },
)

reg_result = processing.run(
    "geoai:regularize_buildings",
    {
        "INPUT": vec_result["OUTPUT"],
        "PARALLEL_THRESHOLD": 1.0,
        "SIMPLIFY": True,
        "SIMPLIFY_TOLERANCE": 0.5,
        "ALLOW_45_DEGREE": True,
        "ALLOW_CIRCLES": True,
        "CIRCLE_THRESHOLD": 0.9,
        "OUTPUT": "/path/to/buildings_regularized.gpkg",
    },
)
```

For a walkthrough of the Processing provider and task monitor architecture, see the [QGIS Processing Provider](examples/qgis_processing_provider.md) example notebook.

### AI Processing Monitor

Open `GeoAI` menu → `AI Processing Monitor` to monitor tasks across all 8 GeoAI dock panels (Tree Segmentation, Water Segmentation, Change Detection, Moondream VLM, Segment Anything, Semantic Segmentation, Instance Segmentation, and Accuracy Assessment) and all native **QGIS Processing Toolbox** algorithms in real time without blocking the QGIS map canvas.

- Each running or completed operation appears in the unified task list with its lifecycle state (`QUEUED`, `RUNNING`, `COMPLETED`, `FAILED`, or `CANCELLED`).
- Selecting a task shows its monotonic elapsed duration, start and end wall-clock timestamps, progress status (percentage bar when epoch/tile/batch progress is reported, or an indeterminate bar for message-only operations), and progress messages.
- **Worker GPU/VRAM and RAM Telemetry**: Isolated worker subprocesses report live GPU device name, allocated VRAM (with total VRAM when available), reserved VRAM, peak allocated VRAM, and worker process RAM directly to the monitor dock.
- **Cancel Task**: Click **Cancel Task** to cooperatively cancel the selected running or queued task (restoring panel controls cleanly when the worker exits).
- Failed tasks display a concise error category alongside the full technical traceback for debugging.
- Click **Clear finished** to remove completed, cancelled, or failed entries while retaining active tasks.

### Clear GPU Memory

Click the **GPU** button in the GeoAI toolbar to release GPU memory from all loaded models and clear CUDA cache. Use this frequently when switching between large models to prevent out-of-memory errors.

![](https://github.com/user-attachments/assets/76c9dd8a-581c-4975-9ecb-4bfe301447bd)

### Plugin Update Checker

Go to `GeoAI` menu → `Check for Updates...` to see if a newer version of the GeoAI plugin is available. Click on the `Check for Updates` button to fetch the latest version info from GitHub. If an update is found, click the `Download and Install Update` button to download and install the latest version automatically. Restart QGIS to apply the update.

![](https://github.com/user-attachments/assets/cc0dfd38-9b41-4735-9af0-c49b7aa71b72)

### Diagnostics Report

Go to `GeoAI` menu → `Generate Diagnostics Report...` to create a Markdown report that can be copied directly into a GitHub issue. The report includes the plugin version, QGIS/Python runtime, operating system, managed virtual environment path, CUDA availability, GPU details, and versions/import status for key packages such as `geoai-py`, PyTorch, SAM3, Transformers, and `segment-geospatial`.

## Supported Model Architectures (Segmentation)

The QGIS plugin supports any models supported by [Pytorch Segmentation Models](https://smp.readthedocs.io/en/latest/models.html), including:

- U-Net
- U-Net++
- DeepLabV3
- DeepLabV3+
- FPN (Feature Pyramid Network)
- PSPNet
- LinkNet
- MANet
- PAN
- UperNet
- SegFormer
- DPT

## Supported Encoders (Segmentation)

- ResNet (34, 50, 101, 152)
- EfficientNet (b0-b4)
- MobileNetV2
- VGG (16, 19)

## Supported SAM Models (Segment Anything)

- **SamGeo3 (SAM3)**: Latest version with text prompts, point prompts, and box prompts
- **SamGeo2 (SAM2)**: Improved version with better performance
- **SamGeo (SAM1)**: Original Segment Anything Model

## Troubleshooting

- If you report a plugin issue on GitHub, include the Markdown from `GeoAI` menu → `Generate Diagnostics Report...`.
- Dependency installer shows `Failed to install geoai-py: SSL certificate error`:
  - Update the GeoAI plugin to v1.5.0 or newer.
  - Click **Reinstall Dependencies**, and restart QGIS.
  - Recent plugin versions retry package installs with native TLS plus trusted package hosts for PyPI, PyTorch, and uv certificate errors.
  - If the error persists on a managed network, confirm that QGIS can access `pypi.org`, `files.pythonhosted.org`, and `download.pytorch.org`.
  - Configure the QGIS proxy settings before reinstalling.
- Plugin missing after install: confirm the plugin folder exists in your QGIS profile path and that you restarted QGIS.
- CUDA OOM: use the **GPU** button to clear cache, lower batch sizes, or switch to CPU for smaller runs.
- Model download failures: check network/firewall, then retry loading models from the panel.
- SAM 3 fails to load with a gated-repo access error, or `hf` is not recognized as a command: paste a token in the **Hugging Face** field on the Segment Anything panel's Model tab and click **Log in**, or see [Hugging Face Authentication (SAM 3)](#hugging-face-authentication-sam-3). The `hf` command is not on your system `PATH`; it lives inside the plugin's Python environment.

## License

MIT License - see [LICENSE](https://github.com/opengeos/geoai/blob/main/LICENSE) for details.

## Links

- [GeoAI Documentation](https://opengeoai.org)
- [SamGeo Documentation](https://samgeo.gishub.org)
- [GitHub Repository](https://github.com/opengeos/geoai)
- [Report Issues](https://github.com/opengeos/geoai/issues)
