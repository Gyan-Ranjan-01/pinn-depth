<div align="center">

# PINN-Depth

### Physics-Informed Monocular Relative Depth & Interactive WebGL 3D Hologram Studio

*Embedding Koschmieder atmospheric scattering physics, Dark Channel Prior, and guided detail refinement directly into neural depth estimation and real-time 3D relief reconstruction.*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--FPN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![WebGL](https://img.shields.io/badge/WebGL-3D%20Hologram-990000?style=for-the-badge&logo=webgl&logoColor=white)](web/js/hologram3d.js)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](Dockerfile)

[Quick Start](#-quick-start) • [3D Hologram Engine](#-interactive-webgl-3d-hologram-viewer) • [Physics & Architecture](#-physics--model-architecture) • [API Reference](#-api-reference) • [Training & Evaluation](#-training-ablation--evaluation)

</div>

---

## Visual Showcase

| Input Scene (RGB) | FLIR Ironbow + MSX Detail | High-Contrast Rainbow MSX |
| :---: | :---: | :---: |
| ![Input Garden Scene](samples/garden.jpg) | ![FLIR Ironbow MSX Depth](results/thermal_flir_msx.jpg) | ![Rainbow MSX Depth](results/test_garden_rainbow_msx.jpg) |
| *Calibrated RGB input frame* | *Near = White-Hot → Far = Dark Navy* | *Edge-guided petal & stem separation* |

---

## Why PINN-Depth?

Predicting depth from a single RGB photo is inherently ill-posed because a 2D image discards absolute scale. In outdoor scenes, however, the atmosphere acts as a continuous physical rangefinder:

- **Near objects ($d \to 0$):** Minimal atmospheric path — sharp local contrast, saturated colors, and deep shadows.
- **Distant objects ($d \to 1$):** Light attenuates exponentially and blends toward ambient sky illumination (**airlight** $A$).

**PINN-Depth** turns this optical law into a differentiable end-to-end learning loop combining geometric ordering constraints with atmospheric scattering physics:

```mermaid
flowchart LR
    RGB["Outdoor RGB Image I(x)"] --> CNN["Multi-Scale CNN\n(ResNetEncoder + FPN Decoder)"]
    CNN --> Depth["Relative Depth d(x) in [0, 1]"]
    CNN --> PhysHead["AtmosphericPhysicsHead\nAirlight A, Scattering beta"]
    Depth --> Kosch["Koschmieder Layer\nt(x) = exp(-beta * d(x))"]
    PhysHead --> Kosch
    Kosch --> Radiance["Recovered Radiance\nJ(x) = (I(x) - A)/t(x) + A"]
    RGB --> DCP["Differentiable Dark Channel Prior\nEmpirical t_DCP(x)"]
    Kosch -. "L_trans: match t(x) vs t_DCP(x)" .-> Loss["PINNCombinedLoss"]
    Radiance -. "L_dark: minimize DarkChannel(J)" .-> Loss
    Depth -. "L_rank + L_ssi + L_smooth" .-> Loss
```

---

## Interactive WebGL 3D Hologram Viewer

Built from scratch in [`web/js/hologram3d.js`](web/js/hologram3d.js) and [`web/js/app.js`](web/js/app.js) — no external 3D runtime required.

| Capability | Details |
| :--- | :--- |
| **4 Rendering Modes** | **True-Color 3D Relief** (`mesh`), **Point Cloud** (`points`), **RGB + Holo Contours** (`holo_contour`), and **4× Pepper's Ghost Pyramid** (`pyramid`) |
| **Disocclusion Infill** | Depth-aware background infill layer (`_rebuildBackgroundLayer`) bridges behind foreground depth jumps using local dilated depth and boundary-mirrored background texture synthesis |
| **3D Relief & AO Shading** | Per-vertex ambient occlusion + directional relief gradient shading (`aShade`) |
| **Camera & Motion** | `±30°` Auto-Spin (ON by default; yields smoothly while steering with cursor), Cursor Rotate, 360° drag orbit, pan, scroll zoom, and Fullscreen 3D |
| **Depth & Sky Controls** | `Hide Sky` toggle (`detect_sky_mask` via Koschmieder airlight cues), `Near Cut`, `Object Range Max`, and `3D Relief Depth` sliders |
| **3D Probing & Export** | Sub-pixel GPU 12-bit UV picking for live `(X, Y, Z)` inspection, synchronized Pin A/B relative distance comparison, **PNG** snapshot, and true-color **`.PLY`** mesh export |

---

## Quick Start

### 1. Install & Run Locally

```bash
# Install dependencies and editable package
pip install -r requirements.txt
pip install -e .

# Launch FastAPI server + WebGL 3D Hologram Studio
uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser.

### 2. Run the Test Suite

```bash
pytest
```

### 3. Docker & Render Deployment

Configured in [`Dockerfile`](Dockerfile) and [`render.yaml`](render.yaml) for CPU-only / 512 MB environments (`LOW_MEMORY_MODE=1`, single-thread BLAS/PyTorch env vars, `$PORT` defaulting to `7860`):

```bash
docker build -t pinn-depth .
docker run -p 7860:7860 -e LOW_MEMORY_MODE=1 pinn-depth
```

---

## API Reference

Implemented in [`api/app.py`](api/app.py) and [`api/utils.py`](api/utils.py) with thread-safe bounded LRU caching (`_BASE_INFER_CACHE` & `_RESPONSE_CACHE`) for instant sample switching and 2D colormap updates.

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Serves the interactive WebGL 3D Hologram & 2D Depth web application ([`web/index.html`](web/index.html)). |
| `/health` | `GET` | Reports active compute device (`cpu`/`cuda`), backbone, physics flag, and `low_memory` status. |
| `/api/samples` | `GET` | Lists preloaded outdoor sample scenes from `samples/`. |
| `/api/predict` | `POST` | Runs (or serves cached) depth estimation, sky segmentation (`detect_sky_mask`), 16-bit depth+sky PNG packing (`encode_hologram_data_png`), `64×48` `probe_grid`, physics parameters (`airlight`, `scattering_beta`, `das_beta`), and colorized depth map. |
| `/api/compare` | `POST` | Computes relative ordinal depth ranking and confidence score between Pin A and Pin B. |
| `/api/mesh-3d` | `POST` | Returns perspective-projected 3D point cloud coordinates and RGB colors (`depth_to_point_cloud_json`). |

---

## Physics & Model Architecture

Implemented in [`pinn_depth/models/pinn_net.py`](pinn_depth/models/pinn_net.py), [`encoder.py`](pinn_depth/models/encoder.py), [`decoder.py`](pinn_depth/models/decoder.py), and [`pinn_depth/physics/`](pinn_depth/physics/).

```mermaid
flowchart TD
    In["Input RGB Tensor x\n[B, 3, H, W] in [0.0, 1.0]"] --> Conv1["7x7 Conv + BN + ReLU (Stride 2)"]

    subgraph Encoder["ResNetEncoder (ResNet-18 / ResNet-50)"]
        Conv1 --> C1["C1: H/2"] --> C2["C2: H/4"] --> C3["C3: H/8"] --> C4["C4: H/16"] --> C5["C5: H/32"]
    end

    C5 --> TopProj["1x1 Conv + BN + ELU + ResidualBlock"]
    subgraph Decoder["FeaturePyramidDecoder (Top-Down FPN)"]
        TopProj --> S4["Stage 4 + C4"] --> S3["Stage 3 + C3"] --> S2["Stage 2 + C2"] --> S1["Stage 1 + C1"] --> Final["Bilinear Upsample -> [B, 32, H, W]"]
    end

    Final --> DepthHead["RelativeDepthHead -> depth d(x) in [0, 1]"]

    C5 --> PhysPool["AdaptiveAvgPool2d(1) -> MLP"]
    subgraph Physics["AtmosphericPhysicsHead + Koschmieder Layer"]
        PhysPool --> Airlight["airlight A in [0.5, 1.0]"]
        PhysPool --> Beta["beta in [0.2, 3.0]"]
        Airlight --> Layer["t(x) = exp(-beta * d(x))\nJ(x) = (I(x) - A)/t(x) + A"]
        Beta --> Layer
        DepthHead --> Layer
    end
```

<details>
<summary><strong>Expand: Encoder Stages, Physics Equations &amp; Multi-Task Loss Formulation</strong></summary>

### Multi-Scale Encoder (`ResNetEncoder`)

| Stage | Stride | `resnet18` Shape | `resnet50` Shape | Role |
| :--- | :---: | :--- | :--- | :--- |
| **`C1`** | `/ 2` | `[B, 64, H/2, W/2]` | `[B, 64, H/2, W/2]` | Fine edges, foliage contours, surface textures |
| **`C2`** | `/ 4` | `[B, 64, H/4, W/4]` | `[B, 256, H/4, W/4]` | Local shapes and sharp boundaries |
| **`C3`** | `/ 8` | `[B, 128, H/8, W/8]` | `[B, 512, H/8, W/8]` | Object parts and mid-level geometry |
| **`C4`** | `/ 16` | `[B, 256, H/16, W/16]` | `[B, 1024, H/16, W/16]` | Semantic regions (roads, vehicles, trees, buildings) |
| **`C5`** | `/ 32` | `[B, 512, H/32, W/32]` | `[B, 2048, H/32, W/32]` | Global scene layout, sky, horizon, and haze density |

### Atmospheric Physics Modules

1. **Koschmieder Scattering (`pinn_depth/physics/scattering.py`):**
   $$I(x) = J(x)\,t(x) + A\,(1 - t(x)), \qquad t(x) = \exp(-\beta\,d(x))$$
2. **Differentiable Dark Channel Prior (`pinn_depth/physics/dark_channel.py`):**
   $$J_{\text{dark}}(x) = \min_{c \in \{R,G,B\}} \left( \min_{y \in \Omega(x)} I^c(y) \right), \qquad t_{\text{DCP}}(x) = \text{clamp}\!\left(1 - 0.95 \cdot \min_{c}\min_{y \in \Omega(x)} \frac{I^c(y)}{\max(A^c, 10^{-3})},\ 0.05,\ 1.0\right)$$
3. **Das et al. ICVGIP 2012 & Fast Guided Filter (`pinn_depth/physics/das_physics.py`):**
   Computes empirical luminance attenuation (`das_beta`) and runs RGB-guided edge filtering (`radius=4, eps=1e-4`) to preserve crisp object boundaries.

### Multi-Task Loss (`PINNCombinedLoss` in `pinn_depth/physics/losses.py`)

$$\mathcal{L}_{\text{total}} = w_{\text{rank}}\,\mathcal{L}_{\text{rank}} + w_{\text{phys}}\,\mathcal{L}_{\text{phys}} + w_{\text{ssi}}\,\mathcal{L}_{\text{ssi}} + w_{\text{smooth}}\,\mathcal{L}_{\text{smooth}}$$

- **`RelativeDepthRankingLoss`** ($w_{\text{rank}} = 1.0$): Pairwise ordinal ranking across up to `5,000` sampled pixel pairs ($\tau = 0.03$).
- **`ScaleAndShiftInvariantLoss`** ($w_{\text{ssi}} = 1.0$): Median + MAD normalized $L_1$ loss.
- **`PhysicsConsistencyLoss`** ($w_{\text{phys}} = 0.5$): $\lambda_{\text{trans}}\|t_{\text{pred}} - \text{detach}(t_{\text{DCP}})\|_1 + \lambda_{\text{dark}}\,\text{mean}(J_{\text{dark}}(J_{\text{rec}}))$.
- **`EdgeAwareSmoothnessLoss`** ($w_{\text{smooth}} = 0.1$, $\alpha = 10.0$): Suppresses flat-surface noise while preserving RGB-aligned discontinuities.

</details>

---

## Training, Ablation & Evaluation

The training and evaluation suite (`pinn_depth/train.py`, `pinn_depth/evaluate.py`) supports side-by-side ablation between a standard CNN baseline (`--baseline`) and the full physics-informed model under synthetic Koschmieder haze (`haze_prob = 0.8`).

| Feature | CNN Baseline (`--baseline`) | PINN-Depth (Ours) |
| :--- | :---: | :---: |
| `ResNetEncoder` + `FeaturePyramidDecoder` + `RelativeDepthHead` | Yes | Yes |
| `AtmosphericPhysicsHead` ($A, \beta$) & `DifferentiableAtmosphericLayer` | No | Yes |
| Supervised losses ($\mathcal{L}_{\text{rank}} + \mathcal{L}_{\text{ssi}} + \mathcal{L}_{\text{smooth}}$) | Yes | Yes |
| Self-supervised `PhysicsConsistencyLoss` ($w_{\text{phys}} = 0.5$) | No | Yes |
| On-the-fly `SyntheticHazeAugmentation` | No | Yes |

Metrics reported by `evaluate.py`: `OrdAcc`, `AbsRel`, `RMSE`, `SILog`, and `delta1`.

```bash
# Train Physics-Informed CNN
python pinn_depth/train.py --epochs 15 --batch-size 4 --backbone resnet18

# Train CNN Baseline (ablation)
python pinn_depth/train.py --epochs 15 --batch-size 4 --backbone resnet18 --baseline

# Evaluate & compare checkpoints
python pinn_depth/evaluate.py --pinn-ckpt checkpoints/best_pinn_model.pt --baseline-ckpt checkpoints/best_baseline_model.pt

# Export PINNDepthNet to ONNX
python -c "from pinn_depth.inference import DepthInferenceEngine; DepthInferenceEngine(model_type='custom_pinn').export_to_onnx('pinn_depth.onnx')"
```

---

## Repository Structure

```text
PINN2/
├── api/
│   ├── app.py                  # FastAPI server, static hosting, prediction caching & REST endpoints
│   └── utils.py                # Sky segmentation, 16-bit depth+sky PNG packing, 3D point cloud JSON
├── web/
│   ├── index.html              # Side-by-side RGB + WebGL 3D Hologram / 2D Depth Map interface
│   ├── css/style.css           # Scientific light theme + fullscreen 3D hologram styling
│   └── js/
│       ├── hologram3d.js       # WebGL 3D Hologram engine (disocclusion infill, AO shading, ±30° spin, .PLY/PNG export)
│       └── app.js              # UI state, API calls, synchronized 2D/3D probing & Pin A/B comparison
├── pinn_depth/
│   ├── models/                 # ResNetEncoder, FeaturePyramidDecoder, PINNDepthNet
│   ├── physics/                # Koschmieder scattering, Dark Channel Prior, Das physics, losses
│   ├── dataset/                # OutdoorDepthDataset & synthetic Koschmieder haze augmentation
│   ├── train.py                # Training script (PINN & --baseline ablation)
│   ├── evaluate.py             # Quantitative benchmark suite
│   └── inference.py            # DepthInferenceEngine, point comparison & ONNX export
├── tests/                      # API, model & physics unit/integration tests
├── samples/                    # Preloaded outdoor scenes
├── results/                    # Visualization & training comparison outputs
├── Dockerfile                  # Lightweight CPU container image
└── render.yaml                 # Render deployment blueprint (LOW_MEMORY_MODE=1)
```
