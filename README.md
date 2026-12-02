# AudioNavAI

### A Deep Learning Framework for Safety-Aware Assistive Navigation and Adaptive Audio Guidance for Visually Impaired Users

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange.svg)](https://pytorch.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20Colab-lightgrey.svg)](https://github.com/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

## Overview

AudioNavAI is a deep learning framework designed to support safe and accessible navigation for visually impaired users. It integrates RGB-depth perception, accessibility-aware scene understanding, surface-hazard detection, temporal reliability analysis, and unified risk estimation to identify suitable walking corridors.

The framework combines intelligent environmental perception with adaptive auditory guidance to provide prioritized directional instructions and context-aware warnings.

## Key Features

- **RGB-D Perception:** Combines RGB images and depth information for environmental understanding.
- **Efficient Feature Extraction:** Uses EfficientNet-B2 and a ResNet-style depth encoder.
- **Attention Mechanism:** Integrates channel and spatial attention for enhanced feature representation.
- **Feature Pyramid Network:** Extracts multi-scale environmental features.
- **Object Detection:** Identifies obstacles and relevant environmental objects.
- **Hazard Detection:** Detects surface discontinuities and potential walking hazards.
- **Temporal Analysis:** Maintains object tracking and prediction consistency across frames.
- **Risk Estimation:** Evaluates navigation conditions using geometric and temporal reasoning.
- **Adaptive Audio Guidance:** Provides directional audio cues and context-aware speech instructions.
- **Priority-Based Audio Scheduling:** Prioritizes critical warnings and manages audio interruptions.
- **Performance Evaluation:** Supports model evaluation, ablation studies, robustness analysis, and cross-dataset testing.

## System Architecture

The AudioNavAI framework consists of the following major components:

1. RGB and depth input processing.
2. Multi-stream feature extraction.
3. Channel and spatial attention-based feature fusion.
4. Multi-scale feature pyramid representation.
5. Obstacle and hazard detection.
6. Temporal tracking and geometric reasoning.
7. Navigation corridor identification.
8. Risk assessment and calibration.
9. Adaptive stereo audio and speech guidance.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Feature Extraction | EfficientNet-B2, ResNet-18-style Encoder |
| Attention | Channel and Spatial Attention |
| Architecture | Feature Pyramid Network (FPN) |
| Object Detection | FCOS |
| Data Processing | NumPy, OpenCV, Pillow |
| Evaluation | Scikit-learn, Custom Evaluation Metrics |
| Visualization | Matplotlib |
| Audio Processing | Stereo WAV, eSpeak NG |
| Deployment | ONNX, TensorRT |
| Development Environment | Jupyter Notebook, Google Colab, VS Code |

## Datasets

AudioNavAI supports the following datasets:

### 1. SANPO Dataset

SANPO provides scene understanding, accessibility, RGB, depth, and semantic information for navigation-related tasks.

- Official Repository: https://github.com/google-research-datasets/sanpo_dataset
- Dataset Information: https://google-research-datasets.github.io/sanpo_dataset/

### 2. SurDis Dataset

SurDis provides surface discontinuity information for navigation assistance, including stereo images, depth maps, and annotations.

- Official Repository: https://github.com/kuanyewleong/surdis

**Note:** Download datasets from their respective official sources. Dataset files are not included in this repository.

## Project Structure

```text
AudioNavAI/
│
├── audionav/
│   ├── model.py
│   ├── data.py
│   ├── navigation.py
│   ├── audio.py
│   ├── engine.py
│   ├── metrics.py
│   ├── experiments.py
│   ├── baselines.py
│   ├── export.py
│   ├── prepare.py
│   ├── references.py
│   ├── cli.py
│   └── common.py
│
├── configs/
│   ├── default.yaml
│   ├── colab.yaml
│   ├── smoke.yaml
│   ├── fixed_voice.json
│   └── sanpo_taxonomy.json
│
├── docs/
│   ├── DATA.md
│   ├── BASELINES.md
│   ├── IMPLEMENTATION_NOTES.md
│   └── VERIFICATION.md
│
├── notebooks/
│   └── AudioNavAI_Colab.ipynb
│
├── scripts/
│   ├── build_tensorrt.sh
│   └── fetch_sanpo.sh
│
├── tests/
│   └── test_core.py
│
├── examples/
│   └── verified_smoke/
│
├── main.py
├── requirements.txt
├── requirements-baselines.txt
├── requirements-deploy.txt
├── CITATION.md
├── pytest.ini
└── README.md
```

## Installation

### Prerequisites

- Python 3.10 or later
- PyTorch
- CUDA-compatible GPU (recommended for accelerated training)
- Git
- Required Python dependencies

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/AudioNavAI.git
```

### Step 2: Navigate to the Project

```bash
cd AudioNavAI
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux:**

```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

Install the compatible PyTorch and torchvision versions for your system using the official installation instructions:

https://pytorch.org/get-started/locally/

Then install the project requirements:

```bash
pip install -r requirements.txt
```

For speech synthesis on Debian/Ubuntu or Google Colab:

```bash
sudo apt-get install espeak-ng
```

### Step 5: Verify Installation

```bash
python main.py --help
```

Run automated tests:

```bash
python -m pytest -q
```

## Dataset Preparation

Prepare the datasets before training.

### SANPO Preparation

```bash
python main.py prepare-sanpo --root "$SANPO_REAL" --name sanpo-real --taxonomy configs/sanpo_taxonomy.json --out data/sanpo_real.jsonl --split-file data/sanpo_real_splits.json --fps "$SANPO_FPS" --fx "$SANPO_FX"
```

### SurDis Preparation

```bash
python main.py prepare-surdis --root "$SURDIS" --encoding "$SURDIS_ENCODING" --fx "$SURDIS_FX" --fps "$SURDIS_FPS" --out data/surdis.jsonl
```

### Combine Dataset Manifests

```bash
python main.py combine --manifests data/sanpo_real.jsonl data/surdis.jsonl --out data/all.jsonl
```

### Dataset Validation

```bash
python main.py audit --manifest data/all.jsonl --hash-check --out runs/data_audit.json
```

For dataset formats, calibration requirements, annotations, and preparation details, refer to:

`docs/DATA.md`

## Model Training

AudioNavAI provides configurable training using the default and Colab configurations.

### Training

```bash
python main.py train --manifest data/all.jsonl --out runs/seed0/train --seed 0 --config configs/default.yaml
```

### Model Calibration

```bash
python main.py calibrate --manifest data/all.jsonl --checkpoint runs/seed0/train/best.pt --out runs/seed0/cal --both-modes
```

### Model Evaluation

```bash
python main.py evaluate --manifest data/all.jsonl --checkpoint runs/seed0/train/best.pt --calibration runs/seed0/cal/calibration.json --out runs/seed0/test --render
```

### Generate Evaluation Figures

```bash
python main.py figures --run runs/seed0/test --out runs/seed0/figures
```

## Experimental Analysis

The framework supports multiple experimental evaluation procedures.

### Five-Seed Evaluation

```bash
python main.py five-seed --manifest data/all.jsonl --out runs/five_seeds --config configs/colab.yaml
```

### Ablation Study

```bash
python main.py ablation --manifest data/all.jsonl --checkpoint runs/seed0/train/best.pt --calibration runs/seed0/cal/calibration.json --out runs/ablation
```

### Robustness Analysis

```bash
python main.py robustness --manifest data/all.jsonl --checkpoint runs/seed0/train/best.pt --calibration runs/seed0/cal/calibration.json --out runs/robustness
```

### Cross-Dataset Evaluation

```bash
python main.py cross-dataset --manifest data/all.jsonl --source sanpo-real --target surdis --out runs/transfer_sanpo_surdis --config configs/colab.yaml
```

### Statistical Comparison

```bash
python main.py paired --a runs/ablation/full/sessions.jsonl --b runs/ablation/no_temporal_gate/sessions.jsonl --metrics macro_f1 miou hazard_recall --out runs/paired.csv
```

## Deployment and Performance

### Model Benchmarking

```bash
python main.py benchmark --checkpoint runs/seed0/train/best.pt --out runs/benchmark.json
```

### Install Deployment Dependencies

```bash
pip install -r requirements-deploy.txt
```

### Export Model to ONNX

```bash
python main.py export-onnx --checkpoint runs/seed0/train/best.pt --out runs/audionav.onnx
```

### TensorRT Deployment

```bash
bash scripts/build_tensorrt.sh runs/audionav.onnx runs/audionav.engine
```

TensorRT execution requires compatible hardware and software dependencies.

## Google Colab

AudioNavAI also supports Google Colab execution.

Open the following notebook:

`notebooks/AudioNavAI_Colab.ipynb`

Upload the project ZIP, configure the required dataset paths, install the dependencies, and execute the notebook cells.

## Main Source Code Modules

| Module | Description |
|---|---|
| `model.py` | Deep learning architecture, feature extraction, attention, FPN, and detection heads |
| `data.py` | Dataset loading, preprocessing, and augmentation |
| `navigation.py` | Object tracking, geometric reasoning, navigation corridors, and risk estimation |
| `audio.py` | Adaptive audio generation, stereo guidance, and speech scheduling |
| `engine.py` | Model training and checkpoint management |
| `metrics.py` | Model evaluation and performance metrics |
| `experiments.py` | Experimental analysis, ablation, robustness, and statistical evaluation |
| `baselines.py` | Baseline model integrations |
| `export.py` | Model export and deployment utilities |
| `prepare.py` | Dataset preparation and conversion |
| `references.py` | Reference trajectory and annotation processing |

## Output and Evaluation

The framework supports the following outputs:

- Environmental perception results.
- Obstacle detection results.
- Surface-hazard detection results.
- Navigation corridor estimation.
- Temporal tracking information.
- Navigation risk scores.
- Adaptive audio guidance.
- Stereo WAV audio files.
- Model evaluation metrics.
- Performance comparison plots.
- Experimental analysis reports.

## Citation

If you use AudioNavAI in your work, please cite the project using its verified publication and repository details.

**Project:** AudioNavAI

**Repository:** https://github.com/YOUR_USERNAME/AudioNavAI

**Zenodo DOI:** To be added after repository publication.

For dataset and architecture references, consult `CITATION.md`.

## License

The project owner should select and include an appropriate open-source license before distributing the repository. Dataset and third-party dependency licenses remain subject to their original terms.

## Acknowledgements

We acknowledge the researchers and developers responsible for the SANPO and SurDis datasets, PyTorch, EfficientNet, ResNet, FCOS, and the other open-source technologies used in this framework.

## Contact

For questions, collaboration, and technical discussions, please use the GitHub repository's Issues section.

---

**AudioNavAI – Intelligent Perception, Risk Assessment, and Adaptive Audio Guidance for Assistive Navigation.**
