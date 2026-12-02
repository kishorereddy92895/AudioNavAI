# AudioNavAI

**A Deep Learning Framework for Safety Aware Assistive Navigation and Adaptive Audio Guidance for Visually Impaired Users**

AudioNavAI is an offline research implementation of the supplied manuscript. It combines an EfficientNet-B2 RGB stream, narrow ResNet-18-style depth stream, three-scale channel/spatial attention and feature pyramid, five perception heads, geometric and temporal reasoning, calibrated risk, and priority-based stereo tone / speech scheduling.

**Research prototype only. Do not use this software for actual pedestrian navigation, independent mobility, obstacle avoidance or safety decisions.** It has not been validated with blind or low-vision users or on a physical mobility system. The WAV output is for offline inspection. No safe hearing level is implied by its normalized amplitude.

## Installation

Use Python 3.10 or a compatible recent Python version. For the manuscript environment, install matched PyTorch 2.1.2 / torchvision 0.16.2 CUDA 12.1 wheels from the official PyTorch instructions, then install the core requirements. The local verification used CPU PyTorch 2.10.0 and torchvision 0.25.0; the pinned manuscript environment was not run here.

```bash
cd AudioNavAI
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Debian/Ubuntu or Colab; for speech synthesis:
sudo apt-get install espeak-ng
python main.py --help
python -m pytest -q
```

For Colab, use `notebooks/AudioNavAI_Colab.ipynb` (upload the ZIP first). For CUDA, install the correct matching torch/torchvision wheels **before** the remaining requirements. No datasets, private data, third-party trained weights or external repositories are redistributed.

## Immediate end-to-end smoke test

```bash
python main.py --threads 2 smoke --out runs/smoke --device cpu
```

This creates a tiny deterministic generated dataset, trains for one epoch, saves real weights, fits validation-only calibration, evaluates held-out fixture sequences, synthesizes actual stereo WAV audio, and writes plots and metrics. The smoke configuration uses 64x64 inputs, 32 FPN channels, and no pretrained downloads; it is not the research configuration. The fixture and all its scores are **software test data, not empirical results**.

Inspect `runs/smoke/test/metrics.json`, `frames.jsonl`, `sessions.jsonl`, `cues.jsonl`, `overlays/`, `sequences/*/guidance.wav`, and `runs/smoke/figures/`. The tests include priority preemption and TTS rendering. `examples/verified_smoke/` contains selected outputs of the verified software run, clearly labeled as fixture data.

## Data preparation

Official sources:

- SANPO: https://google-research-datasets.github.io/sanpo_dataset/ and https://github.com/google-research-datasets/sanpo_dataset
- SurDis: https://github.com/kuanyewleong/surdis (download from the link in the dataset README; its data is noncommercial CC BY-NC-SA 4.0).

See [docs/DATA.md](docs/DATA.md) for the required canonical JSONL format, raw-data conversion, calibration fields, optional reference annotations and session splits. SANPO is approximately 6 TB in full; download only required session assets. The adapters use explicit intrinsics, timestamps and depth units and refuse unknown encodings. No assumed camera parameters are inserted. The actual SANPO/SurDis archives were not available during software verification; the raw-adapter tests use constructed files matching documented formats.

```bash
# Set the variables from the actual released datasets / calibration, not illustrative values.
python main.py prepare-sanpo --root "$SANPO_REAL" --name sanpo-real \
  --taxonomy configs/sanpo_taxonomy.json --out data/sanpo_real.jsonl \
  --split-file data/sanpo_real_splits.json --fps "$SANPO_FPS" --fx "$SANPO_FX"
python main.py prepare-sanpo --root "$SANPO_SYNTH" --name sanpo-synthetic \
  --taxonomy configs/sanpo_taxonomy.json --out data/sanpo_synthetic.jsonl \
  --split-file data/sanpo_synthetic_splits.json --fps "$SYNTH_FPS" --fx "$SYNTH_FX"
python main.py prepare-surdis --root "$SURDIS" --encoding "$SURDIS_ENCODING" \
  --fx "$SURDIS_FX" --fps "$SURDIS_FPS" --out data/surdis.jsonl
# If disparity encoding, add --baseline "$BASELINE_METRES" and appropriate --disparity-scale.
python main.py combine --manifests data/sanpo_real.jsonl data/sanpo_synthetic.jsonl data/surdis.jsonl --out data/all.jsonl
python main.py audit --manifest data/all.jsonl --hash-check --out runs/data_audit.json
```

Configure taxonomy channels for the actual panoptic PNG encoding and verify frame matching. Exact source split lists and independent reference labels from the manuscript were not supplied. Preserve official SurDis test sequences, correct SANPO pose conventions, review near-duplicate audit findings, and record final split manifests. `prepare-references` can project aligned future ground trajectories and derive reviewed step-direction candidates; raw pose-to-ground alignment must be established using dataset calibration. The code does not fabricate annotation tracks or substitute predictions for human labels.

## Research training and evaluation

`configs/default.yaml` implements 256x256, 128-channel FPN, AdamW (1e-4 LR, 1e-5 decay), 100 epochs, five-epoch warm-up, cosine decay, patience 12, batch 16, AMP on CUDA and modality dropout 0.3. `configs/colab.yaml` uses batch 4 and accumulation 4. Model/architecture settings are stored with each checkpoint. Use separate run folders for separate experiments.

```bash
# One seed, joint training on all supplied sources. Add --dataset to restrict sources.
python main.py train --manifest data/all.jsonl --out runs/seed0/train --seed 0 --config configs/colab.yaml
python main.py calibrate --manifest data/all.jsonl --checkpoint runs/seed0/train/best.pt \
  --out runs/seed0/cal --both-modes
python main.py evaluate --manifest data/all.jsonl --checkpoint runs/seed0/train/best.pt \
  --calibration runs/seed0/cal/calibration.json --out runs/seed0/test --render
# With genuine independent references, add --refs data/test_events.jsonl.
python main.py figures --run runs/seed0/test --out runs/seed0/figures
```

For a SANPO-only or SurDis-only experiment, use `--dataset sanpo-real sanpo-synthetic` or `--dataset surdis` consistently in training, calibration and evaluation. SurDis has no semantic masks; segmentation/walkability/ordinary obstacle losses and metrics are unavailable. SANPO-only and SurDis-only models are not fully comparable on unshared tasks. Add `--resume runs/seed0/train/latest.pt` to resume with the same configuration, manifest and seed. Only load checkpoints you trust; PyTorch checkpoint deserialization can execute code.

```bash
python main.py five-seed --manifest data/all.jsonl --out runs/five_seeds --config configs/colab.yaml
python main.py five-seed --manifest data/all.jsonl --out runs/no_structural --no-structural --config configs/colab.yaml
python main.py ablation --manifest data/all.jsonl --checkpoint runs/seed0/train/best.pt --calibration runs/seed0/cal/calibration.json --out runs/ablation
python main.py robustness --manifest data/all.jsonl --checkpoint runs/seed0/train/best.pt --calibration runs/seed0/cal/calibration.json --out runs/robustness
python main.py cross-dataset --manifest data/all.jsonl --source sanpo-real sanpo-synthetic --target surdis --out runs/transfer_sanpo_surdis --config configs/colab.yaml
python main.py paired --a runs/ablation/full/sessions.jsonl --b runs/ablation/no_temporal_gate/sessions.jsonl --metrics macro_f1 miou hazard_recall --out runs/paired.csv
```

The structural ablation must be retrained; deterministic policy ablations reuse weights. Run transfer in both directions. Target-sensor calibration uses prediction-derived components only, not target labels. `tune` requires genuine validation event references and selects a configuration only if critical-warning recall >=0.98; if no candidate meets it, it reports failure rather than relaxing the criterion. It uses a documented small grid, not every possible combination from Table 6. Use validation only and freeze parameters before final test evaluation. `evaluate --overrides file.json` accepts a JSON inference override dictionary; extract `best.overrides` from `tuning.json` after a successful tuning run.

## Baselines

Install `requirements-baselines.txt`. SegFormer-B1/B0 and Mask2Former (Swin-T) training/prediction adapters use the real Hugging Face model classes. YOLOv8-s uses the actual Ultralytics package and task-specific canonical boxes. Model downloads and those optional adapters were not executed in the local environment. See [docs/BASELINES.md](docs/BASELINES.md) for commands, original DFormer-S repository and the external-prediction format. The fixed-voice comparator is a clearly labeled approximation of the manuscript's fixed nearest-object/hazard voice policy, not a reproduction of the original Hsieh wearable system. A fair comparison requires the same splits and annotations, and no reporting of unavailable tasks.

## Deployment / performance

```bash
python main.py benchmark --checkpoint runs/seed0/train/best.pt --out runs/benchmark.json
pip install -r requirements-deploy.txt
python main.py export-onnx --checkpoint runs/seed0/train/best.pt --out runs/audionav.onnx
# Optional, on the actual TensorRT device:
bash scripts/build_tensorrt.sh runs/audionav.onnx runs/audionav.engine
```

The exporter checks PyTorch/ONNX numerical parity when ONNX Runtime is installed. The TensorRT script requires the appropriate JetPack/TensorRT version on the actual device. Neither ONNX nor TensorRT were installed locally and neither was verified. The network-only benchmark and sequence pipeline timings have different scopes; report hardware, warm-up, dtype, and scope. Hardware audio response latency and embedded FPS require actual measurements. No reported paper FPS has been hard-coded.

## Code map

| File | Responsibility |
|---|---|
| `audionav/model.py` | EfficientNet-B2, ResNet-style encoder, SE/spatial fusion, FPN, FCOS heads, losses and decoding |
| `audionav/data.py`, `prepare.py` | Dataset format, augmentation, metric depth, raw adapters, fixture, leakage audit |
| `audionav/navigation.py` | Algorithm 1/2: track persistence, metric corridor, TTC, severity, calibration, intent |
| `audionav/audio.py` | Algorithm 3: hybrid audio policy, priority, hysteresis, suppression, stereo WAV and offline speech |
| `audionav/references.py` | Reference trajectory projection and signed height labeling helper |
| `audionav/engine.py`, `metrics.py` | Checkpoint training, evaluation and annotation-aware metrics |
| `audionav/experiments.py` | Ablation, robustness, seeds, transfer, tuning, statistics and plots |
| `audionav/baselines.py`, `export.py` | Optional baseline integrations, portable deployment and benchmarking |
| `tests/` | Automated checks for core modules and documented raw data layouts |

## Reproducibility and known differences

Read [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md) before interpreting any result. The full configured network measured 12,241,848 parameters in the local forward check, not the manuscript's 18.7 M. Table 5's architectural component estimates are not enforced by adding unused parameters. Exact detector assignment details, class weights, corridor geometry, calibration safeguards, similarity and threshold selection not specified in the paper are documented implementation choices. The six exclusive softmax outputs are retained, while walkability and overlapping free-space/corridor representations are distinguished from source semantic annotations. For raw SANPO, only the directly mapped classes are available until independent corridor/derived-region annotations are added; do not claim six-class reference mIoU without them. A full dataset evaluation and independent event labels are needed to substantiate any reported results. Nothing in this repository asserts real-world navigation safety, human cognitive load or clinical/participant validation.

## Citation and licensing

Please cite the AudioNavAI manuscript using its final verified author list, journal and DOI when available. Cite the original SANPO and SurDis dataset papers, pretrained backbones, FCOS and baseline publications separately. The package contains newly written implementation code and no third-party datasets or pretrained weights. Dataset and dependency licenses remain with their respective owners. The project owner should select the repository's source-code license before public distribution.
