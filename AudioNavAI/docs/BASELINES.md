# Baseline integration

Install `pip install -r requirements-baselines.txt`. These optional adapters require external packages and downloaded model weights. They were not exercised in the offline CPU verification. Keep the canonical input size and class IDs the same as AudioNavAI.

```bash
python main.py baseline-train-seg --name segformer-b1 --manifest data/all.jsonl --dataset sanpo-real sanpo-synthetic --out runs/segformer_b1 --config configs/colab.yaml
python main.py baseline-predict-seg --name segformer-b1 --model-path runs/segformer_b1/best --manifest data/all.jsonl --dataset sanpo-real sanpo-synthetic --out runs/segformer_b1/pred
# Replace segformer-b1 with segformer-b0 or mask2former for those baselines.
python main.py baseline-train-yolo --manifest data/all.jsonl --task obs --out runs/yolo_obs --config configs/colab.yaml
python main.py baseline-train-yolo --manifest data/all.jsonl --task haz --out runs/yolo_haz --config configs/colab.yaml
python main.py baseline-predict-yolo --manifest data/all.jsonl --predictions runs/segformer_b0/pred/predictions.jsonl --weights runs/yolo_obs/train/weights/best.pt --task obs --out runs/yolo_segformer/obs_predictions.jsonl
```

For YOLO, the conversion includes only exhaustively annotated frames/classes. SANPO's taxonomy does not distinguish bicycle separately from other categories. If no exhaustive six-class obstacle labels are supplied, the strict YOLO converter may reject the dataset; document an explicitly mapped smaller shared vocabulary or supply reviewed labels rather than treating unannotated classes as negative. The same applies to partially annotated hazards. This constraint is intentional.

To evaluate imported predictions under the fixed nearest-object TTS policy, write an override file:

```json
{"fixed_voice_baseline":true}
```

```bash
python main.py evaluate --manifest data/all.jsonl --dataset sanpo-real sanpo-synthetic --checkpoint runs/seed0/train/best.pt --external-predictions runs/segformer_b1/pred/predictions.jsonl --overrides configs/fixed_voice.json --out runs/segformer_b1/eval
```

The checkpoint provides common configuration/size and is not used for external perception. Segmentation-only models cannot supply untrained box heads: restrict reporting to their supported metrics; their audio behavior is only an approximation if inputs lack depth or hazard/obstacle information. A perception-only baseline can be combined with common geometry/risk logic for a separate controlled comparison. `FixedVoicePolicy` approximates the Hsieh-inspired fixed nearest obstacle/hazard policy described in the manuscript, not the published wearable hardware or exact source implementation.

## DFormer-S

Use the original 2024 DFormer-S configuration in the official repository https://github.com/VCIP-RGBD/DFormer, not newer DFormerv2 or DFormer++. Follow the original environment, adapt its dataset loader to the identical canonical train/validation/test splits and class IDs, train using its published configuration, then export its segmentation predictions in the interchange format below. Code for training the upstream DFormer-S is not bundled and no imitation network is labeled DFormer. Review the upstream license and release/version. The package's evaluator accepts its outputs; this is an external integration, not a locally tested standalone DFormer reproduction.

## External predictions format

One JSONL row per evaluated canonical frame:

```json
{"dataset":"sanpo-real","sequence":"session_001","timestamp":0.0,"npz":"pred_0000.npz","obs":[],"haz":[]}
```

The referenced npz contains `seg` (HxW canonical class IDs), `walk` (HxW boolean or 0/1), optional `depth` (HxW metric metres); H and W equal checkpoint input resolution. Predicted boxes are dictionaries `{ "box": [x1,y1,x2,y2], "class": 0, "score": 0.95 }` at network resolution. No missing frame is silently substituted. Export prediction records for the same test sequences and use `--external-predictions` as above. Report only supported baseline tasks and actually measured timing; the external evaluator excludes the upstream forward time, and its `model_params` field is the configuration checkpoint size, not the external baseline parameter count. Obtain baseline parameters and runtime from its own training/benchmark code.
