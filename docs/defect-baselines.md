# Terminal block defect baselines

`scripts/defect_baselines.py` accepts front and back images of one piece. The OpenCV atlas aligns each view with an intact reference and scores regions such as screw heads and rail feet. EfficientAD scores each view with a trained anomaly detector. Run either method on its own or use both in voting mode.

## Prepare the data

The [pair collector](https://github.com/uniaugr/forgis-hackathon-ur3e/tree/joseph/defect-pair-collector#collect-front-and-back-image-pairs) saves `front.jpg` from the head camera (`cam2`) and `back.jpg` from the wrist camera (`cam1`) while the gripper holds the part in one pose. Pass those files directly to the inspection command. Use a config for the same geometry and color as the piece under inspection.

Keep all captures of one physical piece in the same split. Choose good reference images for the atlas and collect good training and validation images for EfficientAD. Use separate good and defective validation examples to set defect thresholds. Hold out distinct good and defective pieces for the final comparison. Include the available defect types and realistic variations in grip and lighting.

Here's an example layout for one geometry and color. Use the same front/back convention in each folder.

```text
captures/defect-baselines/rs_blue/
  front/train_good/
  front/val_good/
  back/train_good/
  back/val_good/
  atlas/front_reference.jpg
  atlas/back_reference.jpg
  models/
  config.json
```

## Configure the atlas and EfficientAD

Save a JSON config with the structure below. The Atlas method needs the `atlas` section and EfficientAD needs the `efficientad` section. Voting uses both. Paths are relative to the config file. The rectangles and thresholds are examples. Set them for the images from your camera poses.

```json
{
  "atlas": {
    "front": {
      "reference": "atlas/front_reference.jpg",
      "anchor": [100, 100, 120, 100],
      "min_alignment": 0.8,
      "max_shift_px": 20,
      "regions": [
        {"name": "left_foot", "rect": [80, 230, 80, 70], "method": "missing_edges", "threshold": 0.25},
        {"name": "screw", "rect": [160, 100, 60, 60], "method": "difference", "pixel_threshold": 30, "threshold": 0.2}
      ]
    },
    "back": {
      "reference": "atlas/back_reference.jpg",
      "anchor": [100, 100, 120, 100],
      "min_alignment": 0.8,
      "max_shift_px": 20,
      "regions": [
        {"name": "right_foot", "rect": [230, 230, 80, 70], "method": "missing_edges", "threshold": 0.25}
      ]
    }
  },
  "efficientad": {
    "front": {"checkpoint": "models/front.ckpt", "threshold": 0.5, "image_size": 256},
    "back": {"checkpoint": "models/back.ckpt", "threshold": 0.5, "image_size": 256}
  }
}
```

The atlas aligns translation in images of the same dimensions. Use a stable, textured housing patch for the anchor and keep the inspected features outside that patch. Rectangles use `[x, y, width, height]` in reference-image pixels. `missing_edges` scores the fraction of reference edges without a nearby observed edge. `difference` scores the fraction of pixels whose absolute grayscale difference reaches `pixel_threshold`.

EfficientAD uses the maximum score in its normalized anomaly map. If you use `crop` in the config, apply the same `[x, y, width, height]` crop to the corresponding training and normal validation images. The configured `image_size` should match the training run. Check scores on validation pieces before selecting thresholds, then compare missed defects, false rejects, and inconclusive results on the held-out pieces.

## Run the atlas

The atlas uses OpenCV and NumPy from the repository's existing camera dependencies.

```bash
uv run --locked python scripts/defect_baselines.py inspect --method atlas \
  --config captures/defect-baselines/rs_blue/config.json --front front.jpg --back back.jpg
```

## Train and run EfficientAD

Use a separate Python 3.12 environment for Anomalib. The command below selects the CUDA 12.4 PyTorch wheels on Linux. For CPU wheels on Linux, use `--torch-backend cpu`. On macOS, omit the backend option.

```bash
uv venv --python 3.12 .venv-baselines
uv pip install --python .venv-baselines/bin/python \
  'anomalib[vlm,clip]==2.1.0' 'pandas<3' requests tensorboard \
  'torch==2.6.0' 'torchvision==0.21.0' --torch-backend cu124
```

Train one model for each view of a product configuration. Both folders in this command contain good pieces only. Anomalib downloads pretrained teacher weights and Imagenette on first use when they are absent. Use `--device cpu` for training on a CPU.

```bash
.venv-baselines/bin/python scripts/defect_baselines.py train-efficientad \
  --train-good captures/defect-baselines/rs_blue/front/train_good \
  --val-good captures/defect-baselines/rs_blue/front/val_good \
  --output captures/defect-baselines/rs_blue/models/front.ckpt \
  --imagenette captures/defect-baselines/imagenette --device gpu --epochs 100
```

Repeat with the back directories and save `models/back.ckpt`. Use the checkpoints from those runs to inspect a pair. Inference uses the CPU by default. Add `--device cuda` to use an NVIDIA GPU.

```bash
.venv-baselines/bin/python scripts/defect_baselines.py inspect --method efficientad \
  --config captures/defect-baselines/rs_blue/config.json --front front.jpg --back back.jpg
```

## Run both methods

```bash
.venv-baselines/bin/python scripts/defect_baselines.py inspect --method vote \
  --config captures/defect-baselines/rs_blue/config.json --front front.jpg --back back.jpg
```

The CLI returns JSON with scores, thresholds and a decision for each view. A method reports `broken` if either view detects damage and `intact` if both views pass. Voting reports `broken` if either method reports damage and `intact` if both methods pass. Other cases are `inconclusive`. The CLI exits with code 2 for inconclusive results, 0 for either completed verdict, and 1 for a command error. EfficientAD latency in this CLI includes loading the checkpoints.

Run the offline atlas and voting regression check with `uv run --locked python tests/test_defect_baselines.py`.
