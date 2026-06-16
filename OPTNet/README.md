# OPT-Net

Reference implementation framework for **OPT-Net: Orientation-Preserving Transformer for End-to-End Oriented Object Detection in Remote Sensing Images**.

The project includes:

- Orientation-Aware Query Initialization (OAQI)
- Orientation-Consistent Cross-Attention (OCCA)
- Uncertainty-aware Matching Loss (UML)
- GWD / UGWD matching and regression
- Synthetic smoke dataset for runnable verification
- Training entry, configuration files, and environment files

## 1. Environment

```bash
conda env create -f environment.yml
conda activate optnet
```

or:

```bash
pip install -r requirements.txt
```

## 2. Smoke Test

The smoke test does not require DOTA or HRSC2016. It uses synthetic rotated boxes
to verify that the model, matcher, losses, and optimizer can run end-to-end.

If PyTorch has not been installed yet, you can first check the project structure:

```bash
python tools/check_project.py
```

After installing the environment, run:

```bash
python tools/smoke_test.py --config configs/smoke.yaml
```

Expected output:

```text
step=000 loss_total=...
step=001 loss_total=...
Smoke test finished.
```

## 3. Train With Synthetic Data

```bash
python tools/train.py --config configs/smoke.yaml
```

## 4. Connect Real DOTA/HRSC Data

The model expects each target dictionary to contain:

```python
{
    "labels": LongTensor[num_objects],
    "boxes": FloatTensor[num_objects, 5]  # normalized cx, cy, w, h, theta
}
```

where `theta` is in radians and constrained to `(-pi/2, pi/2]`.

For DOTA/HRSC2016, implement dataset conversion in `optnet/data/rotated_coco.py`
or add your own dataset class. The training loop already accepts the above target
format.

## 5. Project Structure

```text
OPTNet/
  configs/
  optnet/
    data/
    engine/
    losses/
    models/
    utils/
  tools/
  requirements.txt
  environment.yml
```

## 6. Notes

This repository is a clean research-code framework. Benchmark submission,
DOTA image cropping/merging, and official mAP evaluation scripts should be added
according to the target dataset protocol.
