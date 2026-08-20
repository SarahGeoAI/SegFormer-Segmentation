# SegFormer for Geomorphic Landform Segmentation

Companion code for the paper:

> **SegFormer and SegFormer-UNet for anthropogenic geomorphic feature extraction from land surface parameters** — *Sarah Farhadpour, Aaron E. Maxwell, and Behnam Solouki* — *[Under Review]* 

This repository contains the scripts used for semantic segmentation of geomorphic landforms (terraces, valley fills, and minebench areas) from remote sensing imagery, comparing SegFormer, SegUNet, and UNet architectures.

---

## Repository Contents

| File | Description |
|---|---|
| `SegFormer.py` | Custom SegFormer model: Mix Transformer (MiT) encoder + all-MLP decoder |
| `FocalTverskyLoss.py` | Focal Tversky Loss function for class-imbalanced pixel-wise segmentation |
| `Training.ipynb` | Full training pipeline: dataset class, augmentation, training loop, checkpointing |
| `Bootstrap_Assessments.ipynb` | Model evaluation with bootstrapped confidence intervals |
| `Models_Assessments.ipynb` | Per-class F1, Recall, and Precision breakdown |
| `Computational_Cal.ipynb` | FLOPs and parameter count comparison across model variants |
| `ImbalanceRatio_Area_IoU.ipynb` | Class imbalance analysis, spatial extent, and boundary IoU metrics |

---

## Requirements

```
torch
segmentation_models_pytorch
albumentations
torchmetrics
calflops
rasterio
scipy
geopandas
pandas
numpy
matplotlib
```

Install with:
```bash
pip install torch segmentation_models_pytorch albumentations torchmetrics calflops rasterio scipy geopandas pandas numpy matplotlib
```

---

## Data

Each notebook has a configuration cell at the top with two variables to update before running:

```python
DATA_PATH  = "/data/geomorphonsCases"  # directory containing the image chip datasets
MODEL_PATH = "/data/SegFormer"         # directory for saved models, predictions, and outputs
```

The dataset (`DATA_PATH`) should be organized as:

```
DATA_PATH/
  terraces/train/chips/
  terraces/val/chips/
  terraces/test/chips/
  vfills/train/chips/
  vfills/val/chips/
  vfills/test/chips/
  minebench/chips/train/
  minebench/chips/val/
  mineBench/test/
```

---

## Models

Three architectures are evaluated:
- **SegFormer** — MiT encoder (b0–b5) + custom all-MLP decoder
- **SegUNet** — MiT encoder + UNet-style decoder
- **UNet** — ResNet34 encoder (baseline)

All models are trained with AdamW, layer-wise learning rates, and Focal Tversky Loss.

---

## Citation

If you use this code, please cite our paper:

```bibtex
@article{[key],
  author  = {},
  title   = {},
  journal = {},
  year    = {},
  doi     = {}
}
```
