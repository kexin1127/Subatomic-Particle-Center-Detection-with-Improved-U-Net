# Subatomic Particle Center Detection with Heatmap Regression and Enhanced U-Net

> **Hongxiang Liang\*, Kexin Xiao\*, Jinghao Li, Mengyuan Qi†, Yongqi Song**
>
> \* Equal contribution &nbsp;&nbsp; † Corresponding author

## Abstract

Accurate localization of object centers in dense two-dimensional data is a fundamental task in computer vision and scientific image analysis. Traditional methods, such as the Center of Gravity (CoG) and density-based clustering, often fail in high-occupancy conditions where clusters overlap and noise obscures spatial boundaries.

This repository provides the code for our improved U-Net model for **sub-pixel center detection via heatmap regression**, along with baseline implementations (CoG) and evaluation utilities. The model incorporates:

- **Dilated convolution** in the bottleneck layer to expand the receptive field
- **Hybrid loss function** combining MSE and BCE for stable convergence
- **Sub-pixel peak detection** via weighted centroid refinement

Evaluated on simulated Time Projection Chamber (TPC) detector images, our method achieves:

| Method | Efficiency | Bias (px) | Resolution (px) |
|--------|-----------|-----------|-----------------|
| Center of Gravity | — | — | — |
| **Improved U-Net (ours)** | **84.56%** | **0.0732** | **< 0.1** |

---

## Repository Structure

```
.
├── src/
│   ├── model/
│   │   └── unet.py              # U-Net architecture + training utilities
│   ├── baselines/
│   │   └── center_of_gravity.py # CoG baseline implementation
│   └── utils/
│       ├── data_loader.py       # Data parsing utilities
│       └── metrics.py           # Precision, bias, and resolution metrics
├── scripts/
│   ├── train.py                 # Training entry point
│   └── evaluate.py              # Evaluation and visualization
├── data/
│   └── README.md                # Data format description
├── environment.yaml             # Full conda environment
└── requirements.txt             # Minimal pip requirements
```

---

## Installation

### Option A — Conda (recommended)

```bash
conda env create -f environment.yaml
conda activate DATA_AI
```

### Option B — pip

```bash
pip install -r requirements.txt
```

> **Hardware note:** The model auto-detects MPS (Apple Silicon), CUDA, or CPU.

---

## Data Format

Each `.txt` data file encodes a sequence of detector events. Each event:

1. An integer `N` — number of cluster centers
2. `N` lines of `y x` float coordinates (ground-truth centers)
3. A 64×64 integer pixel grid (detector image), row by row

See [`data/README.md`](data/README.md) for full details.

---

## Usage

### Training

```bash
python scripts/train.py --data path/to/Clusters_2D_25000_80.txt --epochs 100 --output model.pth
```

### Evaluation / Visualization

```bash
python scripts/evaluate.py --data path/to/Clusters_2D_10000_60.txt --model model.pth
```

### CoG Baseline

```bash
python src/baselines/center_of_gravity.py --data path/to/testing_data_10000_30.txt --window 5
```

---

## Citation

```bibtex
@article{liang2025unet,
  title   = {Subatomic Particle Center Detection with Heatmap Regression and Enhanced U-Net},
  author  = {Liang, Hongxiang and Xiao, Kexin and Li, Jinghao and Qi, Mengyuan and Song, Yongqi},
  year    = {2025}
}
```

---

## Authors

| Name | Institution | Contact |
|------|-------------|---------|
| Hongxiang Liang | University of North Carolina at Chapel Hill | hxl@unc.edu |
| Kexin Xiao | Shanghai Jiao Tong University | xiaokexin2006@gmail.com |
| Jinghao Li | Island Pacific Academy | jinghaoli2015@gmail.com |
| Mengyuan Qi | Sun Yat-sen University | qimy5@mail2.sysu.edu.cn |
| Yongqi Song | Dalian University of Technology | dpy010@mail.dlut.edu.cn |
