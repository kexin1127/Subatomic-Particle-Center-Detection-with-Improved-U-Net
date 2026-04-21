"""
Evaluation and visualization entry point for the trained U-Net model.

Usage
-----
# Visualize predictions on first 10 images
python scripts/evaluate.py --data path/to/Clusters_2D_10000_60.txt --model unet_100ep.pth

# Metrics only (no plot window)
python scripts/evaluate.py --data path/to/Clusters_2D_10000_60.txt --model unet_100ep.pth --no-plot
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch
import matplotlib.pyplot as plt

from src.utils.data_loader import read_data_file
from src.model.unet import UNet, extract_subpixel_peaks
from src.utils.metrics import compute_xy_errors, summarize_metrics


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate the U-Net center detector.")
    p.add_argument("--data",      required=True,         help="Path to cluster data file (*.txt)")
    p.add_argument("--model",     required=True,         help="Path to model weights (*.pth)")
    p.add_argument("--n-plot",    type=int, default=10,  help="Images to visualize (default: 10)")
    p.add_argument("--threshold", type=float, default=0.3, help="Peak detection threshold (default: 0.3)")
    p.add_argument("--no-plot",   action="store_true",   help="Skip visualization, print metrics only")
    return p.parse_args()


def main():
    args = parse_args()

    device = torch.device(
        "mps"  if torch.backends.mps.is_available()  else
        "cuda" if torch.cuda.is_available()           else
        "cpu"
    )
    print(f"Device: {device}")

    print(f"Loading data:  {args.data}")
    coords_list, image_array = read_data_file(args.data)
    X = np.array(image_array, dtype=np.float32)

    print(f"Loading model: {args.model}")
    model = UNet().to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()

    all_dx, all_dy = [], []
    pred_coords_all = []

    for i in range(len(X)):
        inp = torch.tensor(X[i][None, None], dtype=torch.float32).to(device)
        with torch.no_grad():
            heatmap = model(inp).cpu().squeeze().numpy()
        pred = extract_subpixel_peaks(heatmap, threshold=args.threshold)
        pred_coords_all.append(pred)

        dx, dy, _, _ = compute_xy_errors(pred, coords_list[i])
        all_dx.extend(dx)
        all_dy.extend(dy)

    print(f"\n=== Results on {len(X)} events ===")
    summarize_metrics(all_dx, all_dy, label="U-Net")

    if not args.no_plot:
        n_show = min(args.n_plot, len(X))
        cols   = min(5, n_show)
        rows   = (n_show + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
        axes = np.array(axes).reshape(-1) if n_show > 1 else [axes]

        for i in range(n_show):
            gt   = np.array(coords_list[i])
            pred = np.array(pred_coords_all[i])
            ax   = axes[i]
            ax.imshow(X[i], cmap="gray")
            if gt.size > 0:
                ax.scatter(gt[:, 0], gt[:, 1], c="red",  s=20, label="GT")
            if pred.size > 0 and pred.ndim == 2:
                ax.scatter(pred[:, 0], pred[:, 1], c="lime", marker="x", s=20, label="Pred")
            ax.set_title(f"#{i}", fontsize=8)
            ax.axis("off")
            if i == 0:
                ax.legend(fontsize=6, loc="lower right")

        plt.suptitle(f"U-Net Predictions  |  {os.path.basename(args.model)}", fontsize=11)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
