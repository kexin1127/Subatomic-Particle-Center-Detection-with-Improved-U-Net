"""
Center-of-Gravity (CoG) baseline for cluster center localization.

Can be run directly:
    python src/baselines/center_of_gravity.py --data data/testing_data_10000_30.txt --window 5
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
import matplotlib.pyplot as plt

from src.utils.data_loader import read_event_file
from src.utils.metrics import summarize_metrics


def compute_local_cog(image, center, window=5):
    """
    Local Center-of-Gravity estimate within a window x window patch.

    Pixel coordinates are shifted by +0.5 to represent the centre of each pixel
    cell, removing the systematic half-pixel bias of integer-grid averaging.

    Parameters
    ----------
    image  : 2-D numpy array (H, W)
    center : (y, x) seed coordinate
    window : side length of the local window in pixels

    Returns
    -------
    [cog_y, cog_x] sub-pixel refined center
    """
    y0, x0 = int(center[0]), int(center[1])
    half = window // 2

    x_min, x_max = max(x0 - half, 0), min(x0 + half + 1, image.shape[1])
    y_min, y_max = max(y0 - half, 0), min(y0 + half + 1, image.shape[0])

    sub   = image[y_min:y_max, x_min:x_max]
    total = sub.sum()
    if total == 0:
        return list(center)

    xs, ys = np.meshgrid(
        np.arange(x_min, x_max) + 0.5,
        np.arange(y_min, y_max) + 0.5,
    )
    cog_x = (xs * sub).sum() / total
    cog_y = (ys * sub).sum() / total
    return [cog_y, cog_x]


def evaluate_cog(num_clusters_list, cluster_coords, images, window_size=5, n_events=1000):
    """
    Run CoG on n_events events and print summary metrics + error histograms.

    Parameters
    ----------
    num_clusters_list : list of int
    cluster_coords    : array-like, shape (n_events, n_clusters, 2)  — (Y, X)
    images            : np.ndarray, shape (n_events, 64, 64)
    window_size       : CoG window side length
    n_events          : how many events to evaluate
    """
    all_dx, all_dy = [], []

    for j in range(min(n_events, len(images))):
        for i in range(num_clusters_list[j]):
            pred = compute_local_cog(images[j], cluster_coords[j, i], window_size)
            true = cluster_coords[j, i]
            all_dx.append(pred[0] - true[0])
            all_dy.append(pred[1] - true[1])

    summarize_metrics(all_dx, all_dy, label=f"CoG (window={window_size})")
    _plot_error_histograms(all_dx, all_dy, title=f"CoG Error Distribution (window={window_size})")


def _plot_error_histograms(dx, dy, title=""):
    dx, dy = np.array(dx), np.array(dy)
    lim = max(np.abs(dx).max(), np.abs(dy).max())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, errors, label in zip(axes, [dx, dy], ["X Error", "Y Error"]):
        ax.hist(errors, bins=100, edgecolor="black", alpha=0.7)
        ax.set_xlim(-lim, lim)
        ax.set_title(label)
        ax.set_xlabel("Error (px)")
        ax.set_ylabel("Frequency")
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Center-of-Gravity baseline.")
    parser.add_argument("--data",     required=True, help="Path to cluster data file")
    parser.add_argument("--window",   type=int, default=5,    help="CoG window size (default: 5)")
    parser.add_argument("--n-events", type=int, default=1000, help="Events to evaluate (default: 1000)")
    args = parser.parse_args()

    n_clusters, coords, imgs = read_event_file(args.data, max_events=args.n_events)
    evaluate_cog(n_clusters, coords, imgs, window_size=args.window, n_events=args.n_events)
