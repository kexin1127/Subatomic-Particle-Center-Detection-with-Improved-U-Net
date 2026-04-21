"""
Training entry point for the improved U-Net heatmap regression model.

Usage
-----
python scripts/train.py --data path/to/Clusters_2D_25000_80.txt --epochs 100
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch

from src.utils.data_loader import read_data_file
from src.model.unet import train_model


def parse_args():
    p = argparse.ArgumentParser(description="Train the improved U-Net center detector.")
    p.add_argument("--data",       required=True,        help="Path to cluster data file (*.txt)")
    p.add_argument("--epochs",     type=int,   default=100,  help="Training epochs (default: 100)")
    p.add_argument("--batch-size", type=int,   default=32,   help="Batch size (default: 32)")
    p.add_argument("--lr",         type=float, default=5e-4, help="Learning rate (default: 5e-4)")
    p.add_argument("--output",     default=None,         help="Output .pth filename (default: unet_<N>ep.pth)")
    return p.parse_args()


def main():
    args = parse_args()
    out_path = args.output or f"unet_{args.epochs}ep.pth"

    print(f"Loading data: {args.data}")
    coords, images = read_data_file(args.data)
    X = np.array(images, dtype=np.float32)
    print(f"Dataset size: {len(X)} events")

    model = train_model(X, coords, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

    torch.save(model.state_dict(), out_path)
    print(f"Model saved → {out_path}")


if __name__ == "__main__":
    main()
