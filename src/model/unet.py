import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment
import time


class BlobDataset(Dataset):
    """Dataset that generates Gaussian heatmap targets for cluster centers."""

    def __init__(self, images, center_coords_list, sigma=0.45):
        self.images = images.astype(np.float32)
        self.coord_lists = center_coords_list
        self.sigma = sigma

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        x = self.images[idx][None, :, :]
        y = self._generate_multi_blob_heatmap(self.coord_lists[idx])
        return torch.tensor(x), torch.tensor(y)

    def _generate_multi_blob_heatmap(self, centers):
        h, w = 64, 64
        heatmap = np.zeros((h, w), dtype=np.float32)
        for x, y in centers:
            if 0 <= x < w and 0 <= y < h:
                xx, yy = np.meshgrid(np.arange(w), np.arange(h))
                heatmap += np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * self.sigma ** 2))
        heatmap = np.clip(heatmap, 0, 1)
        return heatmap[None, :, :]


class UNet(nn.Module):
    """
    Improved U-Net for sub-pixel center detection via heatmap regression.

    Architectural highlights:
    - 6-level encoder/decoder with BatchNorm + Dropout
    - Dilated convolution (dilation=2) in the bottleneck to widen receptive field
    - Sigmoid output for per-pixel heatmap probability
    """

    def __init__(self):
        super().__init__()

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Dropout(0.25),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Dropout(0.25),
            )

        # Encoder
        self.enc1 = conv_block(1, 32)
        self.enc2 = conv_block(32, 64)
        self.enc3 = conv_block(64, 128)
        self.enc4 = conv_block(128, 256)
        self.enc5 = conv_block(256, 512)
        self.enc6 = conv_block(512, 1024)

        # Bottleneck with dilated convolution
        self.bottleneck = conv_block(1024, 2048)
        self.dilated = nn.Sequential(
            nn.Conv2d(2048, 2048, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(2048),
            nn.ReLU(inplace=True),
        )

        # Decoder
        self.dec6 = conv_block(2048 + 1024, 1024)
        self.dec5 = conv_block(1024 + 512, 512)
        self.dec4 = conv_block(512 + 256, 256)
        self.dec3 = conv_block(256 + 128, 128)
        self.dec2 = conv_block(128 + 64, 64)
        self.dec1 = conv_block(64 + 32, 32)

        self.final = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        e5 = self.enc5(F.max_pool2d(e4, 2))
        e6 = self.enc6(F.max_pool2d(e5, 2))

        b = self.bottleneck(F.max_pool2d(e6, 2))
        b = self.dilated(b)

        d6 = self.dec6(torch.cat([F.interpolate(b, scale_factor=2), e6], dim=1))
        d5 = self.dec5(torch.cat([F.interpolate(d6, scale_factor=2), e5], dim=1))
        d4 = self.dec4(torch.cat([F.interpolate(d5, scale_factor=2), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, scale_factor=2), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, scale_factor=2), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2), e1], dim=1))

        return torch.sigmoid(self.final(d1))


def extract_subpixel_peaks(heatmap, threshold=0.001, size=3, window=3):
    """
    Find sub-pixel peaks via weighted centroid refinement around local maxima.

    Parameters
    ----------
    heatmap   : 2-D numpy array (H, W)
    threshold : minimum heatmap value to consider as a peak
    size      : neighbourhood size for maximum_filter
    window    : patch side length for centroid refinement (must be odd)

    Returns
    -------
    list of (cx, cy) sub-pixel coordinates
    """
    assert window % 2 == 1, "Window size must be odd."
    h, w = heatmap.shape
    offset = window // 2

    local_max = maximum_filter(heatmap, size=size)
    peak_mask = (heatmap == local_max) & (heatmap > threshold)
    peak_coords = np.argwhere(peak_mask)

    refined = []
    for y, x in peak_coords:
        x_min, x_max = max(x - offset, 0), min(x + offset + 1, w)
        y_min, y_max = max(y - offset, 0), min(y + offset + 1, h)
        patch = heatmap[y_min:y_max, x_min:x_max]
        total = patch.sum()
        if total == 0:
            continue
        xx, yy = np.meshgrid(np.arange(x_min, x_max), np.arange(y_min, y_max))
        cx = (xx * patch).sum() / total
        cy = (yy * patch).sum() / total
        refined.append((cx, cy))
    return refined


def hybrid_loss(pred, target):
    """BCE + MSE combined loss for stable heatmap regression."""
    return nn.BCELoss()(pred, target) + nn.MSELoss()(pred, target)


def peak_matching_loss(pred_peaks, true_peaks):
    """Hungarian-matched localization distance plus count mismatch penalty."""
    if len(pred_peaks) == 0 and len(true_peaks) == 0:
        return 0.0
    if len(pred_peaks) == 0 or len(true_peaks) == 0:
        return float(max(len(pred_peaks), len(true_peaks)))
    cost = np.zeros((len(pred_peaks), len(true_peaks)))
    for i, (px, py) in enumerate(pred_peaks):
        for j, (tx, ty) in enumerate(true_peaks):
            cost[i, j] = np.hypot(px - tx, py - ty)
    row_ind, col_ind = linear_sum_assignment(cost)
    return float(cost[row_ind, col_ind].sum() + abs(len(pred_peaks) - len(true_peaks)))


def train_model(X, Y_coords, epochs=25, batch_size=32, lr=5e-4):
    """
    Train the U-Net model.

    Parameters
    ----------
    X        : np.ndarray, shape (N, 64, 64)
    Y_coords : list of np.ndarray, each shape (n_clusters, 2) in (X, Y) order
    epochs   : number of training epochs
    batch_size, lr : standard hyperparameters

    Returns
    -------
    trained model (nn.Module)
    """
    start = time.time()
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    X_train, X_val, Y_train, Y_val = train_test_split(X, Y_coords, test_size=0.2, random_state=42)
    train_dl = DataLoader(BlobDataset(X_train, Y_train), batch_size=batch_size, shuffle=True)
    val_ds   = BlobDataset(X_val, Y_val)

    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = hybrid_loss(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{epochs}: loss = {total_loss / len(train_dl):.4f}")

    print(f"Training time: {time.time() - start:.1f}s")

    # Quick validation check
    model.eval()
    for i in range(min(3, len(val_ds))):
        xb, _ = val_ds[i]
        with torch.no_grad():
            pred = model(xb[None].to(device)).cpu().squeeze().numpy()
        pred_peaks = extract_subpixel_peaks(pred, threshold=0.01)
        print(f"  Val sample {i}: matching loss = {peak_matching_loss(pred_peaks, Y_val[i]):.4f}")

    return model
