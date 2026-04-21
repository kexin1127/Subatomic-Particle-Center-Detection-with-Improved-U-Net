import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_xy_errors(pred, gt, tp_threshold=0.1, fake_threshold=0.5):
    """
    Hungarian-match predicted centers to ground truth and return per-axis errors.

    Parameters
    ----------
    pred, gt : list of (x, y) tuples

    Returns
    -------
    dx, dy          : lists of signed errors for matched pairs
    n_true_positive : matches with Euclidean distance < tp_threshold
    n_fake          : matches with Euclidean distance > fake_threshold
    """
    if len(pred) == 0 or len(gt) == 0:
        return [], [], 0, 0

    pred_arr = np.array(pred)
    gt_arr   = np.array(gt)

    cost = np.linalg.norm(pred_arr[:, None, :] - gt_arr[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)

    errors = pred_arr[row_ind] - gt_arr[col_ind]
    dist   = np.sqrt((errors ** 2).sum(axis=1))

    n_tp   = int((dist < tp_threshold).sum())
    n_fake = int((dist > fake_threshold).sum())
    return errors[:, 0].tolist(), errors[:, 1].tolist(), n_tp, n_fake


def compute_precision(true_coords_list, pred_coords_list, threshold=0.5):
    """Fraction of matched pairs within `threshold` pixels."""
    tp = fp = 0
    for t, p in zip(true_coords_list, pred_coords_list):
        d = np.sqrt((t[0] - p[0]) ** 2 + (t[1] - p[1]) ** 2)
        if d < threshold:
            tp += 1
        else:
            fp += 1
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def compute_bias(true_coords_list, pred_coords_list):
    """Mean Euclidean distance between matched pairs."""
    dists = [np.sqrt((t[0]-p[0])**2 + (t[1]-p[1])**2)
             for t, p in zip(true_coords_list, pred_coords_list)]
    return float(np.mean(dists))


def compute_resolution(true_coords_list, pred_coords_list):
    """Standard deviation of Euclidean distances (spatial resolution)."""
    dists = [np.sqrt((t[0]-p[0])**2 + (t[1]-p[1])**2)
             for t, p in zip(true_coords_list, pred_coords_list)]
    return float(np.std(dists))


def summarize_metrics(all_dx, all_dy, label=""):
    """Print efficiency, fake rate, bias, and resolution from error arrays."""
    dx   = np.array(all_dx)
    dy   = np.array(all_dy)
    dist = np.sqrt(dx ** 2 + dy ** 2)

    total    = len(dist)
    tp       = int((dist < 0.1).sum())
    fake     = int((dist > 0.5).sum())
    filtered = dist[np.abs(dist - dist.mean()) <= dist.std()]

    prefix = f"[{label}] " if label else ""
    print(f"{prefix}Efficiency  : {tp / total:.4f}  ({tp}/{total})")
    print(f"{prefix}Fake rate   : {fake / total:.4f}  ({fake}/{total})")
    print(f"{prefix}Bias (mean) : {dist.mean():.5f} px")
    print(f"{prefix}Resolution  : {dist.std():.5f} px  (all)")
    print(f"{prefix}Resolution  : {filtered.std():.5f} px  (outliers removed)")
    print(f"{prefix}Median error: {np.median(dist):.5f} px")
