import numpy as np
from scipy.optimize import linear_sum_assignment
import pickle, os
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm

# ---------- 阈值 ----------
GOOD_SIG  = 0.1   # 找到阈值：±0.1 px
FAKE_CUT  = 0.5   # 假阳性阈值：>0.5 px

# ---------- 缓存推理 ----------
cache_path = 'val_inference_cache.pkl'
if os.path.exists(cache_path):
    all_pred, all_gt = pickle.load(open(cache_path, 'rb'))
else:
    net.eval()
    all_pred, all_gt = [], []
    with torch.no_grad():
        for img, gt in zip(X_val, Y_val):
            x = torch.tensor(img[None, None]).to(device)
            heat = torch.sigmoid(net(x)).squeeze().cpu().numpy()
            pred_peaks = extract_peaks(heat, thr=0.3)
            all_pred.append(pred_peaks)
            all_gt.append(gt)
    pickle.dump((all_pred, all_gt), open(cache_path, 'wb'))
def compute_xy_errors_per_image(pred, gt,
                                good_thr=0.1,
                                fake_thr=0.5):
    """
    对单张图计算匹配后的 dx, dy。
    pred / gt : list 或 ndarray，形状 (N,2)
    返回:
        x_err, y_err : list[float]，与匹配顺序一一对应
    """
    if len(pred) == 0 or len(gt) == 0:
        return [], []

    pred = np.asarray(pred, dtype=float)
    gt   = np.asarray(gt,   dtype=float)

    cost = np.linalg.norm(pred[:, None, :] - gt[None, :, :], axis=2)
    row, col = linear_sum_assignment(cost)
    dist = cost[row, col]

    # 只保留 0.1 px 内的匹配（可按需调整）
    keep = dist <= good_thr
    dx = (pred[row[keep], 0] - gt[col[keep], 0]).tolist()
    dy = (pred[row[keep], 1] - gt[col[keep], 1]).tolist()
    return dx, dy


def compute_xy_errors(pred, gt):
    global total, true_positive, fake
    """Matches predicted and ground truth points and returns per-axis errors."""
    if len(pred) == 0 or len(gt) == 0:
        return [], []

    pred = np.array(pred)
    gt = np.array(gt)

    total += len(gt)

    cost_matrix = np.linalg.norm(pred[:, None, :] - gt[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matched_pred = pred[row_ind]
    matched_gt = gt[col_ind]
    errors = matched_pred - matched_gt
    dx = errors[:, 0]
    dy = errors[:, 1]

    sqrted_errors = np.sqrt(dx ** 2 + dy ** 2)
    true_positive += np.sum(sqrted_errors < 0.1)
    fake += np.sum(sqrted_errors > 0.5)

    return dx.tolist(), dy.tolist()



true_positive = 0
total = 0
fake = 0
all_dx=[]
all_dy=[]

# ---------- 逐张打印 predicted 坐标 ----------
for idx, (pred, gt) in enumerate(zip(all_pred, all_gt)):
    dx,dy=compute_xy_errors(pred,gt)
    all_dx.extend(dx)
    all_dy.extend(dy)

all_dx = np.array(all_dx)
all_dy = np.array(all_dy)
errors = np.sqrt(all_dx**2 + all_dy**2)
filtered_errors = errors[np.abs(errors - errors.mean()) <= errors.std()]

print(f"Efficiency: {(true_positive/total):.5f}")
print(f"Fake Rate: {(fake/total):.5f}")
print(f"Bias/error: {errors.mean():.5f}")
print(f"Resolution including outliers (combined): {errors.std():.5f}")
print(f"Resolution for 'good' Clusteres: {filtered_errors.std():5f}")
# print(f"X Bias/error: {all_dx.mean():.5f}")
# print(f"Y Bias/error: {all_dy.mean():.5f}")
print(f"Median error: {np.median(errors):.5f}")


