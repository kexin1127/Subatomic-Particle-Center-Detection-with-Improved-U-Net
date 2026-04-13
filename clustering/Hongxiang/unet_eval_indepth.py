import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm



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

    sqrted_errors = np.sqrt(dx**2 + dy**2)
    true_positive += np.sum(sqrted_errors < 0.1)
    fake += np.sum(sqrted_errors > 0.5)


    return dx.tolist(), dy.tolist()


true_positive = 0
total = 0
fake = 0

pred = [(np.float64(14.482544276614904), np.float64(5.344423242718744)), (np.float64(45.28191566456921), np.float64(16.002158109073992)), (np.float64(16.78129496404707), np.float64(17.981355157215333)), (np.float64(27.022592682640134), np.float64(22.898649838972005)), (np.float64(31.311314278411988), np.float64(40.4068275883474)), (np.float64(18.533339515122716), np.float64(42.61207600792574)), (np.float64(45.96690920828156), np.float64(43.04914859258963)), (np.float64(5.794727358349209), np.float64(45.50806277135772)), (np.float64(21.28378202931904), np.float64(45.80160001656925)), (np.float64(8.990236653854868), np.float64(57.90962731937568))]
gt = [[26.99185924, 22.90418282],
 [45.30884738, 16.01387227],
 [ 8.9901485,  57.88716898],
 [16.7626268,  17.98979665],
 [46.00009371, 43.08052909],
 [31.34284076, 40.39409486],
 [14.4788449,   5.30937086],
 [18.48969867, 42.60175752],
 [ 5.7972189,  45.50847442],
 [21.30551826, 45.76597995],]

x_error, y_error = compute_xy_errors(pred, gt)

print(x_error)
print(y_error)