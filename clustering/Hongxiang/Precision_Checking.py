import numpy as np

# 计算欧几里得距离
def euclidean_distance(true_coords, pred_coords):
    return np.sqrt((true_coords[0] - pred_coords[0]) ** 2 + (true_coords[1] - pred_coords[1]) ** 2)

# 计算 Precision、Recall 和 F1 Score
def compute_precision_recall_f1(true_coords_list, pred_coords_list, threshold=0.5):
    tp, fp, fn = 0, 0, 0

    # 遍历每一对真实坐标和预测坐标
    for true_coords, pred_coords in zip(true_coords_list, pred_coords_list):
        # 计算每一对坐标的欧几里得距离
        distance = euclidean_distance(true_coords, pred_coords)

        # 判断是否为正类
        if distance < threshold:
            tp += 1  # True Positive
        else:
            fp += 1  # False Positive
            fn += 0  # False Negative

    # 计算 Precision、Recall 和 F1
    """
    这3个值好像算出来会一样，因为我们这个案例好像没办法去判断到底是fp还是fn，所以就只看precision吧
    """
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    # recall = tp / (tp + fn) if tp + fn > 0 else 0
    # f1 = 2 * (precision * recall) / (precision + recall) if precision + recall > 0 else 0

    return precision

def compute_bias(true_coords_list, pred_coords_list):
    # 计算所有样本的平均距离
    distances = [euclidean_distance(true_coords, pred_coords) for true_coords, pred_coords in zip(true_coords_list, pred_coords_list)]
    mean_distance = np.mean(distances)
    return mean_distance

def compute_resolution(true_coords_list, pred_coords_list):
    # 计算每个预测和真实坐标的距离
    distances = [euclidean_distance(true_coords, pred_coords) for true_coords, pred_coords in zip(true_coords_list, pred_coords_list)]
    std_dev = np.std(distances)  # 计算标准差（分辨率）
    return std_dev



# 示例：真实坐标和预测坐标
"""
    数据的格式是这样的
"""
true_coords = np.array([[10, 20], [30, 40], [50, 60]])
pred_coords = np.array([[10.5, 20.2], [29.9, 39.5], [50.2, 60.1]])

# 计算 Precision, Recall, F1
precision = compute_precision_recall_f1(true_coords, pred_coords)
bias=compute_bias(true_coords, pred_coords)
resolution=compute_resolution(true_coords, pred_coords)
print(f"Precision: {precision}, bias:{bias}, Resolution:{resolution}")