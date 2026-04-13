import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from skimage.filters import window
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def compute_local_cog(image, center, window=5):

    y0, x0 = int(center[0]), int(center[1])
    half_w = window // 2


    x_min = max(x0 - half_w, 0)
    x_max = min(x0 + half_w + 1, image.shape[1])
    y_min = max(y0 - half_w, 0)
    y_max = min(y0 + half_w + 1, image.shape[0])


    sub_img = image[y_min:y_max, x_min:x_max]


    xs, ys = np.meshgrid(np.arange(x_min, x_max)+0.5, np.arange(y_min, y_max)+0.5)

    total_intensity = np.sum(sub_img)
    if total_intensity == 0:
        return center

    cog_x = np.sum(xs * sub_img) / total_intensity
    cog_y = np.sum(ys * sub_img) / total_intensity
    # print("cog_x", cog_x)
    # print("cog_y", cog_y)
    return [cog_y,cog_x]


def read_event_file(filepath, max_events=1000):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    num_clusters_lis = []
    cluster_coords = []
    image_lis = []
    x = 0
    event_count = 0

    while x < len(lines) and event_count < max_events:
        num_clusters = int(lines[x].strip())
        num_clusters_lis.append(num_clusters)

        coords = []
        for i in range(x+1, x+1 + num_clusters):
            cx, cy = map(float, lines[i].strip().split())
            coords.append((cx, cy))
        cluster_coords.append(coords)

        # 读取图像像素值
        pixel_values = []
        line_idx = x + 1 + num_clusters
        while len(pixel_values) < 64 * 64:
            pixel_values.extend([float(a) for a in lines[line_idx].strip().split()])
            line_idx += 1

        image = np.array(pixel_values).reshape((64, 64))
        image_lis.append(image)

        x = line_idx  # 移动到下一个事件起点
        event_count += 1

    return num_clusters_lis, np.array(cluster_coords, dtype=object), np.array(image_lis)


num_clusters_lis1,cluster_coords1, image_lis1=read_event_file('../data/testing_data_10000_30.txt')


window_size=5
predict_value=[]
for j in range(1000):
    predict_cords=[]
    for i in range(num_clusters_lis1[j]):
        coor=compute_local_cog(image_lis1[j], cluster_coords1[j,i],window_size)
        predict_cords.append(coor)
    predict_value.append(predict_cords)

predict_value = np.array(predict_value)
true_value=cluster_coords1

# print(predict_value)
error=predict_value-true_value

true_positive=0
fake=0

x_error=[]
y_error=[]

for i in range(1000):
    for j in range(20):
        x_error.append(error[i,j,0])
        y_error.append(error[i,j,1])

x_error = np.array(x_error)
y_error = np.array(y_error)

sqrted_errors = np.sqrt(x_error**2 + y_error**2)
true_positive += np.sum(sqrted_errors < 0.1)
fake += np.sum(sqrted_errors > 0.5)
total=len(x_error)
filtered_errors = sqrted_errors[np.abs(sqrted_errors - sqrted_errors.mean()) <= sqrted_errors.std()]

print(f"Efficiency: {(true_positive/total):.5f}")
print(f"Fake Rate: {(fake/total):.5f}")
print(f"Bias/error: {sqrted_errors.mean():.5f}")
print(f"Resolution including outliers (combined): {sqrted_errors.std():.5f}")
print(f"Resolution for 'good' Clusteres: {filtered_errors.std():5f}")
# print(f"X Bias/error: {all_dx.mean():.5f}")
# print(f"Y Bias/error: {all_dy.mean():.5f}")
print(f"Median error: {np.median(sqrted_errors):.5f}")


# 创建两个子图
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# 绘制x误差的直方图
axes[0].hist(x_error, bins=100, color='blue', edgecolor='black', alpha=0.7)
axes[0].set_title('X Error Histogram')
axes[0].set_xlabel('X Error')
axes[0].set_ylabel('Frequency')

# 绘制y误差的直方图
axes[1].hist(y_error, bins=100, color='green', edgecolor='black', alpha=0.7)
axes[1].set_title('Y Error Histogram')
axes[1].set_xlabel('Y Error')
axes[1].set_ylabel('Frequency')

# 显示图表
# 计算误差的最大值并设置坐标范围，使得两个图的范围一致
x_range = max(np.abs(x_error.min()), np.abs(x_error.max()))
y_range = max(np.abs(y_error.min()), np.abs(y_error.max()))
max_range = max(x_range, y_range)  # 选择更大的范围，以便两个图的范围一致

# 手动设置坐标轴范围
axes[0].set_xlim(-max_range, max_range)  # x轴范围
axes[1].set_xlim(-max_range, max_range)  # y轴范围

# 保证 y 轴范围对称
axes[0].set_ylim(0, np.max(np.histogram(x_error, bins=100)[0]))  # 根据频率的最大值设置 y 轴范围
axes[1].set_ylim(0, np.max(np.histogram(y_error, bins=100)[0]))  # 根据频率的最大值设置 y 轴范围

# fig.text(0.5, 0.02, f'Window size: {window_size}', ha='center', fontsize=15)

# 显示图表
plt.tight_layout()
plt.show()
# print(round(x_error.mean(),8))
# print(round(y_error.mean(),8))
# print(round(x_error.std(),8))
# print(round(y_error.std(),8))

# print(image_lis1)




# # 绘制预测值和真实值对比
# true_value1=cluster_coords1[0]
# predict_value1=predict_value[0]
# plt.scatter(true_value1[:, 0], true_value1[:, 1], color='blue', label='true',alpha=0.7)
# plt.scatter(predict_value1[:, 0], predict_value1[:, 1], color='red', label='predicted',alpha=0.8,marker='x')
# plt.legend()
#
# plt.xlabel('Dimension 1')
# plt.ylabel('Dimension 2')
# plt.title('compare')
# plt.legend()
# plt.show()





# # 计算均方误差 (MSE)
# mse = mean_squared_error(true_value, predict_value)
# print("均方误差 (MSE):", mse)
#
# # 计算均方根误差 (RMSE)
# rmse = np.sqrt(mse)
# print("均方根误差 (RMSE):", rmse)
#
# # 计算平均绝对误差 (MAE)
# mae = mean_absolute_error(true_value, predict_value)
# print("平均绝对误差 (MAE):", mae)
#
# # 计算 R² 系数
# r2 = r2_score(true_value, predict_value)
# print("R² 系数:", r2)






# np.savetxt('my_array.txt', image_lis1[0], fmt='%.4f')  # 可以调整精度

