import numpy as np
import matplotlib.pyplot as plt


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


def generate_heatmaps_from_arrays(cluster_coords, image_lis, sigma=1.5, truncate=3):
    """
    cluster_coords: [num_images, num_clusters, 2] → 每张图的真实簇中心坐标
    image_lis: [num_images, H, W] → 原图灰度图像，用于确定大小
    sigma: 高斯标准差
    truncate: 控制高斯窗口范围，默认 3σ，即窗口为 6σ+1
    """
    num_images = len(image_lis)
    heatmaps = []

    for idx in range(num_images):
        H, W = image_lis[idx].shape
        heatmap = np.zeros((H, W), dtype=np.float32)

        for coord in cluster_coords[idx]:
            x, y = coord
            x_center = x + 0.5
            y_center = y + 0.5

            # 限定高斯计算窗口大小
            radius = int(truncate * sigma)
            x_min = max(0, int(np.floor(x_center)) - radius)
            x_max = min(W, int(np.ceil(x_center)) + radius + 1)
            y_min = max(0, int(np.floor(y_center)) - radius)
            y_max = min(H, int(np.ceil(y_center)) + radius + 1)

            # 网格坐标
            xv, yv = np.meshgrid(np.arange(x_min, x_max), np.arange(y_min, y_max))
            gaussian = np.exp(-((xv - x_center) ** 2 + (yv - y_center) ** 2) / (2 * sigma ** 2))

            # 累加到热力图指定区域
            heatmap[y_min:y_max, x_min:x_max] += gaussian

        # 限制最大值为1（多个高斯重叠可能 >1）
        heatmap = np.clip(heatmap, 0, 1)
        heatmaps.append(heatmap)

    return np.array(heatmaps)


# def show_images_with_heatmaps(images, heatmaps, num_show=5, cmap_image='gray', cmap_heatmap='hot'):
#     num_show = min(num_show, len(images))
#     plt.figure(figsize=(10, 2 * num_show))
#
#     for i in range(num_show):
#         # 原图
#         plt.subplot(num_show, 2, 2 * i + 1)
#         plt.imshow(images[i], cmap=cmap_image)
#         plt.title(f"Image {i}")
#         plt.axis('off')
#
#         # 热力图
#         plt.subplot(num_show, 2, 2 * i + 2)
#         plt.imshow(heatmaps[i], cmap=cmap_heatmap)
#         plt.title(f"Heatmap {i}")
#         plt.axis('off')
#
#     plt.tight_layout()
#     plt.show()



def show_heatmap(heatmap, title="Heatmap", cmap='hot'):
    """
    显示一张 heatmap 图像

    参数:
    - heatmap: 2D numpy array
    - title: 图标题
    - cmap: 颜色映射方式（默认 'hot'）
    """
    plt.figure(figsize=(6, 6))
    plt.imshow(heatmap, cmap=cmap, interpolation='nearest')
    plt.colorbar(label='Intensity')
    plt.title(title)
    plt.xlabel('X axis (pixels)')
    plt.ylabel('Y axis (pixels)')
    plt.grid(False)
    plt.tight_layout()
    plt.show()



num_clusters_lis1,cluster_coords1, image_lis1=read_event_file('../data/Clusters_2D_1000_20.txt')

heatmaps = generate_heatmaps_from_arrays(cluster_coords1, image_lis1, sigma=1.5)
# show_images_with_heatmaps(image_lis1, heatmaps, num_show=5)
show_heatmap(heatmaps[1], title="Heatmap for Image 0")

