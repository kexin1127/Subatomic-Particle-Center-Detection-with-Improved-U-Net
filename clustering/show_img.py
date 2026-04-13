import numpy as np
import matplotlib.pyplot as plt

# 设置字体大小
plt.rcParams.update({'font.size': 16})  # 设置全局字体大小

# 读取文件
with open('data/Clusters_2D_100_10.txt') as f:
    lines = [line.strip() for line in f]

events = []
idx = 0
while idx < len(lines):
    n_clusters = int(lines[idx])
    idx += 1
    clusters_raw = [list(map(float, lines[idx+i].split()))
                for i in range(n_clusters)]
    idx += n_clusters
    image = np.array([list(map(float, lines[idx+i].split())) for i in range(64)])
    idx += 64
    events.append((np.array(clusters_raw), image))

# 可视化所有10张图
n_events = min(10, len(events))  # 最多画 10 张
fig, axes = plt.subplots(2, 5, figsize=(20, 10))  # 2行5列

for i, (clusters, img) in enumerate(events[:n_events]):
    ax = axes[i//5, i%5]
    ax.imshow(img, cmap='viridis', origin='lower')
    ax.scatter(clusters[:, 1], clusters[:, 0],  # 注意这里的顺序是先 y 后 x
               color='red', marker='x', s=100, lw=2, label='True Cluster Centers (y,x)')
    ax.set_title(f'Event {i+1}')
    ax.set_xticks(np.arange(0, 64, 10))
    ax.set_yticks(np.arange(0, 64, 10))
    ax.set_xlabel('x')
    ax.set_ylabel('y')

# 添加图例
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=5, fontsize=16)  # 增大图例字体大小

plt.subplots_adjust(wspace=0.4, hspace=0.4)  # 调整子图间距
plt.suptitle('Events 1–10: Images + True Cluster Centers', fontsize=20)  # 增大总标题字体大小
plt.show()