import os
import numpy as np
import nibabel as nib

# 设置路径
base_dir = "./nnUNet_raw/Dataset999_Clusters"
imagesTr_dir = os.path.join(base_dir, "imagesTr")
labelsTr_dir = os.path.join(base_dir, "labelsTr")
os.makedirs(imagesTr_dir, exist_ok=True)
os.makedirs(labelsTr_dir, exist_ok=True)

# 输入文件路径
txt_path = "../data/shuffled_massive_data_file.txt"

# 读取文件
with open(txt_path, "r") as f:
    lines = f.readlines()

idx = 0
image_id = 0

while idx < len(lines):
    num_clusters = int(lines[idx].strip())

    # 读取聚类坐标
    coords = []
    for i in range(idx + 1, idx + 1 + num_clusters):
        x, y = map(float, lines[i].strip().split())
        coords.append((x, y))
    coords = np.array(coords)

    # 读取图像像素值
    image_data = []
    for i in range(idx + 1 + num_clusters, idx + 1 + num_clusters + 64):
        row = list(map(float, lines[i].strip().split()))
        image_data.append(row)
    image = np.array(image_data, dtype=np.float32)

    # 构建热力图（heatmap）
    heatmap = np.zeros_like(image)
    H, W = image.shape
    xv, yv = np.meshgrid(np.arange(W), np.arange(H))
    sigma = 1.5
    for (x, y) in coords:
        # +0.5 是为了对齐 pixel center
        gaussian = np.exp(-((xv - (x + 0.5))**2 + (yv - (y + 0.5))**2) / (2 * sigma**2))
        heatmap += gaussian
    heatmap = np.clip(heatmap, 0, 1)

    # 保存为 .nii.gz（添加 [1, 64, 64] 维度）
    image_nii = nib.Nifti1Image(image[np.newaxis, ...], affine=np.eye(4))
    heatmap_nii = nib.Nifti1Image(heatmap[np.newaxis, ...], affine=np.eye(4))

    # 命名保存
    image_path = os.path.join(imagesTr_dir, f"case_{image_id:04d}_0000.nii.gz")
    label_path = os.path.join(labelsTr_dir, f"case_{image_id:04d}.nii.gz")
    nib.save(image_nii, image_path)
    nib.save(heatmap_nii, label_path)

    # 更新指针
    idx = idx + 1 + num_clusters + 64
    image_id += 1

print(f"共处理图像: {image_id} 张")