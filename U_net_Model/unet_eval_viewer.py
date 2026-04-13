import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')

from unet_multi_blob_center import UNet, extract_subpixel_peaks
from runner import read_data_file

# --- Load data ---
eval_file_path = "Clusters_2D_10000_60.txt"
coords_list, image_array = read_data_file(eval_file_path)
X = np.array(image_array, dtype=np.float32)
Y_coords = coords_list

# --- Load model ---
file_name = "high_density_unet_blob_detector_100_epoch.pth"
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = UNet().to(device)
model.load_state_dict(torch.load(file_name, map_location=device))
model.eval()

# --- Visualize first 10 predictions ---
num_images_to_plot = 10
plt.figure(figsize=(15, 10))
for i in range(num_images_to_plot):
    img = X[i]
    gt_coords = np.array(Y_coords[i])
    input_tensor = torch.tensor(img[None, None, :, :], dtype=torch.float32).to(device)

    with torch.no_grad():
        pred_heatmap = model(input_tensor).cpu().squeeze().numpy()

    pred_coords = extract_subpixel_peaks(pred_heatmap, threshold=0.3)
    pred_coords = np.array(pred_coords)  # Ensure it's a NumPy array

    ax = plt.subplot(2, 5, i + 1)
    ax.imshow(img, cmap='gray')

    if gt_coords.size > 0:
        ax.scatter(gt_coords[:, 0], gt_coords[:, 1], c='red', s=30, label='Actual')  # y,x → x,y

    if pred_coords.size > 0 and pred_coords.ndim == 2:
        ax.scatter(pred_coords[:, 0], pred_coords[:, 1], c='lime', marker='x', s=30, label='Predicted')

    ax.set_title(f"Image {i}")
    ax.axis('off')
    ax.legend(fontsize='small', loc='lower right')

plt.tight_layout()
plt.suptitle(f"Model Predictions vs Actual Center (First {str(num_images_to_plot)} Images)\nUsing Model {file_name} and file {eval_file_path}.", fontsize=16)
plt.subplots_adjust(top=0.9)
plt.show()