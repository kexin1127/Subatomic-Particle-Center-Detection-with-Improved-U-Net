import numpy as np  
from unet_multi_blob_center import train_model
import torch

def read_data_file(filepath):
    true_clusters_coords = []  # list of 2D arrays for coordinates
    images = []  # list of 2D arrays for 64x64 data

    with open(filepath, 'r') as file:
        lines = file.readlines()

    i = 0
    while i < len(lines):
        # Read number of coordinates
        num_coords = int(lines[i].strip())
        i += 1

        # Read the coordinate lines
        coords = []
        for _ in range(num_coords):
            y, x = map(float, lines[i].strip().split())
            coords.append([y, x])
            i += 1
        true_clusters_coords.append(np.array(coords)[:, ::-1]) ## Flips it from Y, X to X, Y

        # Read the 64x64 grid
        grid = []
        for _ in range(64):
            row = list(map(int, lines[i].strip().split()))
            grid.append(row)
            i += 1
        images.append(np.array(grid))

    return true_clusters_coords, images

if __name__ == "__main__" :
    cluster_coords, image_array = read_data_file("training_data/Clusters_2D_25000_80.txt")

    X = np.array(image_array, dtype=np.float32)  # shape [N, 64, 64]
    Y_coords = cluster_coords  # already in the correct format: list of [ [x1, y1], [x2, y2], ... ]

    epochs = 100
    model = train_model(X, Y_coords, epochs)

    torch.save(model.state_dict(), f"higher_density_unet_blob_detector_{str(epochs)}_epoch.pth")