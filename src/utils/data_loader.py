import numpy as np


def read_data_file(filepath):
    """
    Parse the main cluster data format used by the U-Net training pipeline.

    Each event in the file:
      <N>                     — integer: number of cluster centers
      <y1> <x1>               — N lines of float coords (Y then X order)
      ...
      <64 rows of pixel data> — integers, 64 values per row

    Returns
    -------
    true_clusters_coords : list of np.ndarray, shape (N_i, 2), columns = (X, Y)
    images               : list of np.ndarray, shape (64, 64)
    """
    true_clusters_coords = []
    images = []

    with open(filepath, "r") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        num_coords = int(lines[i].strip())
        i += 1

        coords = []
        for _ in range(num_coords):
            y, x = map(float, lines[i].strip().split())
            coords.append([y, x])
            i += 1
        # Flip from (Y, X) storage order to (X, Y) used by the model
        true_clusters_coords.append(np.array(coords)[:, ::-1])

        grid = []
        for _ in range(64):
            row = list(map(int, lines[i].strip().split()))
            grid.append(row)
            i += 1
        images.append(np.array(grid))

    return true_clusters_coords, images


def read_event_file(filepath, max_events=None):
    """
    Alternative parser where pixel rows may span multiple lines.

    Returns
    -------
    num_clusters_list : list of int
    cluster_coords    : np.ndarray of object dtype, shape (n_events,)
    image_array       : np.ndarray, shape (n_events, 64, 64)
    """
    with open(filepath, "r") as f:
        lines = f.readlines()

    num_clusters_list, cluster_coords, image_list = [], [], []
    pos = 0
    event_count = 0

    while pos < len(lines) and (max_events is None or event_count < max_events):
        n = int(lines[pos].strip())
        num_clusters_list.append(n)
        pos += 1

        coords = []
        for k in range(pos, pos + n):
            cx, cy = map(float, lines[k].strip().split())
            coords.append((cx, cy))
        cluster_coords.append(coords)
        pos += n

        pixels = []
        while len(pixels) < 64 * 64:
            pixels.extend(float(v) for v in lines[pos].strip().split())
            pos += 1
        image_list.append(np.array(pixels).reshape((64, 64)))
        event_count += 1

    return num_clusters_list, np.array(cluster_coords, dtype=object), np.array(image_list)
