# Data

The data files are **not committed** to this repository (too large). Use the format below to regenerate or obtain them.

## File Format

Each `.txt` file encodes a sequence of simulated detector events back-to-back.

**Per-event layout:**
```
<N>               ← integer: number of cluster centers
<y_1> <x_1>      ← float: ground-truth center (Y then X), one per line
...
<y_N> <x_N>
<row_0>           ← 64 integers: pixel values of row 0 (space-separated)
...
<row_63>          ← pixel values of row 63
```

Coordinates are in pixel units within the 64×64 detector frame.

## Naming Convention

Files follow the pattern `Clusters_2D_<events>_<max_clusters>.txt`:

| File | Events | Max clusters/event | Split |
|------|--------|-------------------|-------|
| `Clusters_2D_1000_20.txt` | 1 000 | 20 | dev |
| `Clusters_2D_10000_60.txt` | 10 000 | 60 | eval |
| `Clusters_2D_25000_80.txt` | 25 000 | 80 | train |
| `testing_data_10000_30.txt` | 10 000 | 30 | test |

## Loading Data

```python
from src.utils.data_loader import read_data_file

coords, images = read_data_file("data/Clusters_2D_25000_80.txt")
# coords : list of np.ndarray shape (N_i, 2), columns = (X, Y)
# images : list of np.ndarray shape (64, 64)
```
