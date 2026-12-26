
from core.data_loader import load_bands
from core.indices import calculate_all_indices

from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

files = {
    band: open(DATA_DIR / f"{band}.tiff", "rb")
    for band in ("B2", "B3", "B4", "B8", "B11", "B12")
}

try:
    bands, metadata = load_bands(files)
    indices = calculate_all_indices(bands)

    print("\nИндексы успешно рассчитаны!")

    for name, image in indices.items():
        valid = image[metadata["valid_mask"]]

        print(
            f"{name}: "
            f"min={valid.min():.4f}, "
            f"max={valid.max():.4f}, "
            f"mean={valid.mean():.4f}"
        )

finally:
    for file in files.values():
        file.close()
