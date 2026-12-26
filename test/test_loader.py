
from pathlib import Path

from core.data_loader import load_bands


files = {
    name: open(f"data/{name}.tiff", "rb")
    for name in ("B2", "B3", "B4", "B8", "B11", "B12")
}

try:
    bands, metadata = load_bands(files)

    print("Каналы успешно загружены!")

    for name, array in bands.items():
        print(
            name,
            "Shape:", array.shape,
            "Min:", array.min(),
            "Max:", array.max()
        )

    print("Размер изображения:", metadata["width"], metadata["height"])
    print("Корректных пикселей:", metadata["valid_pixels"])

finally:
    for file in files.values():
        file.close()
