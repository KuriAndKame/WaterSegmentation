
from pathlib import Path
from contextlib import ExitStack

import numpy as np
import rasterio

from rasterio.warp import reproject, Resampling

from core.data_loader import load_bands


# Пути проекта
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

REFERENCE_PATH = DATA_DIR / "reference" / "w6.tif"
OUTPUT_PATH = DATA_DIR / "reference" / "reference_mask_aligned.tif"


# Загружаем исходные каналы для получения целевой сетки
BAND_FILES = {
    band: DATA_DIR / f"{band}.tiff"
    for band in ("B2", "B3", "B4", "B8", "B11", "B12")
}

with ExitStack() as stack:
    files = {
        band: stack.enter_context(open(path, "rb"))
        for band, path in BAND_FILES.items()
    }

    bands, metadata = load_bands(files)


# Читаем эталонную маску
with rasterio.open(REFERENCE_PATH) as src:

    reference = src.read(1, masked=False)

    print("ИСХОДНАЯ ЭТАЛОННАЯ МАСКА")
    print("Размер:", reference.shape)
    print("CRS:", src.crs)
    print("Resolution:", src.res)
    print("NoData из метаданных:", src.nodata)
    print("Уникальные значения:", np.unique(reference))

    # Проверяем, что разметка действительно бинарная
    unique_values = np.unique(reference)

    if not np.all(np.isin(unique_values, [0, 1])):
        raise ValueError(
            f"Обнаружены неожиданные значения: {unique_values}"
        )

    # Преобразуем значения в uint8
    reference = reference.astype(np.uint8)

    # Создаём целевой массив.
    # 255 обозначает область вне покрытия исходной маски.
    aligned_mask = np.full(
        metadata["valid_mask"].shape,
        255,
        dtype=np.uint8
    )

    # Перепроецируем маску на сетку исходных каналов
    reproject(
        source=reference,
        destination=aligned_mask,

        src_transform=src.transform,
        src_crs=src.crs,

        # 255 отсутствует в исходных данных.
        # Так мы явно сохраняем нули как класс суши.
        src_nodata=255,

        dst_transform=metadata["transform"],
        dst_crs=metadata["crs"],
        dst_nodata=255,

        resampling=Resampling.nearest
    )


# Сохраняем подготовленную маску
output_profile = {
    "driver": "GTiff",
    "height": aligned_mask.shape[0],
    "width": aligned_mask.shape[1],
    "count": 1,
    "dtype": "uint8",
    "crs": metadata["crs"],
    "transform": metadata["transform"],
    "nodata": 255,
    "compress": "lzw"
}

with rasterio.open(
    OUTPUT_PATH,
    "w",
    **output_profile
) as dst:
    dst.write(aligned_mask, 1)


# Проверяем результат
print("\nПОДГОТОВЛЕННАЯ ЭТАЛОННАЯ МАСКА")
print("Размер:", aligned_mask.shape)
print("Уникальные значения:", np.unique(aligned_mask))

print(
    "Пикселей воды:",
    np.count_nonzero(aligned_mask == 1)
)

print(
    "Пикселей суши:",
    np.count_nonzero(aligned_mask == 0)
)

print(
    "Пикселей вне покрытия:",
    np.count_nonzero(aligned_mask == 255)
)

print("\nМаска сохранена:", OUTPUT_PATH)
