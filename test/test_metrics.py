from pathlib import Path
import numpy as np
import pandas as pd

from core.data_loader import load_bands
from core.indices import calculate_all_indices
from core.thresholds import apply_otsu_threshold
from core.metrics import (
    calculate_mask_metrics,
    calculate_pixel_area_km2
)


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results" / "metrics"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BANDS = ("B2", "B3", "B4", "B8", "B11", "B12")

files = {
    band: open(DATA_DIR / f"{band}.tiff", "rb")
    for band in BANDS
}

# Направления пока используем как экспериментальные гипотезы.
# Их необходимо проверить визуально для каждого индекса.
DIRECTIONS = {
    "NDWI": "greater",
    "MNDWI": "greater",
    "NDVI": "less",
    "NDMI": "greater",
    "WRI": "greater",
    "AWEI": "greater",
}

try:
    # 1. Загружаем каналы
    bands, metadata = load_bands(files)
    valid_mask = metadata["valid_mask"]

    print("\nПРОВЕРКА ГЕОПРИВЯЗКИ")

    print("CRS:", metadata["crs"])
    print("Transform:", metadata["transform"])
    print("Resolution:", metadata["resolution"])

    print(
        "Площадь пикселя, км²:",
        calculate_pixel_area_km2(metadata)
    )

    # 2. Рассчитываем индексы
    indices = calculate_all_indices(bands)

    # 3. Рассчитываем статистику для каждого индекса
    results = []


    for index_name, index_image in indices.items():

        # Определяем корректные пиксели конкретного индекса
        index_valid_mask = (
            valid_mask & np.isfinite(index_image)
        )

        # Определяем порог и формируем бинарную маску
        binary_mask, threshold = apply_otsu_threshold(
            index_image,
            direction=DIRECTIONS[index_name]
        )

        # Рассчитываем статистику
        metrics = calculate_mask_metrics(
            binary_mask=binary_mask,
            valid_mask=index_valid_mask,
            metadata=metadata,
            index_name=index_name,
            threshold=threshold,
            method="Otsu"
        )

        results.append(metrics)

    # 4. Формируем сравнительную таблицу
    dataframe = pd.DataFrame(results)

    columns = [
        "index_name",
        "method",
        "threshold",
        "water_pixels",
        "total_pixels",
        "water_percentage",
        "pixel_area_km2",
        "water_area_km2"
    ]

    dataframe = dataframe[columns]

    # 5. Выводим результаты
    print("\nСРАВНЕНИЕ СПЕКТРАЛЬНЫХ ИНДЕКСОВ\n")
    print(dataframe.to_string(index=False))

    # 6. Сохраняем таблицу
    output_path = RESULTS_DIR / "index_comparison.csv"

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nРезультаты сохранены: {output_path}")

finally:
    for file in files.values():
        file.close()
