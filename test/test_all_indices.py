
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
from contextlib import ExitStack

from core.data_loader import load_bands
from core.indices import calculate_all_indices
from core.thresholds import apply_otsu_threshold
from core.visualization import create_rgb_image
from core.metrics import calculate_mask_metrics


# --------------------------------------------------
# 1. Пути проекта
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

RESULTS_DIR = PROJECT_DIR / "results" / "all_indices"
MASKS_DIR = RESULTS_DIR / "masks"

MASKS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Настройки эксперимента
# --------------------------------------------------

BAND_FILES = {
    band: DATA_DIR / f"{band}.tiff"
    for band in ("B2", "B3", "B4", "B8", "B11", "B12")
}

# Предполагаемое направление выделения воды.
# Эти направления необходимо проверять визуально.
DIRECTIONS = {
    "NDWI": "greater",
    "MNDWI": "greater",
    "NDVI": "less",
    "NDMI": "greater",
    "WRI": "greater",
    "AWEI": "greater",
}


# --------------------------------------------------
# 3. Загрузка каналов
# --------------------------------------------------

print("\nЗАГРУЗКА СПУТНИКОВЫХ КАНАЛОВ")

for band, path in BAND_FILES.items():
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден файл канала {band}: {path}"
        )

with ExitStack() as stack:
    files = {
        band: stack.enter_context(open(path, "rb"))
        for band, path in BAND_FILES.items()
    }

    bands, metadata = load_bands(files)

    
valid_mask = metadata["valid_mask"]

print("Каналы успешно загружены.")
print(f"Размер изображения: {valid_mask.shape}")
print(f"Корректных пикселей: {np.count_nonzero(valid_mask)}")


# --------------------------------------------------
# 4. Создание RGB-изображения
# --------------------------------------------------

rgb_image = create_rgb_image(
    bands,
    valid_mask=valid_mask
)


# --------------------------------------------------
# 5. Расчёт спектральных индексов
# --------------------------------------------------

print("\nРАСЧЁТ СПЕКТРАЛЬНЫХ ИНДЕКСОВ")

indices = calculate_all_indices(bands)

print(f"Рассчитано индексов: {len(indices)}")


# --------------------------------------------------
# 6. Применение Otsu и сохранение масок
# --------------------------------------------------

print("\nПОСТРОЕНИЕ БИНАРНЫХ МАСОК")

results = []
masks = {}

height, width = valid_mask.shape

for index_name, index_image in indices.items():

    print(f"\nОбработка {index_name}")

    # Учитываем только корректные пиксели
    index_valid_mask = (
        valid_mask & np.isfinite(index_image)
    )

    # Исключаем некорректные пиксели из расчёта порога
    index_for_threshold = np.where(
        index_valid_mask,
        index_image,
        np.nan
    )

    # Автоматический порог и бинарная маска
    binary_mask, threshold = apply_otsu_threshold(
        index_for_threshold,
        direction=DIRECTIONS[index_name]
    )

    masks[index_name] = (
        binary_mask,
        index_valid_mask
    )

    # Рассчитываем статистические показатели
    metrics = calculate_mask_metrics(
        binary_mask=binary_mask,
        valid_mask=index_valid_mask,
        metadata=metadata,
        index_name=index_name,
        threshold=threshold,
        method="Otsu"
    )

    results.append(metrics)

    # Подготовка маски для GeoTIFF:
    # 0 — не вода, 1 — вода, 255 — NoData
    output_mask = np.full(
        (height, width),
        255,
        dtype=np.uint8
    )

    output_mask[index_valid_mask] = binary_mask[
        index_valid_mask
    ]

    # Профиль выходного GeoTIFF
    output_profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "uint8",
        "crs": metadata["crs"],
        "transform": metadata["transform"],
        "nodata": 255,
        "compress": "lzw"
    }

    output_path = MASKS_DIR / f"{index_name}_otsu.tiff"

    with rasterio.open(
        output_path,
        "w",
        **output_profile
    ) as dst:
        dst.write(output_mask, 1)

    print(f"Порог Otsu: {threshold:.6f}")
    print(f"Выделено пикселей: {metrics['water_pixels']}")
    print(f"Площадь: {metrics['water_area_km2']:.3f} км²")
    print(f"Маска сохранена: {output_path}")


# --------------------------------------------------
# 7. Сохранение таблицы результатов
# --------------------------------------------------

print("\nСОХРАНЕНИЕ СТАТИСТИКИ")

results_df = pd.DataFrame(results)

csv_path = RESULTS_DIR / "index_comparison.csv"

results_df.to_csv(
    csv_path,
    index=False,
    encoding="utf-8-sig"
)

print(results_df.to_string(index=False))
print(f"\nТаблица сохранена: {csv_path}")


# --------------------------------------------------
# 8. Сравнительная визуализация
# --------------------------------------------------

print("\nСОЗДАНИЕ СРАВНИТЕЛЬНОЙ ВИЗУАЛИЗАЦИИ")

fig, axes = plt.subplots(
    nrows=2,
    ncols=4,
    figsize=(20, 10)
)

axes = axes.flatten()

# Первое изображение — исходный RGB
axes[0].imshow(rgb_image)
axes[0].set_title("Исходное RGB-изображение")

# Остальные изображения — бинарные маски
for i, (index_name, (binary_mask, index_valid_mask)) in enumerate(
    masks.items(),
    start=1
):

    display_mask = np.ma.masked_where(
        ~index_valid_mask,
        binary_mask
    )

    axes[i].set_facecolor("lightgray")

    axes[i].imshow(
        display_mask,
        cmap="Blues",
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    row = results_df[
        results_df["index_name"] == index_name
    ].iloc[0]

    axes[i].set_title(
        f"{index_name}\n"
        f"Порог: {row['threshold']:.4f}\n"
        f"Площадь: {row['water_area_km2']:.2f} км²"
    )

# Убираем координатные оси
for ax in axes:
    ax.axis("off")

# Последняя ячейка остаётся пустой
axes[-1].axis("off")

fig.suptitle(
    "Сравнение методов выделения водных объектов (Otsu)",
    fontsize=16
)

fig.tight_layout()

comparison_path = RESULTS_DIR / "all_masks_comparison.png"

fig.savefig(
    comparison_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Сравнение сохранено: {comparison_path}")

print("\nЭКСПЕРИМЕНТ ЗАВЕРШЁН УСПЕШНО")
