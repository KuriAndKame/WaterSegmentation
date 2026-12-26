
from pathlib import Path
from contextlib import ExitStack

import numpy as np
import pandas as pd
import rasterio

from rasterio.warp import reproject, Resampling

from core.data_loader import load_bands
from core.indices import calculate_all_indices
from core.thresholds import apply_otsu_threshold


# --------------------------------------------------
# 1. Пути проекта
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

REFERENCE_PATH = DATA_DIR / "reference" / "w6.tif"

RESULTS_DIR = PROJECT_DIR / "results" / "accuracy"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Настройки эксперимента
# --------------------------------------------------

BAND_FILES = {
    band: DATA_DIR / f"{band}.tiff"
    for band in ("B2", "B3", "B4", "B8", "B11", "B12")
}

DIRECTIONS = {
    "NDWI": "greater",
    "MNDWI": "greater",
    "NDVI": "less",
    "NDMI": "greater",
    "WRI": "greater",
    "AWEI": "greater",
}


# --------------------------------------------------
# 3. Загрузка исходных каналов
# --------------------------------------------------

print("\nЗАГРУЗКА СПУТНИКОВЫХ КАНАЛОВ")

with ExitStack() as stack:
    files = {
        band: stack.enter_context(open(path, "rb"))
        for band, path in BAND_FILES.items()
    }

    bands, metadata = load_bands(files)

valid_mask = metadata["valid_mask"]

print("Каналы загружены.")
print("Размер исходных данных:", valid_mask.shape)


# --------------------------------------------------
# 4. Загрузка исходной эталонной маски
# --------------------------------------------------

print("\nЗАГРУЗКА ЭТАЛОННОЙ МАСКИ")

with rasterio.open(REFERENCE_PATH) as src:

    # Важно: masked=False, поскольку 0 — это суша,
    # несмотря на исходный NoData=0 в метаданных.
    reference_mask = src.read(1, masked=False)

    reference_transform = src.transform
    reference_crs = src.crs

    reference_height = src.height
    reference_width = src.width

    print("Размер эталона:", reference_mask.shape)
    print("CRS:", reference_crs)
    print("Разрешение:", src.res)

# Проверяем классы эталона
if not np.all(np.isin(np.unique(reference_mask), [0, 1])):
    raise ValueError("Эталон содержит неожиданные значения.")

reference_mask = reference_mask.astype(np.uint8)


# --------------------------------------------------
# 5. Расчёт спектральных индексов
# --------------------------------------------------

print("\nРАСЧЁТ СПЕКТРАЛЬНЫХ ИНДЕКСОВ")

indices = calculate_all_indices(bands)


# --------------------------------------------------
# 6. Оценка качества на сетке эталона
# --------------------------------------------------

print("\nОЦЕНКА КАЧЕСТВА НА СЕТКЕ 10 М")

results = []

for index_name, index_image in indices.items():

    print(f"\nОбработка {index_name}")

    # Учитываем только корректные исходные пиксели
    source_valid = (
        valid_mask & np.isfinite(index_image)
    )

    # Получаем порог Otsu на исходной сетке
    index_for_threshold = np.where(
        source_valid,
        index_image,
        np.nan
    )

    predicted_mask, threshold = apply_otsu_threshold(
        index_for_threshold,
        direction=DIRECTIONS[index_name]
    )

    # Создаём массив прогноза:
    # 0 — суша, 1 — вода, 255 — некорректный пиксель
    source_prediction = np.full(
        index_image.shape,
        255,
        dtype=np.uint8
    )

    source_prediction[source_valid] = (
        predicted_mask[source_valid]
    )

    # Создаём целевой массив на сетке эталона
    target_prediction = np.full(
        (reference_height, reference_width),
        255,
        dtype=np.uint8
    )

    # Переносим бинарную маску на сетку эталона
    reproject(
        source=source_prediction,
        destination=target_prediction,

        src_transform=metadata["transform"],
        src_crs=metadata["crs"],
        src_nodata=255,

        dst_transform=reference_transform,
        dst_crs=reference_crs,
        dst_nodata=255,

        resampling=Resampling.nearest
    )

    # Сравниваем только пиксели,
    # где есть и эталон, и прогноз
    evaluation_mask = target_prediction != 255

    y_true = (
        reference_mask[evaluation_mask] == 1
    )

    y_pred = (
        target_prediction[evaluation_mask] == 1
    )

    # Матрица ошибок
    tp = np.count_nonzero(y_true & y_pred)
    fp = np.count_nonzero(~y_true & y_pred)
    fn = np.count_nonzero(y_true & ~y_pred)
    tn = np.count_nonzero(~y_true & ~y_pred)

    # Метрики качества
    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    iou = (
        tp / (tp + fp + fn)
        if tp + fp + fn > 0 else 0
    )

    accuracy = (
        (tp + tn) / len(y_true)
        if len(y_true) > 0 else 0
    )

    metrics = {
        "index_name": index_name,
        "method": "Otsu",
        "threshold": threshold,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "IoU": iou,
        "accuracy": accuracy,
        "total_pixels": len(y_true)
    }

    results.append(metrics)

    print(f"Порог Otsu: {threshold:.6f}")
    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TN: {tn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1_score:.4f}")
    print(f"IoU: {iou:.4f}")
    print(f"Accuracy: {accuracy:.4f}")


# --------------------------------------------------
# 7. Сохранение результатов
# --------------------------------------------------

results_df = pd.DataFrame(results)

csv_path = (
    RESULTS_DIR / "accuracy_reference_grid.csv"
)

results_df.to_csv(
    csv_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nИТОГОВОЕ СРАВНЕНИЕ")

print(
    results_df[
        [
            "index_name",
            "threshold",
            "precision",
            "recall",
            "f1_score",
            "IoU",
            "accuracy",
            "total_pixels"
        ]
    ].to_string(index=False)
)

print("\nРезультаты сохранены:", csv_path)
print("\nЭКСПЕРИМЕНТ ЗАВЕРШЁН")
