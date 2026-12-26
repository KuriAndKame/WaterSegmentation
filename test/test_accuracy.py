
from pathlib import Path
from contextlib import ExitStack

import numpy as np
import pandas as pd
import rasterio

from core.data_loader import load_bands
from core.indices import calculate_all_indices
from core.thresholds import apply_otsu_threshold


# --------------------------------------------------
# 1. Пути проекта
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

REFERENCE_PATH = (
    DATA_DIR / "reference" / "reference_mask_aligned.tif"
)

RESULTS_DIR = PROJECT_DIR / "results" / "accuracy"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Настройки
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


# --------------------------------------------------
# 4. Загрузка эталонной маски
# --------------------------------------------------

print("\nЗАГРУЗКА ЭТАЛОННОЙ МАСКИ")

with rasterio.open(REFERENCE_PATH) as src:
    reference_mask = src.read(1)

if reference_mask.shape != valid_mask.shape:
    raise ValueError(
        "Размер эталонной маски не совпадает "
        "с размером исходных каналов."
    )

if not np.all(np.isin(np.unique(reference_mask), [0, 1, 255])):
    raise ValueError("Обнаружены неожиданные значения маски.")

print("Эталонная маска загружена.")


# --------------------------------------------------
# 5. Расчёт спектральных индексов
# --------------------------------------------------

print("\nРАСЧЁТ СПЕКТРАЛЬНЫХ ИНДЕКСОВ")

indices = calculate_all_indices(bands)


# --------------------------------------------------
# 6. Расчёт метрик качества
# --------------------------------------------------

print("\nОЦЕНКА КАЧЕСТВА КЛАССИФИКАЦИИ")

results = []

for index_name, index_image in indices.items():

    print(f"\nОбработка {index_name}")

    # Учитываем только пиксели,
    # для которых доступны все необходимые данные
    evaluation_mask = (
        valid_mask
        & (reference_mask != 255)
        & np.isfinite(index_image)
    )

    # Получаем бинарную маску методом Otsu
    index_for_threshold = np.where(
        evaluation_mask,
        index_image,
        np.nan
    )

    predicted_mask, threshold = apply_otsu_threshold(
        index_for_threshold,
        direction=DIRECTIONS[index_name]
    )

    # Ограничиваем оценку общей валидной территорией
    y_true = reference_mask[evaluation_mask] == 1
    y_pred = predicted_mask[evaluation_mask] == 1

    # Матрица ошибок
    tp = np.count_nonzero(y_true & y_pred)
    fp = np.count_nonzero(~y_true & y_pred)
    fn = np.count_nonzero(y_true & ~y_pred)
    tn = np.count_nonzero(~y_true & ~y_pred)

    # Precision
    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0
    )

    # Recall
    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0
    )

    # F1-score
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    # IoU
    iou = (
        tp / (tp + fp + fn)
        if tp + fp + fn > 0 else 0
    )

    # Accuracy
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

    print(f"Порог: {threshold:.6f}")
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

csv_path = RESULTS_DIR / "accuracy_comparison.csv"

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
            "accuracy"
        ]
    ].to_string(index=False)
)

print(f"\nРезультаты сохранены: {csv_path}")
print("\nЭКСПЕРИМЕНТ ЗАВЕРШЁН")
