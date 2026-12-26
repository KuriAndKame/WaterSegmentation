
from pathlib import Path
from contextlib import ExitStack

import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt

from rasterio.warp import reproject, Resampling

from core.data_loader import load_bands
from core.indices import calculate_all_indices
from core.thresholds import calculate_otsu_threshold


# --------------------------------------------------
# 1. Пути проекта
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

REFERENCE_PATH = DATA_DIR / "reference" / "w6.tif"

RESULTS_DIR = PROJECT_DIR / "results" / "threshold_optimization"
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

# Количество процентильных кандидатов
PERCENTILE_COUNT = 51


# --------------------------------------------------
# 3. Вспомогательные функции
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):
    """Расчёт метрик бинарной классификации."""

    tp = np.count_nonzero(y_true & y_pred)
    fp = np.count_nonzero(~y_true & y_pred)
    fn = np.count_nonzero(y_true & ~y_pred)
    tn = np.count_nonzero(~y_true & ~y_pred)

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0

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

    return {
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


def apply_threshold(index_image, threshold, direction):
    """Бинарная классификация по заданному порогу."""

    if direction == "greater":
        return index_image > threshold

    if direction == "less":
        return index_image < threshold

    raise ValueError(f"Неизвестное направление: {direction}")


# --------------------------------------------------
# 4. Загрузка исходных каналов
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
# 5. Загрузка эталонной маски
# --------------------------------------------------

print("\nЗАГРУЗКА ЭТАЛОННОЙ МАСКИ")

with rasterio.open(REFERENCE_PATH) as src:

    reference_mask = src.read(1, masked=False)

    reference_transform = src.transform
    reference_crs = src.crs

    reference_height = src.height
    reference_width = src.width

if not np.all(np.isin(np.unique(reference_mask), [0, 1])):
    raise ValueError("Эталон содержит неожиданные значения.")

reference_mask = reference_mask.astype(np.uint8)

print("Размер эталона:", reference_mask.shape)


# --------------------------------------------------
# 6. Расчёт спектральных индексов
# --------------------------------------------------

print("\nРАСЧЁТ СПЕКТРАЛЬНЫХ ИНДЕКСОВ")

indices = calculate_all_indices(bands)


# --------------------------------------------------
# 7. Подготовка эталонной сетки
# --------------------------------------------------

results = []

reference_valid = None
reference_true = None

print("\nОПТИМИЗАЦИЯ ПОРОГОВ")

for index_name, index_image in indices.items():

    print(f"\nОБРАБОТКА {index_name}")

    direction = DIRECTIONS[index_name]

    source_valid = valid_mask & np.isfinite(index_image)

    # Убираем некорректные значения
    index_for_threshold = np.where(
        source_valid,
        index_image,
        np.nan
    )

    # Порог Отсу на исходной сетке
    otsu_threshold = calculate_otsu_threshold(
        index_for_threshold
    )

    # --------------------------------------------------
    # Перенос непрерывного индекса на сетку эталона
    # --------------------------------------------------

    source_index = index_for_threshold.astype(np.float32)

    target_index = np.full(
        (reference_height, reference_width),
        np.nan,
        dtype=np.float32
    )

    reproject(
        source=source_index,
        destination=target_index,

        src_transform=metadata["transform"],
        src_crs=metadata["crs"],
        src_nodata=np.nan,

        dst_transform=reference_transform,
        dst_crs=reference_crs,
        dst_nodata=np.nan,

        resampling=Resampling.nearest
    )

    # Валидные пиксели для оценки
    evaluation_mask = np.isfinite(target_index)

    y_true = reference_mask[evaluation_mask] == 1

    # Эталон одинаков для всех порогов данного индекса
    if reference_valid is None:
        reference_valid = evaluation_mask.copy()
        reference_true = y_true.copy()

    # --------------------------------------------------
    # Формирование списка порогов
    # --------------------------------------------------

    valid_values = index_image[source_valid]

    percentiles = np.linspace(
        1,
        99,
        PERCENTILE_COUNT
    )

    percentile_thresholds = np.percentile(
        valid_values,
        percentiles
    )

    # Добавляем порог Отсу
    thresholds = np.unique(
        np.append(percentile_thresholds, otsu_threshold)
    )

    print("Количество проверяемых порогов:", len(thresholds))
    print(f"Порог Отсу: {otsu_threshold:.6f}")

    # --------------------------------------------------
    # Перебор порогов
    # --------------------------------------------------

    for threshold in thresholds:

        # Классификация на сетке эталона
        y_pred = apply_threshold(
            target_index[evaluation_mask],
            threshold,
            direction
        )

        metrics = calculate_metrics(y_true, y_pred)

        is_otsu = np.isclose(
            threshold,
            otsu_threshold,
            rtol=0,
            atol=1e-10
        )

        results.append({
            "index_name": index_name,
            "direction": direction,
            "threshold": float(threshold),
            "method": "Otsu" if is_otsu else "Percentile",
            "is_otsu": is_otsu,
            **metrics
        })

    print("Перебор завершён.")


# --------------------------------------------------
# 8. Сохранение всех результатов
# --------------------------------------------------

results_df = pd.DataFrame(results)

all_results_path = (
    RESULTS_DIR / "threshold_optimization.csv"
)

results_df.to_csv(
    all_results_path,
    index=False,
    encoding="utf-8-sig"
)


# --------------------------------------------------
# 9. Поиск оптимальных порогов
# --------------------------------------------------

best_results = []

for index_name in indices:

    index_results = results_df[
        results_df["index_name"] == index_name
    ]

    otsu_result = index_results[
        index_results["is_otsu"]
    ].iloc[0]

    best_result = index_results.loc[
        index_results["f1_score"].idxmax()
    ]

    best_results.append({
        "index_name": index_name,
        "direction": DIRECTIONS[index_name],

        "otsu_threshold": otsu_result["threshold"],
        "otsu_f1": otsu_result["f1_score"],

        "best_threshold": best_result["threshold"],
        "best_f1": best_result["f1_score"],

        "best_precision": best_result["precision"],
        "best_recall": best_result["recall"],
        "best_IoU": best_result["IoU"],

        "f1_improvement": (
            best_result["f1_score"] - otsu_result["f1_score"]
        ),

        "threshold_improvement": (
            best_result["threshold"] - otsu_result["threshold"]
        )
    })

best_df = pd.DataFrame(best_results)

best_path = RESULTS_DIR / "best_thresholds.csv"

best_df.to_csv(
    best_path,
    index=False,
    encoding="utf-8-sig"
)


# --------------------------------------------------
# 10. Построение графиков F1
# --------------------------------------------------

fig, axes = plt.subplots(
    2,
    3,
    figsize=(18, 10)
)

axes = axes.flatten()

for ax, index_name in zip(axes, indices):

    index_results = results_df[
        results_df["index_name"] == index_name
    ].sort_values("threshold")

    best_result = best_df[
        best_df["index_name"] == index_name
    ].iloc[0]

    ax.plot(
        index_results["threshold"],
        index_results["f1_score"],
        marker="o",
        markersize=3,
        label="F1-score"
    )

    ax.axvline(
        best_result["otsu_threshold"],
        linestyle="--",
        label="Otsu"
    )

    ax.axvline(
        best_result["best_threshold"],
        linestyle=":",
        label="Best threshold"
    )

    ax.set_title(index_name)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("F1-score")

    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle(
    "Зависимость F1-score от порогового значения",
    fontsize=15
)

fig.tight_layout()

plot_path = RESULTS_DIR / "f1_threshold_comparison.png"

fig.savefig(
    plot_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# 11. Итоговое сравнение
# --------------------------------------------------

print("\nИТОГОВОЕ СРАВНЕНИЕ ПОРОГОВ")

print(
    best_df[
        [
            "index_name",
            "otsu_threshold",
            "otsu_f1",
            "best_threshold",
            "best_f1",
            "f1_improvement"
        ]
    ].to_string(index=False)
)

print("\nФАЙЛЫ СОХРАНЕНЫ:")
print("Все результаты:", all_results_path)
print("Лучшие пороги:", best_path)
print("Графики:", plot_path)

print("\nЭКСПЕРИМЕНТ ЗАВЕРШЁН")
