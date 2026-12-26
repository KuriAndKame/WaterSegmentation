
import numpy as np
import pandas as pd

from rasterio.warp import reproject, Resampling

from core.thresholds import calculate_otsu_threshold


def calculate_metrics(y_true, y_pred):
    """Рассчитывает метрики бинарной классификации."""

    tp = np.count_nonzero(y_true & y_pred)
    fp = np.count_nonzero(~y_true & y_pred)
    fn = np.count_nonzero(y_true & ~y_pred)
    tn = np.count_nonzero(~y_true & ~y_pred)

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0

    f1 = (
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
        "f1_score": f1,
        "IoU": iou,
        "accuracy": accuracy,
        "total_pixels": len(y_true)
    }


def apply_threshold(index_image, threshold, direction):
    """Создаёт бинарную маску по заданному порогу."""

    if direction == "greater":
        return index_image > threshold

    if direction == "less":
        return index_image < threshold

    raise ValueError(f"Неизвестное направление: {direction}")


def optimize_threshold(
    index_image,
    reference_mask,
    source_metadata,
    reference_metadata,
    direction="greater",
    percentile_count=51
):
    """
    Подбирает порог спектрального индекса по эталонной маске.

    Индекс переносится на сетку эталона методом ближайшего соседа.
    Порог Отсу вычисляется на исходной сетке.
    Кандидаты для перебора формируются по процентилям.

    Возвращает:
        results_df — результаты проверки всех порогов;
        best_result — лучший результат среди кандидатов;
        otsu_result — результат метода Отсу;
        evaluation_mask — пиксели, участвовавшие в оценке.
    """

    if direction not in ("greater", "less"):
        raise ValueError("direction должен быть greater или less")

    if percentile_count < 2:
        raise ValueError("percentile_count должен быть не меньше 2")

    if not np.all(np.isin(np.unique(reference_mask), [0, 1])):
        raise ValueError("Эталонная маска должна содержать только 0 и 1")

    # 1. Подготовка исходного индекса

    source_valid = (
        source_metadata["valid_mask"]
        & np.isfinite(index_image)
    )

    if not np.any(source_valid):
        raise ValueError("Нет корректных пикселей индекса")

    source_index = np.where(
        source_valid,
        index_image,
        np.nan
    ).astype(np.float32)

    # 2. Расчёт порога Отсу на исходной сетке

    otsu_threshold = calculate_otsu_threshold(source_index)

    # 3. Перенос индекса на сетку эталонной маски

    target_index = np.full(
        reference_mask.shape,
        np.nan,
        dtype=np.float32
    )

    reproject(
        source=source_index,
        destination=target_index,

        src_transform=source_metadata["transform"],
        src_crs=source_metadata["crs"],
        src_nodata=np.nan,

        dst_transform=reference_metadata["transform"],
        dst_crs=reference_metadata["crs"],
        dst_nodata=np.nan,

        resampling=Resampling.nearest
    )

    # 4. Подготовка данных для оценки

    evaluation_mask = np.isfinite(target_index)

    if not np.any(evaluation_mask):
        raise ValueError("Нет общих корректных пикселей с эталоном")

    y_true = reference_mask[evaluation_mask] == 1
    target_values = target_index[evaluation_mask]

    # 5. Формирование кандидатов

    valid_values = index_image[source_valid]

    percentiles = np.linspace(
        1,
        99,
        percentile_count
    )

    percentile_thresholds = np.percentile(
        valid_values,
        percentiles
    )

    thresholds = np.unique(
        np.append(percentile_thresholds, otsu_threshold)
    )

    # 6. Проверка каждого порога

    results = []

    for threshold in thresholds:

        y_pred = apply_threshold(
            target_values,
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
            "threshold": float(threshold),
            "method": "Otsu" if is_otsu else "Percentile",
            "is_otsu": is_otsu,
            **metrics
        })

    results_df = pd.DataFrame(results)

    # 7. Поиск лучшего кандидата

    otsu_result = results_df[
        results_df["is_otsu"]
    ].iloc[0]

    best_result = results_df.loc[
        results_df["f1_score"].idxmax()
    ]

    return (
        results_df,
        best_result,
        otsu_result,
        evaluation_mask
    )
