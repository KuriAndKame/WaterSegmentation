import numpy as np
import pandas as pd

from core.optimization import optimize_threshold
from rasterio.warp import reproject, Resampling


# Направления выделения воды для каждого индекса
DEFAULT_DIRECTIONS = {
    "NDWI": "greater",
    "MNDWI": "greater",
    "NDVI": "less",
    "NDMI": "greater",
    "WRI": "greater",
    "AWEI": "greater"
}


def run_comparative_experiment(
    indices,
    reference_mask,
    source_metadata,
    reference_metadata,
    directions=None,
    percentile_count=51
):
    """
    Проводит сравнительный эксперимент для всех спектральных индексов.

    Для каждого индекса сравниваются:
        1. Метод Отсу.
        2. Оптимизация порога по F1.

    Возвращает:
        comparison_df — сводная таблица результатов;
        detailed_results — подробные результаты оптимизации
                           для каждого индекса.
    """

    if directions is None:
        directions = DEFAULT_DIRECTIONS

    if not indices:
        raise ValueError("Список спектральных индексов пуст")

    # Проверяем размер эталонной маски
    if reference_mask.ndim != 2:
        raise ValueError("Эталонная маска должна быть двумерной")

    if not np.all(
        np.isin(np.unique(reference_mask), [0, 1])
    ):
        raise ValueError(
            "Эталонная маска должна содержать только 0 и 1"
        )

    # Проверяем наличие всех необходимых параметров
    for key in ("valid_mask", "transform", "crs"):
        if key not in source_metadata:
            raise ValueError(
                f"В метаданных исходного изображения отсутствует {key}"
            )

    # Формируем общую маску валидных пикселей.
    # Это необходимо, чтобы все индексы оценивались
    # на одной и той же исходной области.
    common_valid_mask = source_metadata["valid_mask"].copy()

    for index_name, index_image in indices.items():

        if index_image.shape != common_valid_mask.shape:
            raise ValueError(
                f"Размер индекса {index_name} "
                "не совпадает с размером исходного изображения"
            )

        common_valid_mask &= np.isfinite(index_image)

    if not np.any(common_valid_mask):
        raise ValueError("Нет общих валидных пикселей")

    # Создаём копию метаданных с общей маской
    experiment_metadata = source_metadata.copy()

    experiment_metadata["valid_mask"] = common_valid_mask

    results = []
    detailed_results = {}

    # Перебираем все спектральные индексы
    for index_name, index_image in indices.items():

        direction = directions.get(index_name)

        if direction not in ("greater", "less"):
            raise ValueError(
                f"Неизвестное направление для индекса {index_name}"
            )

        # Подбираем порог и получаем метрики
        (
            results_df,
            best_result,
            otsu_result,
            evaluation_mask
        ) = optimize_threshold(

            index_image=index_image,

            reference_mask=reference_mask,

            source_metadata=experiment_metadata,

            reference_metadata=reference_metadata,

            direction=direction,

            percentile_count=percentile_count
        )

        # Сохраняем подробные результаты
        detailed_results[index_name] = results_df

        # Результат метода Отсу
        otsu_record = otsu_result.to_dict()

        otsu_record["index_name"] = index_name
        otsu_record["classification_method"] = "Отсу"

        results.append(otsu_record)

        # Лучший результат среди всех проверенных порогов
        best_record = best_result.to_dict()

        best_record["index_name"] = index_name
        best_record["classification_method"] = (
            "Оптимизация по F1"
        )

        results.append(best_record)

    # Формируем общую таблицу
    comparison_df = pd.DataFrame(results)

    # Упорядочиваем столбцы
    preferred_columns = [
        "index_name",
        "classification_method",
        "threshold",
        "precision",
        "recall",
        "f1_score",
        "IoU",
        "accuracy",
        "TP",
        "FP",
        "FN",
        "TN",
        "total_pixels"
    ]

    available_columns = [
        column
        for column in preferred_columns
        if column in comparison_df.columns
    ]

    comparison_df = comparison_df[available_columns]

    return comparison_df, detailed_results


def create_comparison_masks(
    indices,
    comparison_df,
    reference_mask,
    source_metadata,
    reference_metadata
):
    """
    Создаёт маски классификации для каждого индекса
    и каждого метода определения порога.
    Все маски приводятся к сетке эталонного изображения.
    """

    common_valid_mask = source_metadata["valid_mask"].copy()

    for index_image in indices.values():
        common_valid_mask &= np.isfinite(index_image)

    masks = {}

    for index_name, index_image in indices.items():

        direction = DEFAULT_DIRECTIONS[index_name]

        source_index = np.where(
            common_valid_mask,
            index_image,
            np.nan
        ).astype(np.float32)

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

        valid_pixels = np.isfinite(target_index)

        for method in ("Отсу", "Оптимизация по F1"):

            result = comparison_df[
                (comparison_df["index_name"] == index_name)
                & (comparison_df["classification_method"] == method)
            ]

            threshold = float(result.iloc[0]["threshold"])

            if direction == "greater":
                predicted_mask = target_index > threshold
            else:
                predicted_mask = target_index < threshold

            masks[(index_name, method)] = (
                predicted_mask,
                valid_pixels
            )

    return masks
