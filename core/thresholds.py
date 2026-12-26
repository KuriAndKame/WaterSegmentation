
import numpy as np
from skimage.filters import threshold_otsu


def apply_manual_threshold(
    index: np.ndarray,
    threshold: float,
    direction: str = "greater"
) -> np.ndarray:
    """
    Создаёт бинарную маску на основе заданного пользователем порога.

    direction:
        greater — пиксели со значением выше порога;
        less — пиксели со значением ниже порога.
    """

    if direction not in ("greater", "less"):
        raise ValueError(
            "Направление должно быть 'greater' или 'less'"
        )

    valid_mask = np.isfinite(index)

    if direction == "greater":
        mask = index > threshold
    else:
        mask = index < threshold

    return (mask & valid_mask).astype(np.uint8)


def calculate_otsu_threshold(index: np.ndarray) -> float:
    """
    Автоматически определяет порог методом Отсу.
    Пиксели NaN и inf исключаются из расчёта.
    """

    valid_values = index[np.isfinite(index)]

    if valid_values.size == 0:
        raise ValueError(
            "Невозможно определить порог: нет корректных значений"
        )

    if np.all(valid_values == valid_values[0]):
        raise ValueError(
            "Невозможно определить порог: все значения одинаковые"
        )

    return float(threshold_otsu(valid_values))


def apply_otsu_threshold(
    index: np.ndarray,
    direction: str = "greater"
) -> tuple[np.ndarray, float]:
    """
    Определяет порог методом Отсу и создаёт бинарную маску.

    Возвращает:
        mask — бинарная маска;
        threshold — найденное пороговое значение.
    """

    threshold = calculate_otsu_threshold(index)

    mask = apply_manual_threshold(
        index=index,
        threshold=threshold,
        direction=direction
    )

    return mask, threshold
