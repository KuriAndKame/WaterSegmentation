import numpy as np
from pyproj import CRS

def calculate_pixel_area_km2(metadata: dict) -> float:
    """
    Вычисляет площадь одного пикселя в км²
    на основании affine transform и CRS GeoTIFF.
    """

    transform = metadata.get("transform")
    crs_value = metadata.get("crs")

    if transform is None or crs_value is None:
        raise ValueError(
            "Для расчёта площади необходимы transform и CRS"
        )

    crs = CRS.from_user_input(crs_value)

    if not crs.is_projected:
        raise ValueError(
            "Для расчёта площади требуется проецированная система координат"
        )

    # Площадь пикселя с учётом возможного поворота растра.
    pixel_area = abs(
        transform.a * transform.e - transform.b * transform.d
    )

    if pixel_area == 0:
        raise ValueError("Площадь пикселя равна нулю")

    # Коэффициенты перевода единиц координат в метры.
    axes = crs.axis_info

    if len(axes) < 2:
        raise ValueError("Не удалось определить единицы координат CRS")

    x_to_meters = axes[0].unit_conversion_factor
    y_to_meters = axes[1].unit_conversion_factor

    if x_to_meters is None or y_to_meters is None:
        raise ValueError("Неизвестны единицы измерения CRS")

    pixel_area_m2 = (
        pixel_area * x_to_meters * y_to_meters
    )

    return pixel_area_m2 / 1_000_000


def calculate_mask_metrics(
    binary_mask: np.ndarray,
    valid_mask: np.ndarray,
    metadata: dict,
    index_name: str,
    threshold: float,
    method: str
) -> dict:
    """
    Рассчитывает статистику бинарной маски.

    1 — вода;
    0 — не вода.

    Некорректные пиксели исключаются из расчётов.
    """

    if binary_mask.shape != valid_mask.shape:
        raise ValueError(
            "Размер бинарной маски не совпадает с valid_mask"
        )

    valid = valid_mask.astype(bool)

    total_pixels = int(np.count_nonzero(valid))

    if total_pixels == 0:
        raise ValueError("Нет корректных пикселей для анализа")

    water = (binary_mask == 1) & valid

    water_pixels = int(np.count_nonzero(water))

    water_percentage = (
        water_pixels / total_pixels
    ) * 100

    pixel_area_km2 = calculate_pixel_area_km2(metadata)

    water_area_km2 = (
        water_pixels * pixel_area_km2
    )

    return {
        "index_name": index_name,
        "method": method,
        "threshold": float(threshold),
        "water_pixels": water_pixels,
        "total_pixels": total_pixels,
        "water_percentage": water_percentage,
        "pixel_area_km2": pixel_area_km2,
        "water_area_km2": water_area_km2,
    }
