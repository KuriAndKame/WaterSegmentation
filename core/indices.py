
import numpy as np


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """
    Безопасное деление массивов.
    Если знаменатель равен нулю, результатом будет NaN.
    """
    result = np.full(numerator.shape, np.nan, dtype=np.float32)

    np.divide(
        numerator,
        denominator,
        out=result,
        where=(denominator != 0)
    )

    return result


def calculate_ndwi(bands: dict[str, np.ndarray]) -> np.ndarray:
    """NDWI = (B3 - B8) / (B3 + B8)"""
    return safe_divide(
        bands["B3"] - bands["B8"],
        bands["B3"] + bands["B8"]
    )


def calculate_mndwi(bands: dict[str, np.ndarray]) -> np.ndarray:
    """MNDWI = (B3 - B11) / (B3 + B11)"""
    return safe_divide(
        bands["B3"] - bands["B11"],
        bands["B3"] + bands["B11"]
    )


def calculate_ndvi(bands: dict[str, np.ndarray]) -> np.ndarray:
    """NDVI = (B8 - B4) / (B8 + B4)"""
    return safe_divide(
        bands["B8"] - bands["B4"],
        bands["B8"] + bands["B4"]
    )


def calculate_ndmi(bands: dict[str, np.ndarray]) -> np.ndarray:
    """NDMI = (B8 - B11) / (B8 + B11)"""
    return safe_divide(
        bands["B8"] - bands["B11"],
        bands["B8"] + bands["B11"]
    )


def calculate_wri(bands: dict[str, np.ndarray]) -> np.ndarray:
    """WRI = (B3 + B4) / (B8 + B11)"""
    return safe_divide(
        bands["B3"] + bands["B4"],
        bands["B8"] + bands["B11"]
    )


def calculate_awei(bands: dict[str, np.ndarray]) -> np.ndarray:
    """AWEIsh = B2 + 2.5*B3 - 1.5*(B8 + B11) - 0.25*B12"""
    return (
        bands["B2"]
        + 2.5 * bands["B3"]
        - 1.5 * (bands["B8"] + bands["B11"])
        - 0.25 * bands["B12"]
    )


def calculate_all_indices(
    bands: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Рассчитывает все используемые спектральные индексы."""

    required_bands = {"B2", "B3", "B4", "B8", "B11", "B12"}
    missing_bands = required_bands - bands.keys()

    if missing_bands:
        raise ValueError(
            f"Отсутствуют необходимые каналы: {', '.join(sorted(missing_bands))}"
        )

    return {
        "NDWI": calculate_ndwi(bands),
        "MNDWI": calculate_mndwi(bands),
        "NDVI": calculate_ndvi(bands),
        "NDMI": calculate_ndmi(bands),
        "WRI": calculate_wri(bands),
        "AWEI": calculate_awei(bands),
    }
