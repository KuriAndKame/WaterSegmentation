
from typing import BinaryIO

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.warp import reproject, Resampling


REQUIRED_BANDS = ("B2", "B3", "B4", "B8", "B11", "B12")


def validate_bands(files: dict[str, BinaryIO]) -> None:
    """Проверяет наличие всех необходимых спектральных каналов."""

    missing = set(REQUIRED_BANDS) - set(files.keys())

    if missing:
        raise ValueError(
            f"Отсутствуют необходимые каналы: {sorted(missing)}"
        )


def read_band(file) -> tuple[np.ndarray, dict]:
    """Читает GeoTIFF из Streamlit UploadedFile или обычного файла."""

    # Получаем содержимое файла.
    if hasattr(file, "getvalue"):
        content = file.getvalue()
    else:
        content = file.read()

        # Возвращаем указатель в начало файла.
        if hasattr(file, "seek"):
            file.seek(0)

    with MemoryFile(content) as memfile:
        with memfile.open() as dataset:

            if dataset.count != 1:
                raise ValueError("Ожидается одноканальный GeoTIFF.")

            if dataset.crs is None:
                raise ValueError("У изображения отсутствует CRS.")

            band = dataset.read(1, masked=True)
            band = band.astype(np.float32).filled(np.nan)

            metadata = {
                "crs": dataset.crs,
                "transform": dataset.transform,
                "width": dataset.width,
                "height": dataset.height,
                "bounds": dataset.bounds,
                "resolution": dataset.res,
            }

    return band, metadata


def align_band(
    band: np.ndarray,
    source_meta: dict,
    reference_meta: dict
) -> np.ndarray:
    """Приводит канал к пространственной сетке опорного изображения."""

    same_grid = (
        source_meta["crs"] == reference_meta["crs"]
        and source_meta["transform"] == reference_meta["transform"]
        and band.shape == (
            reference_meta["height"],
            reference_meta["width"]
        )
    )

    if same_grid:
        return band

    aligned = np.full(
        (reference_meta["height"], reference_meta["width"]),
        np.nan,
        dtype=np.float32
    )

    reproject(
        source=band,
        destination=aligned,
        src_transform=source_meta["transform"],
        src_crs=source_meta["crs"],
        src_nodata=np.nan,
        dst_transform=reference_meta["transform"],
        dst_crs=reference_meta["crs"],
        dst_nodata=np.nan,
        resampling=Resampling.bilinear
    )

    return aligned


def load_bands(
    files: dict[str, BinaryIO]
) -> tuple[dict[str, np.ndarray], dict]:
    """
    Загружает все необходимые каналы Sentinel-2,
    приводя их к сетке B3.
    """

    validate_bands(files)

    reference, reference_meta = read_band(files["B3"])

    bands = {}

    for name in REQUIRED_BANDS:

        if name == "B3":
            bands[name] = reference
            continue

        band, metadata = read_band(files[name])

        bands[name] = align_band(
            band,
            metadata,
            reference_meta
        )

    valid_mask = np.ones(reference.shape, dtype=bool)

    for band in bands.values():
        valid_mask &= np.isfinite(band)

    metadata = {
        **reference_meta,
        "valid_mask": valid_mask,
        "valid_pixels": int(valid_mask.sum()),
        "total_pixels": int(valid_mask.size),
    }

    return bands, metadata
