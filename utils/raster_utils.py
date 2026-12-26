import numpy as np

from rasterio.io import MemoryFile
from rasterio.warp import reproject, Resampling


def load_reference_mask(uploaded_file):
    """
    Читает эталонную бинарную маску GeoTIFF.

    Возвращает:
        reference_mask: бинарная маска;
        reference_metadata: пространственные метаданные.
    """

    with MemoryFile(uploaded_file.getvalue()) as memory_file:

        with memory_file.open() as source:

            if source.crs is None:
                raise ValueError(
                    "У эталонной маски отсутствует CRS."
                )

            reference_mask = source.read(1, masked=False)

            reference_metadata = {
                "transform": source.transform,
                "crs": source.crs,
                "height": source.height,
                "width": source.width
            }

    unique_values = np.unique(reference_mask)

    if not np.all(np.isin(unique_values, [0, 1])):
        raise ValueError(
            "Эталонная маска должна содержать только значения 0 и 1."
        )

    return reference_mask, reference_metadata


def reproject_index(
    index_image,
    source_metadata,
    target_metadata
):
    """
    Переносит спектральный индекс на пространственную
    сетку эталонной маски.
    """

    source_index = np.where(
        source_metadata["valid_mask"]
        & np.isfinite(index_image),
        index_image,
        np.nan
    ).astype(np.float32)

    target_index = np.full(
        (
            target_metadata["height"],
            target_metadata["width"]
        ),
        np.nan,
        dtype=np.float32
    )

    reproject(
        source=source_index,
        destination=target_index,

        src_transform=source_metadata["transform"],
        src_crs=source_metadata["crs"],
        src_nodata=np.nan,

        dst_transform=target_metadata["transform"],
        dst_crs=target_metadata["crs"],
        dst_nodata=np.nan,

        resampling=Resampling.nearest
    )

    return target_index


def calculate_water_area(mask, valid_mask, transform):
    """
    Рассчитывает площадь классифицированной водной поверхности.
    """

    pixel_area_km2 = abs(
        transform.a * transform.e
        - transform.b * transform.d
    ) / 1_000_000

    total_pixels = int(valid_mask.sum())

    water_pixels = int(
        np.count_nonzero(mask[valid_mask] == 1)
    )

    water_percentage = (
        water_pixels / total_pixels * 100
        if total_pixels > 0
        else 0
    )

    return {
        "water_pixels": water_pixels,
        "total_pixels": total_pixels,
        "water_percentage": water_percentage,
        "pixel_area_km2": pixel_area_km2,
        "water_area_km2": water_pixels * pixel_area_km2
    }