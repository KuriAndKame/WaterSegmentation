
import numpy as np
import matplotlib.pyplot as plt


def _get_valid_mask(
    image: np.ndarray,
    valid_mask: np.ndarray | None = None
) -> np.ndarray:
    """Формирует маску корректных пикселей."""

    mask = np.isfinite(image)

    if valid_mask is not None:
        if valid_mask.shape != image.shape:
            raise ValueError(
                "Размер valid_mask не совпадает с размером изображения"
            )

        mask &= valid_mask.astype(bool)

    return mask


def create_rgb_image(
    bands: dict[str, np.ndarray],
    valid_mask: np.ndarray | None = None
) -> np.ndarray:
    """
    Создаёт RGB-композит из каналов Sentinel-2:
    R = B4, G = B3, B = B2.

    Для отображения применяется растяжение контраста
    по процентилям 2 и 98.
    """

    required_bands = ("B4", "B3", "B2")

    for band in required_bands:
        if band not in bands:
            raise ValueError(f"Отсутствует канал {band}")

    red = bands["B4"]
    green = bands["B3"]
    blue = bands["B2"]

    if red.shape != green.shape or red.shape != blue.shape:
        raise ValueError("Размеры RGB-каналов не совпадают")

    mask = np.isfinite(red) & np.isfinite(green) & np.isfinite(blue)

    if valid_mask is not None:
        if valid_mask.shape != red.shape:
            raise ValueError(
                "Размер valid_mask не совпадает с размером каналов"
            )
        mask &= valid_mask.astype(bool)

    if not np.any(mask):
        raise ValueError("Нет корректных пикселей для RGB-композита")

    rgb = np.zeros((*red.shape, 3), dtype=np.float32)

    for i, band in enumerate((red, green, blue)):
        values = band[mask]

        low, high = np.percentile(values, (2, 98))

        if high == low:
            rgb[:, :, i] = 0
            continue

        stretched = (band - low) / (high - low)
        rgb[:, :, i] = np.clip(stretched, 0, 1)

    # Некорректные пиксели отображаем чёрными.
    rgb[~mask] = 0

    return rgb


def plot_rgb(
    bands: dict[str, np.ndarray],
    valid_mask: np.ndarray | None = None
) -> plt.Figure:
    """Строит RGB-композит Sentinel-2."""

    rgb = create_rgb_image(bands, valid_mask)

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.imshow(rgb)
    ax.set_title("RGB-композит Sentinel-2 (B4, B3, B2)")
    ax.axis("off")

    fig.tight_layout()

    return fig


def plot_index(
    index: np.ndarray,
    name: str,
    valid_mask: np.ndarray | None = None
) -> plt.Figure:
    """Строит цветную карту спектрального индекса."""

    mask = _get_valid_mask(index, valid_mask)
    image = np.ma.masked_where(~mask, index)

    fig, ax = plt.subplots(figsize=(12, 8))

    cmap = plt.get_cmap("RdYlBu").copy()
    cmap.set_bad(color="black")

    plot = ax.imshow(image, cmap=cmap)
    fig.colorbar(plot, ax=ax, label="Значение индекса")

    ax.set_title(f"Спектральный индекс {name}")
    ax.axis("off")

    fig.tight_layout()

    return fig


def plot_mask(
    binary_mask: np.ndarray,
    valid_mask: np.ndarray | None = None
) -> plt.Figure:
    """
    Отображает бинарную маску:
    1 — вода;
    0 — не вода.
    """

    mask = _get_valid_mask(binary_mask, valid_mask)

    image = np.ma.masked_where(~mask, binary_mask)

    fig, ax = plt.subplots(figsize=(12, 8))

    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(color="black")

    ax.imshow(image, cmap=cmap, vmin=0, vmax=1)

    ax.set_title("Бинарная маска водных объектов")
    ax.axis("off")

    fig.tight_layout()

    return fig


def plot_comparison(
    bands: dict[str, np.ndarray],
    index: np.ndarray,
    index_name: str,
    binary_mask: np.ndarray,
    threshold: float,
    valid_mask: np.ndarray | None = None
) -> plt.Figure:
    """
    Строит сравнительное изображение из трёх панелей:
    RGB, спектральный индекс и бинарная маска.
    """

    rgb = create_rgb_image(bands, valid_mask)

    index_mask = _get_valid_mask(index, valid_mask)
    index_image = np.ma.masked_where(~index_mask, index)

    mask_valid = _get_valid_mask(binary_mask, valid_mask)
    mask_image = np.ma.masked_where(~mask_valid, binary_mask)

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))

    axes[0].imshow(rgb)
    axes[0].set_title("Исходный RGB-снимок")
    axes[0].axis("off")

    cmap_index = plt.get_cmap("RdYlBu").copy()
    cmap_index.set_bad(color="black")

    index_plot = axes[1].imshow(index_image, cmap=cmap_index)
    axes[1].set_title(f"{index_name}")
    fig.colorbar(index_plot, ax=axes[1], fraction=0.046, pad=0.04)

    cmap_mask = plt.get_cmap("Blues").copy()
    cmap_mask.set_bad(color="black")

    axes[2].imshow(
        mask_image,
        cmap=cmap_mask,
        vmin=0,
        vmax=1
    )
    axes[2].set_title(
        f"Маска воды\nПорог: {threshold:.4f}"
    )
    axes[2].axis("off")

    fig.tight_layout()

    return fig
