
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO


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


def plot_iou_comparison(comparison_df) -> plt.Figure:
    """
    Сравнивает IoU спектральных индексов
    для метода Отсу и оптимизации порога.
    """

    pivot = comparison_df.pivot(
        index="index_name",
        columns="classification_method",
        values="IoU"
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    pivot.plot(
        kind="bar",
        ax=ax,
        width=0.75
    )

    ax.set_title("Сравнение IoU спектральных индексов")
    ax.set_xlabel("Спектральный индекс")
    ax.set_ylabel("IoU")

    ax.set_ylim(0, 1)
    ax.legend(title="Метод определения порога")

    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()

    return fig


def plot_f1_comparison(comparison_df) -> plt.Figure:
    """
    Сравнивает F1-score спектральных индексов
    для метода Отсу и оптимизации порога.
    """

    pivot = comparison_df.pivot(
        index="index_name",
        columns="classification_method",
        values="f1_score"
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    pivot.plot(
        kind="bar",
        ax=ax,
        width=0.75
    )

    ax.set_title("Сравнение F1-score спектральных индексов")
    ax.set_xlabel("Спектральный индекс")
    ax.set_ylabel("F1-score")

    ax.set_ylim(0, 1)
    ax.legend(title="Метод определения порога")

    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()

    return fig


def plot_all_comparison_masks(
    masks,
    reference_mask
) -> plt.Figure:
    """
    Показывает эталонную маску и результаты классификации
    для всех индексов и методов определения порога.

    Столбцы:
    1. Эталонная маска
    2. Метод Отсу
    3. Оптимизация по F1
    """

    index_names = [
        "NDWI",
        "MNDWI",
        "NDVI",
        "NDMI",
        "WRI",
        "AWEI"
    ]

    methods = [
        "Отсу",
        "Оптимизация по F1"
    ]

    fig, axes = plt.subplots(
        nrows=len(index_names),
        ncols=3,
        figsize=(18, 24)
    )

    cmap = plt.cm.gray.copy()
    cmap.set_bad(color="lightgray")

    for row, index_name in enumerate(index_names):

        # Эталонная маска
        axes[row, 0].imshow(
            reference_mask,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[row, 0].set_title(
            f"{index_name}: эталонная маска"
        )

        # Маски двух методов классификации
        for col, method in enumerate(methods, start=1):

            predicted_mask, valid_pixels = masks[
                (index_name, method)
            ]

            display_mask = np.where(
                valid_pixels,
                predicted_mask.astype(float),
                np.nan
            )

            axes[row, col].imshow(
                display_mask,
                cmap=cmap,
                vmin=0,
                vmax=1
            )

            axes[row, col].set_title(
                f"{index_name}: {method}"
            )

        for ax in axes[row]:
            ax.axis("off")

    fig.suptitle(
        "Сравнение масок выделения водных объектов",
        fontsize=18
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.98]
    )

    return fig


def save_figure_to_png(fig, dpi=300):
    """
    Сохраняет Matplotlib Figure в PNG
    и возвращает данные изображения.
    """

    buffer = BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white"
    )

    buffer.seek(0)

    return buffer.getvalue()
