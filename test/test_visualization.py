
from pathlib import Path

import matplotlib.pyplot as plt

from core.data_loader import load_bands
from core.indices import calculate_all_indices
from core.thresholds import apply_otsu_threshold

from core.visualization import (
    plot_rgb,
    plot_index,
    plot_mask,
    plot_comparison
)


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results" / "visualizations"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

files = {
    band: open(DATA_DIR / f"{band}.tiff", "rb")
    for band in ("B2", "B3", "B4", "B8", "B11", "B12")
}

try:
    # Загружаем каналы
    bands, metadata = load_bands(files)
    valid_mask = metadata["valid_mask"]

    # Рассчитываем индексы
    indices = calculate_all_indices(bands)

    # Выбираем NDWI для демонстрации
    index_name = "NDWI"
    index = indices[index_name]

    # Получаем маску методом Отсу
    binary_mask, threshold = apply_otsu_threshold(
        index,
        direction="greater"
    )

    # 1. RGB-композит
    fig = plot_rgb(bands, valid_mask)
    fig.savefig(RESULTS_DIR / "rgb.png", dpi=150)
    plt.close(fig)

    # 2. Карта индекса
    fig = plot_index(index, index_name, valid_mask)
    fig.savefig(RESULTS_DIR / "ndwi.png", dpi=150)
    plt.close(fig)

    # 3. Бинарная маска
    fig = plot_mask(binary_mask, valid_mask)
    fig.savefig(RESULTS_DIR / "mask.png", dpi=150)
    plt.close(fig)

    # 4. Сравнительное изображение
    fig = plot_comparison(
        bands=bands,
        index=index,
        index_name=index_name,
        binary_mask=binary_mask,
        threshold=threshold,
        valid_mask=valid_mask
    )

    fig.savefig(
        RESULTS_DIR / "comparison.png",
        dpi=150,
        bbox_inches="tight"
    )
    plt.close(fig)

    print("Визуализация успешно завершена!")
    print(f"Порог NDWI (Otsu): {threshold:.4f}")
    print(f"Результаты сохранены в: {RESULTS_DIR}")

finally:
    for file in files.values():
        file.close()
