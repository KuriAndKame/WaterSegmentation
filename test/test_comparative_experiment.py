import rasterio

from core.data_loader import load_bands
from core.indices import calculate_all_indices
from core.experiment import run_comparative_experiment


# 1. Загружаем спутниковые каналы
print("ЗАГРУЗКА СПУТНИКОВЫХ КАНАЛОВ")

bands, metadata = load_bands({
    band_name: open(f"data/{band_name}.tiff", "rb")
    for band_name in ["B2", "B3", "B4", "B8", "B11", "B12"]
})

print("Каналы загружены.")


# 2. Рассчитываем спектральные индексы
print("\nРАСЧЁТ СПЕКТРАЛЬНЫХ ИНДЕКСОВ")

indices = calculate_all_indices(bands)

print("Индексы рассчитаны.")


# 3. Загружаем эталонную маску
print("\nЗАГРУЗКА ЭТАЛОННОЙ МАСКИ")

with rasterio.open("data/reference/w6.tif") as src:

    reference_mask = src.read(1, masked=False)

    reference_metadata = {
        "transform": src.transform,
        "crs": src.crs,
        "height": src.height,
        "width": src.width
    }

print("Эталонная маска загружена.")


# 4. Запускаем сравнительный эксперимент
print("\nЗАПУСК СРАВНИТЕЛЬНОГО ЭКСПЕРИМЕНТА")

comparison_df, detailed_results = run_comparative_experiment(
    indices=indices,
    reference_mask=reference_mask,
    source_metadata=metadata,
    reference_metadata=reference_metadata
)


# 5. Выводим итоговую таблицу
print("\nРЕЗУЛЬТАТЫ СРАВНЕНИЯ")

print(
    comparison_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# 6. Лучшие результаты
print("\nЛУЧШИЕ РЕЗУЛЬТАТЫ ПО F1")

best_results = (
    comparison_df
    .sort_values("f1_score", ascending=False)
    .drop_duplicates("index_name")
)

print(
    best_results[
        [
            "index_name",
            "classification_method",
            "threshold",
            "f1_score",
            "IoU"
        ]
    ].to_string(index=False)
)

print("\nЭКСПЕРИМЕНТ ЗАВЕРШЁН")