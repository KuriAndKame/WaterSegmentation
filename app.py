import streamlit as st
import numpy as np
import rasterio
import matplotlib.pyplot as plt

from rasterio.io import MemoryFile
from rasterio.warp import reproject, Resampling

from core.data_loader import REQUIRED_BANDS, load_bands
from core.indices import calculate_all_indices
from core.visualization import (
    plot_rgb,
    plot_index,
    plot_mask,
    plot_f1_comparison,
    plot_iou_comparison,
    plot_all_comparison_masks,
    save_figure_to_png
)

from core.experiment import (
    run_comparative_experiment,
    create_comparison_masks
)

from core.thresholds import (
    apply_manual_threshold,
    apply_otsu_threshold
)

from core.metrics import calculate_mask_metrics
from core.optimization import optimize_threshold


# ============================================================
# НАСТРОЙКА ПРИЛОЖЕНИЯ
# ============================================================

st.set_page_config(
    page_title="WaterBody Analyzer",
    page_icon="🌊",
    layout="wide"
)


# ============================================================
# ИНИЦИАЛИЗАЦИЯ SESSION STATE
# ============================================================

if "bands" not in st.session_state:
    st.session_state.bands = None

if "metadata" not in st.session_state:
    st.session_state.metadata = None

if "indices" not in st.session_state:
    st.session_state.indices = None

if "classification_mask" not in st.session_state:
    st.session_state.classification_mask = None

if "classification_metrics" not in st.session_state:
    st.session_state.classification_metrics = None

if "classification_valid_mask" not in st.session_state:
    st.session_state.classification_valid_mask = None

if "optimization_results" not in st.session_state:
    st.session_state.optimization_results = None

if "comparison_results" not in st.session_state:
    st.session_state.comparison_results = None

if "comparison_masks" not in st.session_state:
    st.session_state.comparison_masks = None

if "comparison_reference_mask" not in st.session_state:
    st.session_state.comparison_reference_mask = None

if "comparison_details" not in st.session_state:
    st.session_state.comparison_details = None


# ============================================================
# ЗАГОЛОВОК
# ============================================================

st.title("🌊 WaterBody Analyzer")

st.caption(
    "Анализ водных объектов по мультиспектральным спутниковым данным"
)

st.divider()


# ============================================================
# 1. ЗАГРУЗКА СПУТНИКОВЫХ ДАННЫХ
# ============================================================

st.header("1. Загрузка спутниковых данных")

st.write(
    "Загрузите шесть спектральных каналов Sentinel-2 "
    "в формате GeoTIFF (.tif или .tiff)."
)

uploaded_files = {}

columns = st.columns(3)

for i, band_name in enumerate(REQUIRED_BANDS):

    with columns[i % 3]:

        uploaded_files[band_name] = st.file_uploader(
            f"Канал {band_name}",
            type=["tif", "tiff"],
            key=f"upload_{band_name}"
        )


uploaded_count = sum(
    file is not None
    for file in uploaded_files.values()
)

st.progress(
    uploaded_count / len(REQUIRED_BANDS),
    text=f"Загружено каналов: {uploaded_count}/{len(REQUIRED_BANDS)}"
)


if uploaded_count == len(REQUIRED_BANDS):

    if st.button(
        "Загрузить и проверить данные",
        type="primary",
        key="load_data"
    ):

        try:

            with st.spinner("Чтение и выравнивание каналов..."):

                bands, metadata = load_bands(uploaded_files)

                st.session_state.bands = bands
                st.session_state.metadata = metadata
                st.session_state.indices = None

                # Сбрасываем старые результаты
                st.session_state.classification_mask = None
                st.session_state.classification_metrics = None
                st.session_state.classification_valid_mask = None
                st.session_state.optimization_results = None
                st.session_state.comparison_results = None
                st.session_state.comparison_details = None
                st.session_state.comparison_masks = None
                st.session_state.comparison_reference_mask = None

            st.success("Все каналы успешно загружены!")

        except Exception as error:

            st.error(
                f"Ошибка при загрузке данных: {error}"
            )

else:

    st.info(
        "Загрузите все шесть каналов, чтобы продолжить."
    )


# ============================================================
# 2. ИНФОРМАЦИЯ О ЗАГРУЖЕННЫХ ДАННЫХ
# ============================================================

if st.session_state.bands is not None:

    bands = st.session_state.bands
    metadata = st.session_state.metadata

    st.subheader("Информация о данных")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Размер изображения",
        f"{metadata['height']} × {metadata['width']}"
    )

    col2.metric(
        "Всего пикселей",
        f"{metadata['total_pixels']:,}"
    )

    col3.metric(
        "Валидных пикселей",
        f"{metadata['valid_pixels']:,}"
    )

    st.write(
        "**Система координат (CRS):**",
        metadata["crs"]
    )

    st.write(
        "**Пространственное разрешение:**",
        metadata["resolution"]
    )

    with st.expander("Загруженные каналы"):

        for band_name, band in bands.items():

            st.write(
                f"- {band_name}: {band.shape}"
            )

    # ========================================================
    # 3. РАСЧЁТ СПЕКТРАЛЬНЫХ ИНДЕКСОВ
    # ========================================================

    st.divider()

    st.header("2. Расчёт спектральных индексов")

    if st.button(
        "Рассчитать все индексы",
        type="primary",
        key="calculate_indices"
    ):

        try:

            with st.spinner("Вычисление спектральных индексов..."):

                st.session_state.indices = calculate_all_indices(
                    bands
                )

                # Старые результаты классификации больше
                # не соответствуют новым индексам
                st.session_state.classification_mask = None
                st.session_state.classification_metrics = None
                st.session_state.classification_valid_mask = None
                st.session_state.optimization_results = None

            st.success(
                "Все спектральные индексы рассчитаны!"
            )

        except Exception as error:

            st.error(
                f"Ошибка при расчёте индексов: {error}"
            )

    # ========================================================
    # 4. СТАТИСТИКА СПЕКТРАЛЬНЫХ ИНДЕКСОВ
    # ========================================================

    if st.session_state.indices is not None:

        st.subheader("Статистика индексов")

        indices = st.session_state.indices
        valid_mask = metadata["valid_mask"]

        for index_name, index_data in indices.items():

            valid_values = index_data[
                valid_mask & np.isfinite(index_data)
            ]

            if valid_values.size == 0:
                continue

            st.markdown(
                f"**{index_name}**"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Минимум",
                f"{valid_values.min():.4f}"
            )

            col2.metric(
                "Максимум",
                f"{valid_values.max():.4f}"
            )

            col3.metric(
                "Среднее",
                f"{valid_values.mean():.4f}"
            )

    # ========================================================
    # 5. ВИЗУАЛИЗАЦИЯ
    # ========================================================

    if st.session_state.bands is not None:

        st.divider()

        st.header("3. Визуализация спутниковых данных")

        bands = st.session_state.bands
        metadata = st.session_state.metadata

        if st.session_state.indices is not None:

            indices = st.session_state.indices

            tab_rgb, tab_indices = st.tabs(
                [
                    "RGB-композиция",
                    "Спектральные индексы"
                ]
            )

            with tab_rgb:

                st.subheader(
                    "Естественная цветовая композиция"
                )

                rgb_figure = plot_rgb(
                    bands,
                    metadata["valid_mask"]
                )

                st.pyplot(rgb_figure)

                plt.close(rgb_figure)

                st.caption(
                    "RGB: красный — B4, зелёный — B3, синий — B2."
                )

            with tab_indices:

                selected_visual_index = st.selectbox(
                    "Выберите спектральный индекс",
                    options=list(indices.keys()),
                    key="visualization_index"
                )

                index_figure = plot_index(
                    indices[selected_visual_index],
                    selected_visual_index,
                    metadata["valid_mask"]
                )

                st.pyplot(index_figure)

                plt.close(index_figure)

        else:

            st.info(
                "Сначала рассчитайте спектральные индексы."
            )

    # ========================================================
    # 6. КЛАССИФИКАЦИЯ ВОДНЫХ ОБЪЕКТОВ
    # ========================================================

    if st.session_state.indices is not None:

        st.divider()

        st.header("4. Классификация водных объектов")

        indices = st.session_state.indices
        metadata = st.session_state.metadata

        col1, col2 = st.columns(2)

        with col1:

            selected_index = st.selectbox(
                "Спектральный индекс",
                options=list(indices.keys()),
                key="classification_index"
            )

        with col2:

            selected_method = st.selectbox(
                "Метод классификации",
                options=[
                    "Ручной порог",
                    "Метод Отсу (Otsu)",
                    "Оптимизация по F1"
                ],
                key="classification_method"
            )

        # Предполагаемое направление выделения воды
        directions = {
            "NDWI": "greater",
            "MNDWI": "greater",
            "NDVI": "less",
            "NDMI": "greater",
            "WRI": "greater",
            "AWEI": "greater"
        }

        direction = st.radio(
            "Направление сравнения",

            options=[
                "greater",
                "less"
            ],

            index=(
                0
                if directions[selected_index] == "greater"
                else 1
            ),

            horizontal=True,

            format_func=lambda x: (
                "Выше порога → вода"
                if x == "greater"
                else "Ниже порога → вода"
            )
        )

        # ----------------------------------------------------
        # НАСТРОЙКИ РУЧНОГО ПОРОГА
        # ----------------------------------------------------

        if selected_method == "Ручной порог":

            valid_values = indices[selected_index][
                metadata["valid_mask"]
                & np.isfinite(indices[selected_index])
            ]

            threshold = st.number_input(
                "Пороговое значение",
                value=float(np.median(valid_values)),
                format="%.6f"
            )

        # ----------------------------------------------------
        # НАСТРОЙКИ МЕТОДА ОТСУ
        # ----------------------------------------------------

        elif selected_method == "Метод Отсу (Otsu)":

            st.info(
                "Порог будет автоматически рассчитан "
                "методом Отсу."
            )

        # ----------------------------------------------------
        # НАСТРОЙКИ ОПТИМИЗАЦИИ ПО F1
        # ----------------------------------------------------

        elif selected_method == "Оптимизация по F1":

            st.info(
                "Загрузите эталонную бинарную маску GeoTIFF "
                "для подбора оптимального порога."
            )

            reference_file = st.file_uploader(
                "Эталонная маска",
                type=["tif", "tiff"],
                key="reference_mask_upload"
            )

        # ----------------------------------------------------
        # ВЫПОЛНЕНИЕ КЛАССИФИКАЦИИ
        # ----------------------------------------------------

        if st.button(
            "Выполнить классификацию",
            type="primary",
            key="run_classification"
        ):

            try:

                index_image = indices[selected_index]

                with st.spinner(
                    "Выполняется классификация..."
                ):

                    # ========================================
                    # 1. РУЧНОЙ ПОРОГ
                    # ========================================

                    if selected_method == "Ручной порог":

                        binary_mask = apply_manual_threshold(
                            index_image,
                            threshold,
                            direction
                        )

                        used_threshold = threshold

                        valid_mask = metadata["valid_mask"]

                        classification_metadata = metadata

                        st.session_state.optimization_results = None

                    # ========================================
                    # 2. МЕТОД ОТСУ
                    # ========================================

                    elif selected_method == "Метод Отсу (Otsu)":

                        binary_mask, used_threshold = (
                            apply_otsu_threshold(
                                index_image,
                                direction
                            )
                        )

                        valid_mask = metadata["valid_mask"]

                        classification_metadata = metadata

                        st.session_state.optimization_results = None

                    # ========================================
                    # 3. ОПТИМИЗАЦИЯ ПО F1
                    # ========================================

                    elif selected_method == "Оптимизация по F1":

                        if reference_file is None:

                            raise ValueError(
                                "Сначала загрузите эталонную маску."
                            )

                        # ------------------------------------
                        # ЧТЕНИЕ ЭТАЛОННОЙ МАСКИ
                        # ------------------------------------

                        with MemoryFile(
                            reference_file.getvalue()
                        ) as memory_file:

                            with memory_file.open() as source:

                                reference_mask = source.read(
                                    1,
                                    masked=False
                                )

                                reference_metadata = {
                                    "transform": source.transform,
                                    "crs": source.crs,
                                    "height": source.height,
                                    "width": source.width
                                }

                        if reference_metadata["crs"] is None:

                            raise ValueError(
                                "У эталонной маски отсутствует CRS."
                            )

                        # Проверяем значения эталонной маски
                        if not np.all(
                            np.isin(
                                np.unique(reference_mask),
                                [0, 1]
                            )
                        ):

                            raise ValueError(
                                "Эталонная маска должна содержать "
                                "только значения 0 и 1."
                            )

                        # ------------------------------------
                        # ОПТИМИЗАЦИЯ ПО F1
                        # ------------------------------------

                        (
                            results_df,
                            best_result,
                            otsu_result,
                            evaluation_mask
                        ) = optimize_threshold(

                            index_image=index_image,

                            reference_mask=reference_mask,

                            source_metadata=metadata,

                            reference_metadata=reference_metadata,

                            direction=direction
                        )

                        used_threshold = float(
                            best_result["threshold"]
                        )

                        # ------------------------------------
                        # ПЕРЕНОС ИНДЕКСА НА СЕТКУ ЭТАЛОНА
                        # ------------------------------------

                        source_index = np.where(

                            metadata["valid_mask"]
                            & np.isfinite(index_image),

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

                            src_transform=metadata["transform"],

                            src_crs=metadata["crs"],

                            src_nodata=np.nan,

                            dst_transform=reference_metadata["transform"],

                            dst_crs=reference_metadata["crs"],

                            dst_nodata=np.nan,

                            resampling=Resampling.nearest
                        )

                        # ------------------------------------
                        # СОЗДАНИЕ БИНАРНОЙ МАСКИ
                        # ------------------------------------

                        binary_mask = apply_manual_threshold(

                            target_index,

                            used_threshold,

                            direction
                        )

                        valid_mask = evaluation_mask

                        # ------------------------------------
                        # РАСЧЁТ ПЛОЩАДИ И МЕТРИК
                        # ------------------------------------

                        transform = reference_metadata["transform"]

                        pixel_area_km2 = abs(

                            transform.a * transform.e
                            - transform.b * transform.d

                        ) / 1_000_000

                        total_pixels = int(
                            valid_mask.sum()
                        )

                        water_pixels = int(
                            np.count_nonzero(
                                binary_mask[valid_mask] == 1
                            )
                        )

                        water_percentage = (

                            water_pixels / total_pixels * 100

                            if total_pixels > 0

                            else 0
                        )

                        classification_metrics = {

                            "index_name": selected_index,

                            "method": selected_method,

                            "threshold": used_threshold,

                            "water_pixels": water_pixels,

                            "total_pixels": total_pixels,

                            "water_percentage": water_percentage,

                            "pixel_area_km2": pixel_area_km2,

                            "water_area_km2": (
                                water_pixels * pixel_area_km2
                            )
                        }

                        st.session_state.optimization_results = (
                            results_df
                        )

                # ============================================
                # РАСЧЁТ МЕТРИК ДЛЯ РУЧНОГО ПОРОГА И ОТСУ
                # ============================================

                if selected_method != "Оптимизация по F1":

                    classification_metrics = (
                        calculate_mask_metrics(

                            binary_mask=binary_mask,

                            valid_mask=valid_mask,

                            metadata=classification_metadata,

                            index_name=selected_index,

                            threshold=used_threshold,

                            method=selected_method
                        )
                    )

                # ============================================
                # СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
                # ============================================

                st.session_state.classification_mask = binary_mask

                st.session_state.classification_valid_mask = valid_mask

                st.session_state.classification_metrics = (
                    classification_metrics
                )

                st.success(
                    "Классификация успешно выполнена!"
                )

            except Exception as error:

                st.error(
                    f"Ошибка классификации: {error}"
                )

    # ========================================================
    # 7. РЕЗУЛЬТАТЫ КЛАССИФИКАЦИИ
    # ========================================================

    if st.session_state.classification_mask is not None:

        st.divider()

        st.header("5. Результаты классификации")

        result = st.session_state.classification_metrics

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Площадь воды",
            f"{result['water_area_km2']:.3f} км²"
        )

        col2.metric(
            "Пикселей воды",
            f"{result['water_pixels']:,}"
        )

        col3.metric(
            "Доля воды",
            f"{result['water_percentage']:.2f}%"
        )

        st.write(
            f"**Индекс:** {result['index_name']}"
        )

        st.write(
            f"**Метод:** {result['method']}"
        )

        st.write(
            f"**Порог:** {result['threshold']:.6f}"
        )

        # Показываем F1 для оптимизации
        if (
            result["method"] == "Оптимизация по F1"
            and st.session_state.optimization_results is not None
        ):

            best_f1 = st.session_state.optimization_results[
                "f1_score"
            ].max()

            st.metric(
                "Максимальный F1-score",
                f"{best_f1:.4f}"
            )

        # --------------------------------------------
        # БИНАРНАЯ МАСКА
        # --------------------------------------------

        st.subheader("Бинарная маска")

        mask_figure = plot_mask(

            st.session_state.classification_mask,

            st.session_state.classification_valid_mask
        )

        st.pyplot(mask_figure)

        plt.close(mask_figure)

        # --------------------------------------------
        # РЕЗУЛЬТАТЫ ПОДБОРА ПОРОГОВ
        # --------------------------------------------

        if st.session_state.optimization_results is not None:

            st.subheader(
                "Результаты оптимизации порога"
            )

            st.write(
                "Сравнение проверенных пороговых значений."
            )

            results_df = st.session_state.optimization_results

            display_columns = [
                "threshold",
                "method",
                "precision",
                "recall",
                "f1_score"
            ]

            available_columns = [
                column
                for column in display_columns
                if column in results_df.columns
            ]

            st.dataframe(
                results_df[available_columns].sort_values(
                    by="f1_score",
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )

    # ========================================================
    # 8. СРАВНИТЕЛЬНЫЙ ЭКСПЕРИМЕНТ
    # ========================================================

    if st.session_state.indices is not None:

        st.divider()

        st.header("6. Сравнительный эксперимент")

        st.write(
            "Сравнение шести спектральных индексов "
            "по двум методам определения порога: "
            "методу Отсу и оптимизации по F1-score."
        )

        st.info(
            "Для проведения эксперимента загрузите эталонную "
            "бинарную маску водных объектов. Все индексы будут "
            "оцениваться на общей области валидных пикселей."
        )

        comparison_reference_file = st.file_uploader(
            "Эталонная маска для сравнительного эксперимента",
            type=["tif", "tiff"],
            key="comparison_reference_upload"
        )

        if st.button(
            "Запустить сравнительный эксперимент",
            type="primary",
            key="run_comparative_experiment"
        ):

            try:

                if comparison_reference_file is None:

                    raise ValueError(
                        "Сначала загрузите эталонную маску."
                    )

                with st.spinner(
                    "Выполняется сравнение спектральных индексов..."
                ):

                    # ----------------------------------------
                    # ЧТЕНИЕ ЭТАЛОННОЙ МАСКИ
                    # ----------------------------------------

                    with MemoryFile(
                        comparison_reference_file.getvalue()
                    ) as memory_file:

                        with memory_file.open() as source:

                            reference_mask = source.read(
                                1,
                                masked=False
                            )

                            reference_metadata = {
                                "transform": source.transform,
                                "crs": source.crs,
                                "height": source.height,
                                "width": source.width
                            }

                    if reference_metadata["crs"] is None:

                        raise ValueError(
                            "У эталонной маски отсутствует CRS."
                        )

                    if not np.all(
                        np.isin(
                            np.unique(reference_mask),
                            [0, 1]
                        )
                    ):

                        raise ValueError(
                            "Эталонная маска должна содержать "
                            "только значения 0 и 1."
                        )

                    # ----------------------------------------
                    # ЗАПУСК ЭКСПЕРИМЕНТА
                    # ----------------------------------------

                    comparison_df, detailed_results = (
                        run_comparative_experiment(

                            indices=st.session_state.indices,

                            reference_mask=reference_mask,

                            source_metadata=st.session_state.metadata,

                            reference_metadata=reference_metadata
                        )
                    )

                    # Сохраняем результаты
                    st.session_state.comparison_results = (
                        comparison_df
                    )

                    st.session_state.comparison_details = (
                        detailed_results
                    )

                    # ----------------------------------------
                    # СОЗДАНИЕ МАСОК КЛАССИФИКАЦИИ
                    # ----------------------------------------

                    comparison_masks = create_comparison_masks(
                        indices=st.session_state.indices,

                        comparison_df=comparison_df,

                        reference_mask=reference_mask,

                        source_metadata=st.session_state.metadata,

                        reference_metadata=reference_metadata
                    )

                    st.session_state.comparison_masks = comparison_masks

                    st.session_state.comparison_reference_mask = reference_mask.copy()

                st.success(
                    "Сравнительный эксперимент успешно завершён!"
                )

            except Exception as error:

                st.error(
                    f"Ошибка сравнительного эксперимента: {error}"
                )

        # ====================================================
        # ОТОБРАЖЕНИЕ РЕЗУЛЬТАТОВ
        # ====================================================

        if st.session_state.comparison_results is not None:

            comparison_df = st.session_state.comparison_results

            st.subheader("Итоговая таблица результатов")

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

            # -----------------------------------------------
            # ГРАФИК F1-SCORE
            # -----------------------------------------------

            st.subheader("Сравнение F1-score")

            f1_figure = plot_f1_comparison(
                comparison_df
            )

            st.pyplot(f1_figure)

            f1_png = save_figure_to_png(
                f1_figure,
                dpi=300
            )

            st.download_button(
                label="Скачать график F1-score (PNG)",
                data=f1_png,
                file_name="f1_score_comparison.png",
                mime="image/png",
                key="download_f1_chart"
            )

            plt.close(f1_figure)

            # -----------------------------------------------
            # ГРАФИК IoU
            # -----------------------------------------------

            st.subheader("Сравнение IoU")

            iou_figure = plot_iou_comparison(
                comparison_df
            )

            st.pyplot(iou_figure)

            iou_png = save_figure_to_png(
                iou_figure,
                dpi=300
            )

            st.download_button(
                label="Скачать график IoU (PNG)",
                data=iou_png,
                file_name="iou_comparison.png",
                mime="image/png",
                key="download_iou_chart"
            )

            plt.close(iou_figure)

            # -----------------------------------------------
            # ЛУЧШИЕ РЕЗУЛЬТАТЫ
            # -----------------------------------------------

            st.subheader("Лучшие результаты по F1-score")

            best_results = (
                comparison_df
                .sort_values(
                    "f1_score",
                    ascending=False
                )
                .drop_duplicates("index_name")
                .reset_index(drop=True)
            )

            st.dataframe(
                best_results[
                    [
                        "index_name",
                        "classification_method",
                        "threshold",
                        "f1_score",
                        "IoU"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

            # -----------------------------------------------
            # ВИЗУАЛЬНОЕ СРАВНЕНИЕ МАСОК
            # -----------------------------------------------

            st.divider()

            st.subheader("Визуальное сравнение масок")

            if (
                st.session_state.comparison_masks is not None
                and st.session_state.comparison_reference_mask is not None
            ):

                mask_comparison_figure = plot_all_comparison_masks(
                    masks=st.session_state.comparison_masks,

                    reference_mask=st.session_state.comparison_reference_mask
                )

                st.pyplot(
                    mask_comparison_figure,
                    use_container_width=True
                )

                # Подготовка PNG
                png_data = save_figure_to_png(
                    mask_comparison_figure,
                    dpi=300
                )

                st.download_button(
                    label="Скачать изображение PNG",
                    data=png_data,
                    file_name="water_masks_comparison.png",
                    mime="image/png",
                    key="download_comparison_masks"
                )

                plt.close(mask_comparison_figure)
