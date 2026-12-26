import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from core.thresholds import (
    apply_manual_threshold,
    apply_otsu_threshold
)

from core.metrics import calculate_mask_metrics
from core.optimization import optimize_threshold
from core.visualization import plot_mask

from utils.raster_utils import (
    load_reference_mask,
    reproject_index,
    calculate_water_area
)

from ui.state import reset_classification


DIRECTIONS = {
    "NDWI": "greater",
    "MNDWI": "greater",
    "NDVI": "less",
    "NDMI": "greater",
    "WRI": "greater",
    "AWEI": "greater"
}

METHODS = [
    "Ручной порог",
    "Метод Отсу (Otsu)",
    "Оптимизация по F1"
]


def render_classification_section():
    """Отображает раздел классификации водных объектов."""

    if st.session_state.indices is None:
        return

    st.divider()

    st.header("4. Классификация водных объектов")

    indices = st.session_state.indices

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
            options=METHODS,
            key="classification_method"
        )

    direction = st.radio(
        "Направление сравнения",
        options=["greater", "less"],
        index=(
            0 if DIRECTIONS.get(selected_index, "greater") == "greater"
            else 1
        ),
        horizontal=True,
        format_func=lambda value: (
            "Выше порога → вода"
            if value == "greater"
            else "Ниже порога → вода"
        ),
        key="classification_direction"
    )

    threshold, reference_file = render_method_settings(
        selected_index,
        selected_method
    )

    if st.button(
        "Выполнить классификацию",
        type="primary",
        key="run_classification"
    ):

        try:

            with st.spinner("Выполняется классификация..."):

                result = execute_classification(
                    selected_index=selected_index,
                    selected_method=selected_method,
                    direction=direction,
                    threshold=threshold,
                    reference_file=reference_file
                )

                st.session_state.classification_mask = result["mask"]

                st.session_state.classification_valid_mask = (
                    result["valid_mask"]
                )

                st.session_state.classification_metrics = (
                    result["metrics"]
                )

                st.session_state.optimization_results = (
                    result["optimization_results"]
                )

            st.success("Классификация успешно выполнена!")

        except Exception as error:

            st.error(f"Ошибка классификации: {error}")

    render_classification_results()


def render_method_settings(selected_index, selected_method):
    """Отображает настройки выбранного метода классификации."""

    threshold = None
    reference_file = None

    if selected_method == "Ручной порог":

        index_data = st.session_state.indices[selected_index]

        valid_mask = (
            st.session_state.metadata["valid_mask"]
            & np.isfinite(index_data)
        )

        valid_values = index_data[valid_mask]

        if valid_values.size == 0:
            st.warning("Нет валидных пикселей для классификации.")
            return threshold, reference_file

        threshold = st.number_input(
            "Пороговое значение",
            value=float(np.median(valid_values)),
            format="%.6f"
        )

    elif selected_method == "Метод Отсу (Otsu)":

        st.info(
            "Порог будет автоматически рассчитан методом Отсу."
        )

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

    return threshold, reference_file


def execute_classification(
    selected_index,
    selected_method,
    direction,
    threshold,
    reference_file
):
    """
    Выполняет классификацию выбранного индекса.

    Возвращает маску, метрики и результаты оптимизации.
    """

    index_image = st.session_state.indices[selected_index]
    metadata = st.session_state.metadata

    optimization_results = None

    # Ручной порог
    if selected_method == "Ручной порог":

        binary_mask = apply_manual_threshold(
            index_image,
            threshold,
            direction
        )

        valid_mask = metadata["valid_mask"]

        metrics = calculate_mask_metrics(
            binary_mask=binary_mask,
            valid_mask=valid_mask,
            metadata=metadata,
            index_name=selected_index,
            threshold=threshold,
            method=selected_method
        )

    # Метод Отсу
    elif selected_method == "Метод Отсу (Otsu)":

        binary_mask, threshold = apply_otsu_threshold(
            index_image,
            direction
        )

        valid_mask = metadata["valid_mask"]

        metrics = calculate_mask_metrics(
            binary_mask=binary_mask,
            valid_mask=valid_mask,
            metadata=metadata,
            index_name=selected_index,
            threshold=threshold,
            method=selected_method
        )

    # Оптимизация по F1
    elif selected_method == "Оптимизация по F1":

        if reference_file is None:
            raise ValueError("Сначала загрузите эталонную маску.")

        reference_mask, reference_metadata = (
            load_reference_mask(reference_file)
        )

        (
            optimization_results,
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

        threshold = float(best_result["threshold"])

        # Переносим индекс на сетку эталонной маски
        target_index = reproject_index(
            index_image,
            metadata,
            reference_metadata
        )

        # Классифицируем на новой сетке
        binary_mask = apply_manual_threshold(
            target_index,
            threshold,
            direction
        )

        valid_mask = evaluation_mask

        # Рассчитываем площадь воды
        area_metrics = calculate_water_area(
            binary_mask,
            valid_mask,
            reference_metadata["transform"]
        )

        metrics = {
            "index_name": selected_index,
            "method": selected_method,
            "threshold": threshold,
            **area_metrics
        }

    else:
        raise ValueError("Неизвестный метод классификации.")

    return {
        "mask": binary_mask,
        "valid_mask": valid_mask,
        "metrics": metrics,
        "optimization_results": optimization_results
    }


def render_classification_results():
    """Отображает результаты классификации."""

    if st.session_state.classification_mask is None:
        return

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

    st.write(f"**Индекс:** {result['index_name']}")

    st.write(f"**Метод:** {result['method']}")

    st.write(f"**Порог:** {result['threshold']:.6f}")

    render_optimization_results()

    st.subheader("Бинарная маска")

    figure = plot_mask(
        st.session_state.classification_mask,
        st.session_state.classification_valid_mask
    )

    st.pyplot(figure)

    plt.close(figure)


def render_optimization_results():
    """Отображает таблицу результатов оптимизации порога."""

    results_df = st.session_state.optimization_results

    if results_df is None:
        return

    st.subheader("Результаты оптимизации порога")

    best_f1 = results_df["f1_score"].max()

    st.metric(
        "Максимальный F1-score",
        f"{best_f1:.4f}"
    )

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