import streamlit as st
import matplotlib.pyplot as plt

from core.experiment import (
    run_comparative_experiment,
    create_comparison_masks
)

from core.visualization import (
    plot_f1_comparison,
    plot_iou_comparison,
    plot_all_comparison_masks,
    save_figure_to_png
)

from utils.raster_utils import load_reference_mask


def render_experiment_section():
    """Отображает раздел сравнительного эксперимента."""

    if st.session_state.indices is None:
        return

    st.divider()

    st.header("6. Сравнительный эксперимент")

    st.write(
        "Сравнение шести спектральных индексов по двум методам "
        "определения порога: методу Отсу и оптимизации по F1-score."
    )

    st.info(
        "Загрузите эталонную бинарную маску водных объектов. "
        "Все индексы будут оцениваться на общей области "
        "валидных пикселей."
    )

    reference_file = st.file_uploader(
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

            if reference_file is None:
                raise ValueError("Сначала загрузите эталонную маску.")

            with st.spinner(
                "Выполняется сравнение спектральных индексов..."
            ):

                execute_experiment(reference_file)

            st.success(
                "Сравнительный эксперимент успешно завершён!"
            )

        except Exception as error:

            st.error(
                f"Ошибка сравнительного эксперимента: {error}"
            )

    render_experiment_results()


def execute_experiment(reference_file):
    """Выполняет сравнительный эксперимент и сохраняет результаты."""

    reference_mask, reference_metadata = (
        load_reference_mask(reference_file)
    )

    indices = st.session_state.indices
    source_metadata = st.session_state.metadata

    # Сначала выполняем сравнительный эксперимент
    comparison_df, detailed_results = run_comparative_experiment(
        indices=indices,
        reference_mask=reference_mask,
        source_metadata=source_metadata,
        reference_metadata=reference_metadata
    )

    # Создаём бинарные маски для визуального сравнения
    comparison_masks = create_comparison_masks(
        indices=indices,
        comparison_df=comparison_df,
        reference_mask=reference_mask,
        source_metadata=source_metadata,
        reference_metadata=reference_metadata
    )

    # Сохраняем результаты
    st.session_state.comparison_results = comparison_df

    st.session_state.comparison_details = detailed_results

    st.session_state.comparison_masks = comparison_masks

    st.session_state.comparison_reference_mask = (
        reference_mask.copy()
    )


def render_experiment_results():
    """Отображает результаты сравнительного эксперимента."""

    comparison_df = st.session_state.comparison_results

    if comparison_df is None:
        return

    st.subheader("Итоговая таблица результатов")

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    render_metric_chart(
        comparison_df,
        plot_f1_comparison,
        "Сравнение F1-score",
        "f1_score_comparison.png",
        "download_f1_chart",
        "Скачать график F1-score (PNG)"
    )

    render_metric_chart(
        comparison_df,
        plot_iou_comparison,
        "Сравнение IoU",
        "iou_comparison.png",
        "download_iou_chart",
        "Скачать график IoU (PNG)"
    )

    render_best_results(comparison_df)

    render_comparison_masks()


def render_metric_chart(
    comparison_df,
    plot_function,
    title,
    filename,
    button_key,
    button_label
):
    """Строит и отображает график метрики с возможностью скачивания."""

    st.subheader(title)

    figure = plot_function(comparison_df)

    try:

        st.pyplot(figure)

        png_data = save_figure_to_png(
            figure,
            dpi=300
        )

        st.download_button(
            label=button_label,
            data=png_data,
            file_name=filename,
            mime="image/png",
            key=button_key
        )

    finally:
        plt.close(figure)


def render_best_results(comparison_df):
    """Отображает лучшие результаты по каждому индексу."""

    st.subheader("Лучшие результаты по F1-score")

    best_results = (
        comparison_df
        .sort_values("f1_score", ascending=False)
        .drop_duplicates("index_name")
        .reset_index(drop=True)
    )

    columns = [
        "index_name",
        "classification_method",
        "threshold",
        "f1_score",
        "IoU"
    ]

    st.dataframe(
        best_results[columns],
        use_container_width=True,
        hide_index=True
    )


def render_comparison_masks():
    """Отображает и позволяет скачать сравнение бинарных масок."""

    masks = st.session_state.comparison_masks

    reference_mask = st.session_state.comparison_reference_mask

    if masks is None or reference_mask is None:
        return

    st.divider()

    st.subheader("Визуальное сравнение масок")

    figure = plot_all_comparison_masks(
        masks=masks,
        reference_mask=reference_mask
    )

    try:

        st.pyplot(
            figure,
            use_container_width=True
        )

        png_data = save_figure_to_png(
            figure,
            dpi=300
        )

        st.download_button(
            label="Скачать изображение PNG",
            data=png_data,
            file_name="water_masks_comparison.png",
            mime="image/png",
            key="download_comparison_masks"
        )

    finally:
        plt.close(figure)