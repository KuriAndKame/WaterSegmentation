import streamlit as st
import numpy as np

from core.indices import calculate_all_indices


def render_indices_section():
    """Отображает раздел расчёта спектральных индексов."""

    if st.session_state.bands is None:
        return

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
                    st.session_state.bands
                )

                reset_index_dependent_results()

            st.success("Все спектральные индексы рассчитаны!")

        except Exception as error:

            st.error(f"Ошибка при расчёте индексов: {error}")

    if st.session_state.indices is not None:
        render_indices_statistics()


def reset_index_dependent_results():
    """Сбрасывает результаты, зависящие от спектральных индексов."""

    from ui.state import reset_classification, reset_experiment

    reset_classification()
    reset_experiment()


def render_indices_statistics():
    """Отображает статистику рассчитанных индексов."""

    st.subheader("Статистика индексов")

    indices = st.session_state.indices
    valid_mask = st.session_state.metadata["valid_mask"]

    for index_name, index_data in indices.items():

        valid_values = index_data[
            valid_mask & np.isfinite(index_data)
        ]

        if valid_values.size == 0:
            continue

        st.markdown(f"**{index_name}**")

        col1, col2, col3 = st.columns(3)

        col1.metric("Минимум", f"{valid_values.min():.4f}")

        col2.metric("Максимум", f"{valid_values.max():.4f}")

        col3.metric("Среднее", f"{valid_values.mean():.4f}")