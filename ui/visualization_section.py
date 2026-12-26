import streamlit as st
import matplotlib.pyplot as plt

from core.visualization import plot_rgb, plot_index


def render_visualization_section():
    """Отображает визуализацию спутниковых данных."""

    if st.session_state.bands is None:
        return

    st.divider()

    st.header("3. Визуализация спутниковых данных")

    if st.session_state.indices is None:

        st.info("Сначала рассчитайте спектральные индексы.")
        return

    bands = st.session_state.bands
    indices = st.session_state.indices
    valid_mask = st.session_state.metadata["valid_mask"]

    tab_rgb, tab_indices = st.tabs(
        [
            "RGB-композиция",
            "Спектральные индексы"
        ]
    )

    with tab_rgb:

        st.subheader("Естественная цветовая композиция")

        figure = plot_rgb(bands, valid_mask)

        st.pyplot(figure)

        st.caption(
            "RGB: красный — B4, зелёный — B3, синий — B2."
        )

        plt.close(figure)

    with tab_indices:

        selected_index = st.selectbox(
            "Выберите спектральный индекс",
            options=list(indices.keys()),
            key="visualization_index"
        )

        figure = plot_index(
            indices[selected_index],
            selected_index,
            valid_mask
        )

        st.pyplot(figure)

        plt.close(figure)