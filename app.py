import streamlit as st

from ui.state import initialize_state

from ui.data_section import render_data_section
from ui.indices_section import render_indices_section
from ui.visualization_section import render_visualization_section
from ui.classification_section import render_classification_section
from ui.experiment_section import render_experiment_section


def main():
    """Главная функция приложения."""

    # Настройка приложения
    st.set_page_config(
        page_title="WaterBody Analyzer",
        page_icon="🌊",
        layout="wide"
    )

    # Инициализация состояния
    initialize_state()

    # Заголовок
    st.title("🌊 WaterBody Analyzer")

    st.caption(
        "Анализ водных объектов по мультиспектральным спутниковым данным"
    )

    st.divider()

    # 1. Загрузка данных
    render_data_section()

    if st.session_state.bands is None:
        return

    # 2. Расчёт спектральных индексов
    render_indices_section()

    if st.session_state.indices is None:
        return

    # 3. Визуализация
    render_visualization_section()

    # 4. Классификация
    render_classification_section()

    # 5. Сравнительный эксперимент
    render_experiment_section()


if __name__ == "__main__":
    main()
