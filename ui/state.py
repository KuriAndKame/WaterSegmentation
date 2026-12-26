import streamlit as st


STATE_DEFAULTS = {
    "bands": None,
    "metadata": None,
    "indices": None,

    "classification_mask": None,
    "classification_metrics": None,
    "classification_valid_mask": None,
    "optimization_results": None,

    "comparison_results": None,
    "comparison_masks": None,
    "comparison_reference_mask": None,
    "comparison_details": None,
}


def initialize_state():
    """Инициализирует Session State приложения."""

    for key, default_value in STATE_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default_value


def reset_classification():
    """Сбрасывает результаты классификации."""

    st.session_state.classification_mask = None
    st.session_state.classification_metrics = None
    st.session_state.classification_valid_mask = None
    st.session_state.optimization_results = None


def reset_experiment():
    """Сбрасывает результаты сравнительного эксперимента."""

    st.session_state.comparison_results = None
    st.session_state.comparison_masks = None
    st.session_state.comparison_reference_mask = None
    st.session_state.comparison_details = None


def reset_analysis():
    """Сбрасывает результаты анализа после загрузки новых данных."""

    st.session_state.indices = None

    reset_classification()
    reset_experiment()
