import streamlit as st

from core.data_loader import REQUIRED_BANDS, load_bands

from ui.state import reset_analysis


def render_data_section():
    """Отображает раздел загрузки спутниковых данных."""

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

                    reset_analysis()

                st.success("Все каналы успешно загружены!")

            except Exception as error:

                st.error(f"Ошибка при загрузке данных: {error}")

    else:

        st.info("Загрузите все шесть каналов, чтобы продолжить.")

    render_data_information()


def render_data_information():
    """Отображает информацию о загруженных данных."""

    if st.session_state.bands is None:
        return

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

    st.write("**Система координат (CRS):**", metadata["crs"])

    st.write(
        "**Пространственное разрешение:**",
        metadata["resolution"]
    )

    with st.expander("Загруженные каналы"):

        for band_name, band in bands.items():
            st.write(f"- {band_name}: {band.shape}")