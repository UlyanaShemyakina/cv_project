
import streamlit as st

from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import pillow_avif


PROJECT_DIR = Path(__file__).parent.parent

MODEL_PATH = Path("runs/detect/runs/detect/aerial_photography-4/weights/best.pt")


# Загрузка модели
@st.cache_resource
def load_model(model_path):
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Файл модели не найден: {model_path}"
        )

    return YOLO(model_path)


# Предсказание
def predict_image(image, model):
    results = model.predict(
        image,
        conf=0.25,
        verbose=False
    )

    return results


# Страница детекции кораблей
def ships_page():

    st.title("🚢 Детекция кораблей")

    st.subheader("Загрузка изображений")

    uploaded_files = st.file_uploader(
        "Выберите одну или несколько фотографий",
        type=["jpg", "jpeg", "png", "webp", "avif"],
        accept_multiple_files=True
    )

    model = load_model(str(MODEL_PATH))

    if st.button("Обнаружить объекты"):

        if not uploaded_files:
            st.warning("Сначала загрузите фотографии.")

        else:
            for uploaded_file in uploaded_files:

                try:
                    image = Image.open(
                        uploaded_file
                    ).convert("RGB")

                    results = predict_image(
                        image,
                        model
                    )

                    st.divider()

                    st.write(f"**{uploaded_file.name}**")

                    st.image(
                        results[0].plot()[:, :, ::-1],
                        caption="Результат детекции",
                        width="stretch"
                    )

                    if len(results[0].boxes) == 0:
                        st.info("Корабли не обнаружены.")

                except Exception as error:
                    st.error(
                        f"Ошибка обработки {uploaded_file.name}: {error}"
                    )


ships_page()
