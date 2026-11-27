
# import streamlit as st

# from ultralytics import YOLO
# from PIL import Image
# from pathlib import Path
# import pillow_avif


# PROJECT_DIR = Path(__file__).parent.parent

# MODEL_PATH = (
#     PROJECT_DIR
#     / "runs"
#     / "detect"
#     / "runs"
#     / "detect"
#     / "wind_turbines-3"
#     / "weights"
#     / "best.pt"
# )


# # Загрузка модели
# @st.cache_resource
# def load_model(model_path):
#     if not Path(model_path).exists():
#         raise FileNotFoundError(
#             f"Файл модели не найден: {model_path}"
#         )

#     return YOLO(model_path)


# # Предсказание
# def predict_image(image, model):
#     results = model.predict(
#         image,
#         conf=0.25,
#         verbose=False
#     )

#     return results


# # Страница детекции ветрогенераторов
# def wind_turbines_page():

#     st.title("🌬️ Детекция ветрогенераторов")

#     # st.write(
#     #     "Загрузите одну или несколько фотографий "
#     #     "для обнаружения ветрогенераторов."
#     # )

#     model = load_model(str(MODEL_PATH))

#     st.subheader("Загрузка изображений")

#     uploaded_files = st.file_uploader(
#         "Выберите одну или несколько фотографий",
#         type=["jpg", "jpeg", "png", "webp", "avif"],
#         accept_multiple_files=True
#     )

#     if st.button("Обнаружить объекты"):

#         if not uploaded_files:
#             st.warning("Сначала загрузите фотографии.")

#         else:
#             for uploaded_file in uploaded_files:

#                 try:
#                     image = Image.open(
#                         uploaded_file
#                     ).convert("RGB")

#                     results = predict_image(
#                         image,
#                         model
#                     )

#                     st.divider()

#                     st.write(f"**{uploaded_file.name}**")

#                     st.image(
#                         results[0].plot()[:, :, ::-1],
#                         caption="Результат детекции",
#                         width="stretch"
#                     )

#                     if len(results[0].boxes) == 0:
#                         st.info("Объекты не обнаружены.")

#                     # if len(results[0].boxes) == 0:
#                     #     st.info("Объекты не обнаружены.")

#                     # else:
#                     #     for box in results[0].boxes:

#                     #         class_id = int(box.cls[0])
#                     #         confidence = float(box.conf[0])

#                     #         st.write(
#                     #             f"Класс: {model.names[class_id]} | "
#                     #             f"Уверенность: {confidence:.2%}"
#                     #         )

#                 except Exception as error:
#                     st.error(
#                         f"Ошибка обработки {uploaded_file.name}: {error}"
#                     )


# wind_turbines_page()











import streamlit as st

from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import pillow_avif


PROJECT_DIR = Path(__file__).parent.parent

MODEL_PATH = (
    PROJECT_DIR
    / "runs"
    / "detect"
    / "runs"
    / "detect"
    / "wind_turbines-3"
    / "weights"
    / "best.pt"
)


# Загрузка модели
@st.cache_resource
def load_model(model_path):
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Файл модели не найден: {model_path}"
        )

    return YOLO(model_path)


# Предсказание
def predict_image(image, model, confidence):
    results = model.predict(
        image,
        conf=confidence,
        verbose=False
    )

    return results


# Страница детекции ветрогенераторов
def wind_turbines_page():

    st.title("🌬️ Детекция ветрогенераторов")

    model = load_model(str(MODEL_PATH))

    st.subheader("Загрузка изображений")

    uploaded_files = st.file_uploader(
        "Выберите одну или несколько фотографий",
        type=["jpg", "jpeg", "png", "webp", "avif"],
        accept_multiple_files=True
    )

    # Настройка Confidence
    confidence = st.slider(
        "Confidence (уверенность модели)",
        min_value=0.0,
        max_value=1.0,
        value=0.25,
        step=0.05
    )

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
                        model,
                        confidence
                    )

                    st.divider()

                    st.write(f"**{uploaded_file.name}**")

                    st.image(
                        results[0].plot()[:, :, ::-1],
                        caption="Результат детекции",
                        width="stretch"
                    )

                    if len(results[0].boxes) == 0:
                        st.info("Объекты не обнаружены.")

                except Exception as error:
                    st.error(
                        f"Ошибка обработки {uploaded_file.name}: {error}"
                    )


wind_turbines_page()
