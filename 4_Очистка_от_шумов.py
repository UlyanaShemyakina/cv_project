
import streamlit as st
import numpy as np
import torch
import torch.nn as nn

from PIL import Image, ImageOps
from pathlib import Path
from io import BytesIO
import hashlib


st.set_page_config(layout="wide")
st.title("📄 Очистка документов от шумов")

st.write(
    "Загрузите фотографию документа. "
    "Наша нейросеть удалит шумы и восстановит изображение."
)


# Пути и настройки
PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "document_autoencoder.pth"

IMAGE_SIZE = (320, 256)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Архитектура обученного автоэнкодера
class ConvAutoencoder(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.Dropout(),
            nn.ReLU()
        )

        self.pool = nn.MaxPool2d(
            2, 2,
            return_indices=True,
            ceil_mode=True
        )

        # Decoder
        self.unpool = nn.MaxUnpool2d(2, 2)

        self.conv1_t = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.conv2_t = nn.Sequential(
            nn.ConvTranspose2d(32, 1, kernel_size=3),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

    def encode(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x, indices = self.pool(x)

        return x, indices

    def decode(self, x, indices):
        x = self.unpool(x, indices)
        x = self.conv1_t(x)
        x = self.conv2_t(x)

        return x

    def forward(self, x):
        latent, indices = self.encode(x)
        output = self.decode(latent, indices)

        return output


# Загружаем модель
@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Файл модели не найден: {MODEL_PATH}"
        )

    model = ConvAutoencoder().to(device)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    return model


# Функция очистки изображения
def denoise_image(image, model):

    original_size = image.size

    # Переводим изображение в оттенки серого
    image = image.convert("L")

    # Изменяем размер под модель
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    image_tensor = torch.from_numpy(
        image_array
    ).unsqueeze(0).unsqueeze(0).to(device)

    # Получаем очищенное изображение
    with torch.inference_mode():
        output = model(image_tensor)

    output = output.squeeze().cpu().numpy()

    output = (output * 255).clip(0, 255).astype(np.uint8)

    result = Image.fromarray(output)

    # Возвращаем первоначальный размер
    result = result.resize(original_size)

    return result


# Загрузка изображения
uploaded_file = st.file_uploader(
    "Загрузите фотографию документа",
    type=["jpg", "jpeg", "png", "webp", "avif"]
)


if uploaded_file is not None:

    # Читаем загруженное изображение
    image_bytes = uploaded_file.getvalue()

    image = Image.open(
        BytesIO(image_bytes)
    )

    image = ImageOps.exif_transpose(image).convert("RGB")

    # Определяем, загружено ли новое изображение
    upload_signature = hashlib.sha256(image_bytes).hexdigest()

    if st.session_state.get("upload_signature") != upload_signature:

        st.session_state["upload_signature"] = upload_signature
        st.session_state.pop("result_bytes", None)

    # Две колонки для сравнения
    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.subheader("Оригинал")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        st.subheader("Очищенное изображение")

        if "result_bytes" in st.session_state:

            result_image = Image.open(
                BytesIO(st.session_state["result_bytes"])
            )

            st.image(
                result_image,
                use_container_width=True
            )

            st.download_button(
                label="Скачать очищенный документ",
                data=st.session_state["result_bytes"],
                file_name=f"cleaned_{Path(uploaded_file.name).stem}.png",
                mime="image/png"
            )

        else:

            st.info(
                "Здесь появится очищенное изображение "
                "после нажатия кнопки."
            )

    # Кнопка очистки
    if st.button(
        "✨ Очистить изображение",
        type="primary",
        use_container_width=True
    ):

        try:
            with st.spinner("Очищаем документ..."):

                model = load_model()

                result = denoise_image(image, model)

                # Сохраняем результат в памяти Streamlit
                buffer = BytesIO()
                result.save(buffer, format="PNG")

                st.session_state["result_bytes"] = buffer.getvalue()

            st.rerun()

        except Exception as error:

            st.error(f"Ошибка обработки: {error}")

else:

    st.info("Сначала загрузите фотографию документа.")




















# import streamlit as st
# import numpy as np
# import torch
# import torch.nn as nn

# from PIL import Image, ImageOps
# from pathlib import Path
# from io import BytesIO


# st.set_page_config(layout="wide")
# st.title("📄 Очистка документов от шумов")

# # Пути и настройки
# PROJECT_DIR = Path(__file__).resolve().parent.parent

# # Здесь должно быть имя файла с весами нашей ConvAutoencoder
# MODEL_PATH = PROJECT_DIR / "document_autoencoder.pth"

# IMAGE_SIZE = (320, 256)

# device = torch.device(
#     "cuda" if torch.cuda.is_available() else "cpu"
# )


# # Архитектура обученной модели
# class ConvAutoencoder(nn.Module):

#     def __init__(self):
#         super().__init__()

#         # Encoder
#         self.conv1 = nn.Sequential(
#             nn.Conv2d(1, 32, kernel_size=3),
#             nn.BatchNorm2d(32),
#             nn.ReLU()
#         )

#         self.conv2 = nn.Sequential(
#             nn.Conv2d(32, 64, kernel_size=3),
#             nn.BatchNorm2d(64),
#             nn.Dropout(),
#             nn.ReLU()
#         )

#         self.pool = nn.MaxPool2d(
#             2, 2,
#             return_indices=True,
#             ceil_mode=True
#         )

#         # Decoder
#         self.unpool = nn.MaxUnpool2d(2, 2)

#         self.conv1_t = nn.Sequential(
#             nn.ConvTranspose2d(64, 32, kernel_size=3),
#             nn.BatchNorm2d(32),
#             nn.ReLU()
#         )

#         self.conv2_t = nn.Sequential(
#             nn.ConvTranspose2d(32, 1, kernel_size=3),
#             nn.BatchNorm2d(1),
#             nn.Sigmoid()
#         )

#     def encode(self, x):
#         x = self.conv1(x)
#         x = self.conv2(x)
#         x, indices = self.pool(x)

#         return x, indices

#     def decode(self, x, indices):
#         x = self.unpool(x, indices)
#         x = self.conv1_t(x)
#         x = self.conv2_t(x)

#         return x

#     def forward(self, x):
#         latent, indices = self.encode(x)
#         output = self.decode(latent, indices)

#         return output


# # Загружаем обученную модель
# @st.cache_resource
# def load_model():

#     if not MODEL_PATH.exists():
#         raise FileNotFoundError(
#             f"Файл модели не найден: {MODEL_PATH}"
#         )

#     model = ConvAutoencoder().to(device)

#     model.load_state_dict(
#         torch.load(
#             MODEL_PATH,
#             map_location=device,
#             weights_only=True
#         )
#     )

#     model.eval()

#     return model


# # Функция очистки документа
# def denoise_image(image, model):

#     image = ImageOps.exif_transpose(image)

#     original_size = image.size

#     image = image.convert("L")
#     image = image.resize(IMAGE_SIZE)

#     image_array = np.array(
#         image,
#         dtype=np.float32
#     ) / 255.0

#     image_tensor = torch.from_numpy(
#         image_array
#     ).unsqueeze(0).unsqueeze(0).to(device)

#     with torch.inference_mode():
#         output = model(image_tensor)

#     output = output.squeeze().cpu().numpy()

#     output = (output * 255).clip(0, 255).astype(np.uint8)

#     result = Image.fromarray(output)

#     result = result.resize(original_size)

#     return result


# # Интерфейс приложения
# st.write(
#     "Загрузите фотографию документа, "
#     "чтобы получить его очищенную версию."
# )

# uploaded_files = st.file_uploader(
#     "Выберите документы",
#     type=["jpg", "jpeg", "png", "webp"],
#     accept_multiple_files=True
# )

# if st.button("Очистить документы"):

#     if not uploaded_files:
#         st.warning("Сначала загрузите документы.")

#     else:
#         try:
#             model = load_model()

#             for i, uploaded_file in enumerate(uploaded_files):

#                 image = Image.open(uploaded_file)

#                 result = denoise_image(image, model)

#                 st.divider()
#                 st.subheader(uploaded_file.name)

#                 # Показываем только очищенный документ
#                 st.image(
#                     result,
#                     caption="Очищенный документ",
#                     use_container_width=True
#                 )

#                 # Скачивание результата
#                 buffer = BytesIO()
#                 result.save(buffer, format="PNG")

#                 st.download_button(
#                     label="Скачать очищенный документ",
#                     data=buffer.getvalue(),
#                     file_name=(
#                         f"cleaned_{Path(uploaded_file.name).stem}.png"
#                     ),
#                     mime="image/png",
#                     key=f"download_{i}"
#                 )

#         except Exception as error:
#             st.error(f"Ошибка обработки: {error}")
