
import streamlit as st

st.set_page_config(
    page_title="Computer Vision Project",
    page_icon="👁️",
    layout="wide"
)

# Страница детекции опухолей мозга
brain = st.Page(
    "pages/1_Опухоли_мозга.py",
    title="Опухоли мозга",
    icon="🧠",
    default=True
)

# Страница детекции ветрогенераторов
turbines = st.Page(
    "pages/2_Ветрогенераторы.py",
    title="Ветряки",
    icon="🌬️"
)

# Страница детекции кораблей
ships = st.Page(
    "pages/3_Обнаружение_кораблей.py",
    title="Обнаружение кораблей",
    icon="🚢"
)

# Страница очистки документов от шумов
documents = st.Page(
    "pages/4_Очистка_от_шумов.py",
    title="Очистка от шумов",
    icon="📄"
)

# Навигация слева
pg = st.navigation(
    [brain, turbines, ships, documents],
    position="sidebar"
)

pg.run()
