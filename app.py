import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Загрузка сохраненных файлов
def load_data():
    # Сама обученная модель
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    # Scaler, чтобы масштабировать числа так же, как при обучении
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    # Список колонок, на которых училась модель, чтобы порядок столбцов при предсказании совпадал с порядком при обучении
    with open('columns.pkl', 'rb') as f:
        columns = pickle.load(f)
        
    return model, scaler, columns

# Вызываем функцию загрузки
model, scaler, model_columns = load_data()


# Функция для боковой панели
def sidebar_input_features():
    st.sidebar.header('Параметры человека')
    
    # Словари для перевода (пользователь - русские ключи, модель - английские значения) 
    trans_sex = {"Мужской": "Male",
                "Женский": "Female"}
    
    trans_workclass = {"Частная компания": "Private",
                    "Самозанятый (не инк.)": "Self-emp-not-inc",
                    "Самозанятый (инк.)": "Self-emp-inc",
                    "Гос. служба (федеральная)": "Federal-gov",
                    "Гос. служба (региональная)": "Local-gov",
                    "Гос. служба (штат)": "State-gov",
                    "Без оплаты": "Without-pay"}
    
    trans_education = {
        "Бакалавр": "Bachelors", "Магистр": "Masters", "Доктор наук": "Doctorate",
        "Колледж (неоконч.)": "Some-college", "Выпускник школы": "HS-grad",
        "Проф. школа": "Prof-school", "Ассоциированная степень (проф)": "Assoc-voc",
        "Ассоциированная степень (ак)": "Assoc-acdm",
        "11 классов": "11th", "10 классов": "10th", "9 классов": "9th",
        "7-8 классов": "7th-8th", "12 классов": "12th", 
        "5-6 классов": "5th-6th", "1-4 класса": "1st-4th", "Дошкольное": "Preschool"}
    
    trans_education_num = {
        "Бакалавр": 13, "Магистр": 14, "Доктор наук": 16,
        "Колледж (неоконч.)": 10, "Выпускник школы": 9,
        "Проф. школа": 15, "Ассоциированная степень (проф)": 11,
        "Ассоциированная степень (ак)": 12,
        "11 классов": 7, "10 классов": 6, "9 классов": 5,
        "7-8 классов": 4, "12 классов": 8, 
        "5-6 классов": 3, "1-4 класса": 2, "Дошкольное": 1}
    
    trans_marital = {
        "Женат/Замужем": "Married-civ-spouse",
        "Никогда не был(а)": "Never-married",
        "Разведен(а)": "Divorced",
        "Вдовец/Вдова": "Widowed",
        "Раздельное проживание": "Separated",
        "Супруг живет отдельно": "Married-spouse-absent",
        "Супруг военный": "Married-AF-spouse"}


    trans_occupation = {
        "Профильный специалист": "Prof-specialty",
        "Ремонт и ремесло": "Craft-repair",
        "Управленец / Менеджер": "Exec-managerial",
        "Административный персонал": "Adm-clerical",
        "Продажи": "Sales",
        "Сфера услуг": "Other-service",
        "Оператор станков / Инспектор": "Machine-op-inspct",
        "Транспорт / Перевозки": "Transport-moving",
        "Уборщик / Грузчик": "Handlers-cleaners",
        "Фермер / Рыбак": "Farming-fishing",
        "Техническая поддержка": "Tech-support",
        "Службы безопасности": "Protective-serv",
        "Домашний персонал": "Priv-house-serv",
        "Военнослужащий": "Armed-Forces"}

    trans_relationship = {
        "Муж": "Husband",
        "Жена": "Wife",
        "Есть ребенок": "Own-child",
        "Нет семьи": "Not-in-family",
        "Не в браке": "Unmarried",
        "Другой родственник": "Other-relative"}

    trans_race = {
        "Белый": "White",
        "Черный": "Black",
        "Азиат / Острова Тихого океана": "Asian-Pac-Islander",
        "Коренной американец / Эскимос": "Amer-Indian-Eskimo",
        "Другая": "Other"}
    
    # Элементы управления
    
    age = st.sidebar.slider("Возраст", 17, 90, 30)
        
    # Используем ключи словарей (русские названия) для списков
    sex_ru = st.sidebar.selectbox("Пол", list(trans_sex.keys()))
    workclass_ru = st.sidebar.selectbox("Тип работы", list(trans_workclass.keys()))
    education_ru = st.sidebar.selectbox("Образование", list(trans_education.keys()))
    marital_ru = st.sidebar.selectbox("Семейное положение", list(trans_marital.keys()))
    occupation_ru = st.sidebar.selectbox("Профессия", list(trans_occupation.keys()))
    relationship_ru = st.sidebar.selectbox("Роль в семье", list(trans_relationship.keys()))
    race_ru = st.sidebar.selectbox("Раса", list(trans_race.keys()))
    
    hours_per_week = st.sidebar.slider("Часов работы в неделю", 1, 99, 40)
    capital_gain = st.sidebar.number_input("Прирост капитала ($)", 0, 100000, 0)
    capital_loss = st.sidebar.number_input("Потеря капитала ($)", 0, 100000, 0)

    # Сборка датафрейма (переводим выбор пользователя обратно на английский язык датасета)
    data = {
        'age': age,
        'workclass': trans_workclass[workclass_ru],
        'fnlwgt': 189154, # Среднее значение
        'education': trans_education[education_ru],
        'education-num': trans_education_num[education_ru],
        'marital-status': trans_marital[marital_ru],
        'occupation': trans_occupation[occupation_ru], # Перевод
        'relationship': trans_relationship[relationship_ru], # Перевод
        'race': trans_race[race_ru], # Перевод
        'sex': trans_sex[sex_ru],
        'capital-gain': capital_gain,
        'capital-loss': capital_loss,
        'hours-per-week': hours_per_week}
    
    return pd.DataFrame(data, index=[0])
    

# Функция обработки
def preprocess_input(df_input, scaler, model_columns):
    #кодирование
    df_encoded = pd.get_dummies(df_input)
    
    #выравнивание колонок (шаблон как у модели)
    df_final = pd.DataFrame(0, index=[0], columns=model_columns)
    
    #пересечение колонок
    common_cols = list(set(df_encoded.columns) & set(model_columns))
    df_final[common_cols] = df_encoded[common_cols]
    
    #масштабирование
    numeric_features = ['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']
    df_final[numeric_features] = scaler.transform(df_final[numeric_features])
    
    return df_final


# Функция вывода данных пользователя
def write_user_data(df):
    st.write("### 📝 Ваши данные")
    # Показываем таблицу, но делаем её красивой (только важные колонки)
    st.dataframe(df)


# Функция предсказания и вывода
def write_prediction(prediction, prediction_proba):
    st.write("---")
    st.write("### 🌸 Результат предсказания")
    
    col1, col2 = st.columns(2) # Делим экран на две колонки
    
    with col1:
        if prediction == 1:
            st.success("Доход **БОЛЬШЕ** $50k")
            st.video("happykitten.mov", autoplay=True, muted=True)        
        else:
            st.warning("Доход **МЕНЬШЕ** $50k")
            st.video("sadkitten.MP4", autoplay=True, muted=True)            
    with col2:
        st.write("Вероятность высокого дохода:")
        # HTML для красивого шрифта
        st.markdown(f"""
            <div style="
                font-size: 80px; 
                font-weight: 90;  
                font-family: 'Montserrat', sans-serif; 
                margin-top: -10px;        
                margin-bottom: 10px; 
            ">
                {prediction_proba:.1%}
            </div>
        """, unsafe_allow_html=True)
        # прогресс-бар
        st.progress(prediction_proba)


# Главная функция
def process_main_page():
    # Настройка страницы
    st.set_page_config(
        layout="wide",
        page_title="Salary AI",
        page_icon="💲")
    
    page_bg_img = """
    <style>
    /* Изменяем цвет боковой панели */
    [data-testid="stSidebar"] {
        background-color: #fff0f5;
    }
    </style>
    """
    st.markdown(page_bg_img, unsafe_allow_html=True)

    st.title("💲 Предсказание дохода")
    st.write("Это приложение использует ML-модель для оценки заработка на основе данных переписи населения.")
    
    # Загрузка модели
    model, scaler, model_columns = load_data()
    
    # Получение ввода от пользователя (сайдбар)
    user_input_df = sidebar_input_features()
    
    # Показ введенных данных
    write_user_data(user_input_df)
    
    # Кнопка предсказания
    if st.button("Рассчитать вероятность"):
        # Обработка
        preprocessed_df = preprocess_input(user_input_df, scaler, model_columns)
        
        # Предсказание
        prediction = model.predict(preprocessed_df)[0]
        proba = model.predict_proba(preprocessed_df)[0][1]
        
        # Вывод
        write_prediction(prediction, proba)


if __name__ == "__main__":
    process_main_page()