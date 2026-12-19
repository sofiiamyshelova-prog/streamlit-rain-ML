import streamlit as st
import pandas as pd
import numpy as np
import joblib

NAN_LABEL = 'NaN (невідомо)'

def select_with_nan(label, options):
    options = [v for v in options if pd.notna(v)]
    choice = st.selectbox(label, [NAN_LABEL] + options, index=0)
    return np.nan if choice == NAN_LABEL else choice


# Завантаження всіх об'єктів із файлу
aussie_rain = joblib.load('aussie_rain_logistic.joblib')

model = aussie_rain['model']
imputer = aussie_rain['imputer']
scaler = aussie_rain['scaler']
encoder = aussie_rain['encoder']
input_cols = aussie_rain['input_cols']
target_col = aussie_rain['target_col']
numeric_cols = aussie_rain['numeric_cols']
categorical_cols = aussie_rain['categorical_cols']
encoded_cols = aussie_rain['encoded_cols']

# Завантаження даних для отримання можливих значень
data = pd.read_csv('weatherAUS.csv')  # Замість цього шляху вкажіть правильний шлях до вашого набору даних

# Отримання унікальних значень для категоріальних змінних
locations = data['Location'].unique()
wind_gust_dirs = data['WindGustDir'].unique()
wind_dirs_9am = data['WindDir9am'].unique()
wind_dirs_3pm = data['WindDir3pm'].unique()
rain_today_options = data['RainToday'].unique()

# Функція для прогнозування
def predict_input(single_input):
    input_df = pd.DataFrame([single_input])
    
    # Застосування препроцесингу
    input_df[numeric_cols] = imputer.transform(input_df[numeric_cols])
    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])
    input_df[encoded_cols] = encoder.transform(input_df[categorical_cols])
    
    X_input = input_df[numeric_cols + list(encoded_cols)]
    
    pred = model.predict(X_input)[0]
    prob = model.predict_proba(X_input)[0][list(model.classes_).index(pred)]
    
    return pred, prob

# Заголовок застосунку
st.title('Чи буде дощ завтра?')
st.markdown('Введіть погодні показники за сьогодні та модель машинного навчання визначить, чи буде дощ завтра')


col1, col2, col3 = st.columns(3)

# Введення характеристик
with col1:
    date = st.date_input('Дата')
    rain_today = select_with_nan('Чи був дощ сьогодні?', rain_today_options)
    location = select_with_nan('Локація (Австралія)', locations)
    min_temp = st.number_input('Мінімальна температура (°C)', value=None, placeholder='Введіть число')
    max_temp = st.number_input('Максимальна температура (°C)', value=None, placeholder='Введіть число')
    rainfall = st.number_input('Кількість опадів (мм)', value=None, placeholder='Введіть число')
    evaporation = st.number_input('Випаровування (мм)', value=None, placeholder='Введіть число')

with col2:
    humidity_9am = st.number_input('Вологість о 9:00 (%)', value=None, placeholder='Введіть число')
    humidity_3pm = st.number_input('Вологість о 15:00 (%)',value=None, placeholder='Введіть число')
    pressure_9am = st.number_input('Тиск о 9:00 (гПа)', value=None, placeholder='Введіть число')
    pressure_3pm = st.number_input('Тиск о 15:00 (гПа)', value=None, placeholder='Введіть число')
    cloud_9am = st.number_input('Хмарність о 9:00 (октави)', value=None, placeholder='Введіть число')
    cloud_3pm = st.number_input('Хмарність о 15:00 (октави)', value=None, placeholder='Введіть число')
    temp_9am = st.number_input('Температура о 9:00 (°C)', value=None, placeholder='Введіть число')
    temp_3pm = st.number_input('Температура о 15:00 (°C)', value=None, placeholder='Введіть число')

with col3:
    sunshine = st.number_input('Сонячне світло (години)', float(data['Sunshine'].min()), value=None, placeholder='Введіть число')
    wind_gust_dir = select_with_nan('Напрям вітру при поривах', wind_gust_dirs)
    wind_gust_speed = st.number_input('Швидкість пориву вітру (км/год)', value=None, placeholder='Введіть число')
    wind_dir_9am = select_with_nan('Напрям вітру о 9:00', wind_dirs_9am)
    wind_dir_3pm = select_with_nan('Напрям вітру о 15:00', wind_dirs_3pm)
    wind_speed_9am = st.number_input('Швидкість вітру о 9:00 (км/год)', value=None, placeholder='Введіть число')
    wind_speed_3pm = st.number_input('Швидкість вітру о 15:00 (км/год)', value=None, placeholder='Введіть число')

# Кнопка для прогнозування
if st.button("Прогнозувати"):
    new_input = {
        'Date': date.strftime('%Y-%m-%d'),
        'Location': location,
        'MinTemp': min_temp,
        'MaxTemp': max_temp,
        'Rainfall': rainfall,
        'Evaporation': evaporation,
        'Sunshine': sunshine,
        'WindGustDir': wind_gust_dir,
        'WindGustSpeed': wind_gust_speed,
        'WindDir9am': wind_dir_9am,
        'WindDir3pm': wind_dir_3pm,
        'WindSpeed9am': wind_speed_9am,
        'WindSpeed3pm': wind_speed_3pm,
        'Humidity9am': humidity_9am,
        'Humidity3pm': humidity_3pm,
        'Pressure9am': pressure_9am,
        'Pressure3pm': pressure_3pm,
        'Cloud9am': cloud_9am,
        'Cloud3pm': cloud_3pm,
        'Temp9am': temp_9am,
        'Temp3pm': temp_3pm,
        'RainToday': rain_today
    }
    
    # Відображення результатів
    try:
        pred, prob = predict_input(new_input)
    except Exception as e:
        st.error('Неможливо обчислити прогноз: модель повернула помилку. '
                 'Перевірте введені дані.')
    else:
        st.write(f"Прогноз: {'Так, буде дощ' if pred == 'Yes' else 'Ні, не буде дощу'}")
        st.write(f"Ймовірність: {prob:.2f}")
