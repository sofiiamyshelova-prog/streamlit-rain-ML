import joblib
import numpy as np
import pandas as pd
import streamlit as st


@st.cache_resource
def load_artifacts():
    """Завантажуємо словник з моделлю, імп'ютером, скейлером та енкодером."""
    return joblib.load('models/aussie_rain.joblib')


def preprocess(input_df, art):
    """Імпутація -> масштабування -> one-hot кодування."""
    df = input_df.copy()
    numeric_cols = art['numeric_cols']
    categorical_cols = art['categorical_cols']
    encoded_cols = art['encoded_cols']

    # 1. Імпутація пропущених значень
    df[numeric_cols] = art['imputer'].transform(df[numeric_cols])
    # 2. Масштабування числових ознак
    df[numeric_cols] = art['scaler'].transform(df[numeric_cols])
    # 3. Кодування категоріальних ознак
    encoded = art['encoder'].transform(df[categorical_cols])
    if hasattr(encoded, 'toarray'):
        encoded = encoded.toarray()
    df[encoded_cols] = encoded

    return df[numeric_cols + encoded_cols]


def predict(input_df, art):
    X = preprocess(input_df, art)
    model = art['model']
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    return pred, proba[list(model.classes_).index(pred)]


art = load_artifacts()
enc_cats = dict(zip(art['categorical_cols'], art['encoder'].categories_))

# ---------- Інтерфейс ----------
st.title('Прогноз дощу в Австралії 🌧️')
st.markdown(
    'Введіть дані про погоду за сьогодні, і модель передбачить, '
    'чи піде дощ **завтра**.'
)

# Числові ознаки: (підпис, мін, макс, значення за замовчуванням)
NUM_FIELDS = {
    'MinTemp': ('Мінімальна температура (°C)', -10.0, 40.0, 12.0),
    'MaxTemp': ('Максимальна температура (°C)', -5.0, 50.0, 23.0),
    'Rainfall': ('Опади за день (мм)', 0.0, 370.0, 0.0),
    'Evaporation': ('Випаровування (мм)', 0.0, 145.0, 5.0),
    'Sunshine': ('Сонячні години', 0.0, 14.5, 8.0),
    'WindGustSpeed': ('Швидкість поривів вітру (км/год)', 5.0, 140.0, 40.0),
    'WindSpeed9am': ('Швидкість вітру о 9:00 (км/год)', 0.0, 130.0, 14.0),
    'WindSpeed3pm': ('Швидкість вітру о 15:00 (км/год)', 0.0, 90.0, 19.0),
    'Humidity9am': ('Вологість о 9:00 (%)', 0.0, 100.0, 69.0),
    'Humidity3pm': ('Вологість о 15:00 (%)', 0.0, 100.0, 51.0),
    'Pressure9am': ('Тиск о 9:00 (гПа)', 980.0, 1042.0, 1017.0),
    'Pressure3pm': ('Тиск о 15:00 (гПа)', 977.0, 1040.0, 1015.0),
    'Cloud9am': ('Хмарність о 9:00 (0–9)', 0.0, 9.0, 4.0),
    'Cloud3pm': ('Хмарність о 15:00 (0–9)', 0.0, 9.0, 5.0),
    'Temp9am': ('Температура о 9:00 (°C)', -8.0, 40.0, 17.0),
    'Temp3pm': ('Температура о 15:00 (°C)', -5.0, 47.0, 21.0),
}

st.header('Категоріальні ознаки')
c1, c2 = st.columns(2)
values = {}
with c1:
    values['Location'] = st.selectbox('Метеостанція', enc_cats['Location'])
    values['WindGustDir'] = st.selectbox('Напрям поривів вітру', enc_cats['WindGustDir'])
    values['RainToday'] = st.radio('Чи був дощ сьогодні?', enc_cats['RainToday'], horizontal=True)
with c2:
    values['WindDir9am'] = st.selectbox('Напрям вітру о 9:00', enc_cats['WindDir9am'])
    values['WindDir3pm'] = st.selectbox('Напрям вітру о 15:00', enc_cats['WindDir3pm'])

st.header('Числові ознаки')
cols = st.columns(2)
for i, (name, (label, lo, hi, default)) in enumerate(NUM_FIELDS.items()):
    with cols[i % 2]:
        values[name] = st.number_input(label, min_value=lo, max_value=hi, value=default)

# Пропущені значення: обрані поля передаються як NaN і обробляються імп'ютером
with st.expander('Деякі значення невідомі? (будуть заповнені імп\'ютером)'):
    missing = st.multiselect(
        'Оберіть ознаки з невідомим значенням',
        options=list(NUM_FIELDS.keys()),
        format_func=lambda k: NUM_FIELDS[k][0],
    )
for name in missing:
    values[name] = np.nan

# ---------- Прогноз ----------
if st.button('Прогнозувати'):
    input_df = pd.DataFrame([values])[art['input_cols']]
    pred, prob = predict(input_df, art)

    if pred == 'Yes':
        st.success(f'Завтра, ймовірно, буде дощ ☔ (Yes) — ймовірність {prob:.1%}')
    else:
        st.info(f'Завтра, ймовірно, дощу не буде ☀️ (No) — ймовірність {prob:.1%}')
