from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import TransformedTargetRegressor

st.set_page_config(page_title='Цена автомобиля', layout='wide')
root = Path(__file__).parent
with open(root / 'artifacts/model.pickle', 'rb') as file:
    model = pickle.load(file)
data = pd.read_csv(root / 'artifacts/eda_data.csv')
st.title('Цена подержанного автомобиля')
st.caption('Учебная модель для индийского рынка. В train годы выпуска 1983-2020; даты объявлений неизвестны. Цены в рупиях, актуальность для текущего рынка не проверена.')
predict_tab, eda_tab, weights_tab = st.tabs(['Прогноз', 'Данные', 'Коэффициенты'])

with predict_tab:
    st.write('CSV с одной строкой на автомобиль. Порядок столбцов не важен, selling_price не используется.')
    sample = (root / 'example.csv').read_bytes()
    st.download_button('Скачать пример CSV', sample, 'example.csv', 'text/csv')
    uploaded = st.file_uploader('Загрузить CSV', type=['csv'])
    st.caption('mileage: kmpl или km/kg, engine: CC, max_power: bhp. torque: Nm или kgm, например 190Nm@ 2000rpm. Пропуски характеристик заполняются по train.')
    if uploaded is not None:
        try:
            cars = pd.read_csv(uploaded)
            required = pd.read_csv(root / 'example.csv', nrows=0).columns.tolist()
            missing = sorted(set(required) - set(cars.columns))
            if missing:
                st.error('Нет столбцов: ' + ', '.join(missing))
            elif cars.empty:
                st.error('В CSV нет строк.')
            elif len(cars) > 10000:
                st.error('Можно загрузить до 10 000 автомобилей за один раз.')
            else:
                invalid = False
                for col in ['year', 'km_driven', 'seats']:
                    numeric = pd.to_numeric(cars[col], errors='coerce')
                    if numeric.isna().any() or not np.isfinite(numeric).all() or (numeric < 0).any():
                        st.error(f'{col}: нужны неотрицательные числа без пропусков.')
                        invalid = True
                    cars[col] = numeric
                if not invalid:
                    predicted = model.predict(cars[required])
                    if not np.isfinite(predicted).all():
                        st.error('Не удалось получить конечные прогнозы. Проверьте значения CSV.')
                    else:
                        output = cars.copy()
                        output['predicted_price'] = predicted
                        st.dataframe(output, hide_index=True)
                        st.download_button('Скачать прогнозы', output.to_csv(index=False).encode('utf-8'), 'predictions.csv', 'text/csv')
                        if (predicted < 0).any():
                            st.warning('Есть отрицательные прогнозы линейной модели. Для этих строк оценка ненадежна.')
                        if ((cars['year'] < data['year'].min()) | (cars['year'] > data['year'].max())).any():
                            st.warning('Есть годы за пределами обучающей выборки. Прогноз может быть ненадежным.')
        except (ValueError, TypeError, KeyError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f'Не удалось обработать CSV: {error}')

    with st.expander('Один автомобиль без CSV'):
        with st.form('one_car'):
            left, middle, right = st.columns(3)
            with left:
                name = st.text_input('Название', 'Maruti Swift Dzire VDI')
                year = st.number_input('Год выпуска', min_value=1900, value=2015, step=1)
                km = st.number_input('Пробег, км', min_value=0, value=80000, step=1000)
                fuel = st.selectbox('Топливо', ['Diesel', 'Petrol', 'CNG', 'LPG'])
            with middle:
                seller = st.selectbox('Продавец', ['Individual', 'Dealer', 'Trustmark Dealer'])
                transmission = st.selectbox('Коробка', ['Manual', 'Automatic'])
                owner = st.selectbox('Владелец', ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car'])
                seats = st.number_input('Мест', min_value=1, value=5, step=1)
            with right:
                mileage = st.text_input('Расход: kmpl или km/kg', '23.4 kmpl')
                engine = st.number_input('Объем двигателя, CC', min_value=1, value=1248, step=1)
                power = st.number_input('Мощность, bhp', min_value=0.0, value=74.0, step=1.0)
                torque = st.text_input('Момент и обороты', '190Nm@ 2000rpm')
            submitted = st.form_submit_button('Рассчитать цену')
        if submitted:
            if not name.strip():
                st.error('Нужно название автомобиля.')
            else:
                car = pd.DataFrame([{'name': name, 'year': year, 'km_driven': km, 'fuel': fuel,
                                     'seller_type': seller, 'transmission': transmission, 'owner': owner,
                                     'mileage': mileage, 'engine': f'{engine} CC', 'max_power': f'{power} bhp',
                                     'torque': torque, 'seats': seats}])
                price = model.predict(car)[0]
                if np.isfinite(price):
                    st.metric('Прогноз, рупии', f'{price:,.0f}'.replace(',', ' '))
                    if year < data.year.min() or year > data.year.max():
                        st.warning('Год выпуска за пределами train, прогноз может быть ненадежным.')
                    if price < 0:
                        st.warning('Отрицательный прогноз линейной модели, оценка ненадежна.')
                else:
                    st.error('Не удалось получить конечный прогноз. Проверьте значения.')

with eda_tab:
    st.write(f'Обучающая выборка после удаления повторов: {len(data):,} автомобилей.'.replace(',', ' '))
    st.image(str(root / 'artifacts/price_and_transmission.png'), caption='Цена и тип коробки передач')
    st.image(str(root / 'artifacts/correlations.png'), caption='Корреляции числовых признаков, Pearson')
    st.caption('Дорогой хвост влияет на MSE. Корреляция и различия групп не доказывают причинную связь.')

with weights_tab:
    pipeline = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    weights = pd.Series(pipeline['model'].coef_, index=pipeline['encode'].get_feature_names_out())
    top = weights.loc[weights.abs().nlargest(25).index].sort_values()
    st.bar_chart(top, horizontal=True)
    st.dataframe(weights.rename('coefficient'), width='stretch')
    st.caption('Числовые признаки стандартизованы по train; категории закодированы относительно базовой категории. Коэффициенты зависят от корреляций и регуляризации. Это не причинная важность.')
    if isinstance(model, TransformedTargetRegressor):
        st.caption('Модель обучена на log1p цены. Коэффициенты относятся к этой шкале, а прогнозы возвращаются в рупиях.')
