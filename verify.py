import io
import json
import pickle
from pathlib import Path
from unittest.mock import patch
import nbformat
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from preprocessing import prepare

notebook = nbformat.read('homework.ipynb', as_version=4)
code_cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
assert all(cell.execution_count is not None for cell in code_cells)
assert not [output for cell in code_cells for output in cell.outputs if output.output_type == 'error']
assert not any('Your answer here' in cell.source or 'your code here' in cell.source or 'Ваш ответ здесь' in cell.source for cell in notebook.cells)
train = pd.read_csv('data/cars_train.csv')
test = pd.read_csv('data/cars_test.csv')
assert train.columns.tolist() == test.columns.tolist()
assert train.shape == (6999, 13) and test.shape == (1000, 13)
clean = train.drop_duplicates(subset=train.columns.drop('selling_price')).reset_index(drop=True)
assert clean.shape == (5840, 13)
assert not clean.duplicated(subset=clean.columns.drop('selling_price')).any()
parsed = prepare(clean)
assert parsed.shape == (5840, 13)
assert all(pd.api.types.is_numeric_dtype(parsed[col]) for col in ['mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm'])
probe = clean.iloc[:5].copy()
probe['torque'] = ['20.4@ 1400-3400(kgm@ rpm)', '11.4 kgm at 4,000 rpm', '400Nm', np.nan, '380Nm(38.7kgm)@ 2500rpm']
converted = prepare(probe)
assert np.allclose(converted.torque.iloc[:3], [20.4 * 9.80665, 11.4 * 9.80665, 400])
assert np.allclose(converted.max_torque_rpm.iloc[:2], [2400, 4000])
assert converted.max_torque_rpm.iloc[2:4].isna().all()
assert converted.torque.iloc[4] == 380 and converted.max_torque_rpm.iloc[4] == 2500
with open('artifacts/model.pickle', 'rb') as file:
    model = pickle.load(file)
features = test.drop(columns='selling_price')
pred = model.predict(features)
assert pred.shape == (1000,) and np.isfinite(pred).all()
changed_target = test.head().copy()
changed_target['selling_price'] = -999
assert np.allclose(model.predict(changed_target), pred[:5])
assert np.allclose(pred[:5], model.predict(pd.read_csv('example.csv')))
unknown = features.head(2).copy()
unknown['name'] = 'UnseenBrand UnseenModel'
unknown.loc[unknown.index[0], ['mileage', 'engine', 'max_power', 'torque']] = np.nan
assert np.isfinite(model.predict(unknown)).all()
assert np.allclose(model.predict(features.head()), model.predict(features.head()[features.columns[::-1]]))
metrics = pd.read_csv('artifacts/metrics.csv')
assert metrics.model.is_unique
indexed = metrics.set_index('model')
assert np.isclose(indexed.loc['Linear', 'test_r2'], indexed.loc['Linear scaled', 'test_r2'])
assert len(metrics) == 13
assert np.isfinite(metrics.select_dtypes('number').to_numpy()).all()
assert metrics.test_within_10pct.between(0, 1).all()
summary = json.loads(Path('artifacts/summary.json').read_text())
assert summary['year_max'] == 2020
assert summary['selected_model'] in metrics.model.values

app = AppTest.from_file('app.py').run(timeout=60)
assert not app.exception, app.exception
print('Streamlit initial page: OK')
with patch('streamlit.file_uploader', return_value=io.BytesIO(Path('example.csv').read_bytes())):
    app = AppTest.from_file('app.py').run(timeout=60)
    assert not app.exception, app.exception
    assert not app.error, app.error
    output = next(table.value for table in app.dataframe if 'predicted_price' in table.value.columns)
    assert len(output) == 5 and np.allclose(output.predicted_price, pred[:5])
print('Streamlit CSV predictions: OK')
with patch('streamlit.file_uploader', return_value=io.BytesIO(b'year\n2020\n')):
    app = AppTest.from_file('app.py').run(timeout=60)
    assert not app.exception
    assert any('Нет столбцов' in item.value for item in app.error)
print('Streamlit invalid schema: OK')
print('Notebook execution, schema, keys, parser, pickle inference, metrics: OK')

app = AppTest.from_file('app.py').run(timeout=60)
next(button for button in app.button if button.label == 'Рассчитать цену').click().run(timeout=60)
assert not app.exception and not app.error
assert len(app.metric) == 1 and app.metric[0].label == 'Прогноз, рупии'
print('Streamlit manual input: OK, price:', app.metric[0].value)
