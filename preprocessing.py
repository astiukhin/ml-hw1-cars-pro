import re
import numpy as np
import pandas as pd


def prepare(data, engineered=False):
    data = data.copy()
    for col in ['mileage', 'engine', 'max_power']:
        data[col] = pd.to_numeric(data[col].astype(str).str.extract(r'(\d+(?:\.\d+)?)', expand=False), errors='coerce')
    torque = []
    rpm = []
    for value in data['torque'].fillna(''):
        text = str(value).lower().replace(',', '')
        parts = re.split(r'@|\bat\b|/', text, maxsplit=1)
        numbers = re.findall(r'\d+(?:\.\d+)?', parts[0])
        factor = 1 if 'nm' in parts[0] else (9.80665 if 'kg' in text else 1)
        torque.append(float(numbers[0]) * factor if numbers else np.nan)
        speeds = re.findall(r'\d+(?:\.\d+)?', parts[1]) if len(parts) > 1 else []
        rpm.append(np.mean([float(x) for x in speeds]) if speeds else np.nan)
    data['torque'] = torque
    data['max_torque_rpm'] = rpm
    name = data['name'].fillna('Unknown').str.split()
    data['name'] = name.str[0]
    if engineered:
        data['model_name'] = name.str[:2].str.join(' ')
        data['age'] = (2020 - data['year']).clip(lower=0)
        data['age_squared'] = data['age'] ** 2
        data['power_per_litre'] = data['max_power'] / data['engine'].replace(0, np.nan) * 1000
        data['km_per_year'] = data['km_driven'] / (data['age'] + 1)
    return data.drop(columns='selling_price', errors='ignore')
