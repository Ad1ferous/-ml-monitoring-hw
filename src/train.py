import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier
import joblib
import os

os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

print("1. Загрузка данных...")
df = fetch_openml(data_id=31, as_frame=True, parser='auto').frame

# ИСПРАВЛЕНИЕ: мапим значения и ЯВНО приводим к целому числу (int)
df['class'] = df['class'].map({'good': 1, 'bad': 0}).astype(int)

# ИСПРАВЛЕНИЕ: ищем 'female' первым, чтобы избежать ловушки "'male' in 'female' == True"
df['sex'] = df['personal_status'].apply(lambda x: 'female' if 'female' in str(x) else 'male')
df = df.drop(columns=['personal_status']) 

# Делим на эталон (70%) и текущий (30%)
ref, curr = train_test_split(df, test_size=0.3, random_state=42, stratify=df['class'])

print("2. Обучение модели CatBoost...")
cat_features = [col for col in ref.select_dtypes(include=['category', 'object', 'string']).columns if col != 'class']
model = CatBoostClassifier(iterations=100, depth=4, learning_rate=0.1, loss_function='Logloss', verbose=False, cat_features=cat_features)
model.fit(ref.drop(columns=['class']), ref['class'])

print("3. Симуляция дрифта данных...")
curr_drift = curr.copy()

# Сдвиг числового признака (age)
if 'age' in curr_drift.columns:
    curr_drift['age'] = curr_drift['age'].astype(float) + 5.0

# Сдвиг распределения целевого класса (концептуальный дрифт)
np.random.seed(42)
flip_mask = np.random.rand(len(curr_drift)) < 0.15
curr_drift.loc[flip_mask, 'class'] = 1 - curr_drift.loc[flip_mask, 'class'].astype(int)

print("4. Сохранение артефактов...")
ref.to_csv('data/reference.csv', index=False)
curr_drift.to_csv('data/current.csv', index=False)
joblib.dump(model, 'models/model.pkl')
print("Готово: reference.csv, current.csv, model.pkl сохранены.")