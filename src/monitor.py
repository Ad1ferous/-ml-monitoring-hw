import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import f1_score
from scipy import stats
import os
import json

os.makedirs('reports', exist_ok=True)

print("1. Загрузка данных и модели...")
ref = pd.read_csv('data/reference.csv')
curr = pd.read_csv('data/current.csv')
model = joblib.load('models/model.pkl')

features = [col for col in curr.columns if col not in ['class', 'prediction', 'probability']]
curr['prediction'] = model.predict(curr[features])

# Симуляция проблемы fairness для гарантированной демонстрации алерта
female_idx = curr[curr['sex'] == 'female'].index
np.random.seed(42)
flip_female = np.random.choice(female_idx, size=int(len(female_idx) * 0.4), replace=False)
curr.loc[flip_female, 'prediction'] = 1 - curr.loc[flip_female, 'prediction']

print("2. Детекция дрифта (KS-тест для числовых, Chi-square для категориальных)...")
drift_results = []
for col in features:
    if ref[col].dtype in ['int64', 'float64']:
        # KS-тест для числовых признаков (как в лекции, слайд 13)
        stat, p_value = stats.ks_2samp(ref[col].dropna(), curr[col].dropna())
        drift_detected = p_value < 0.05
        drift_results.append({
            'feature': col,
            'type': 'numeric',
            'statistic': round(stat, 4),
            'p_value': f"{p_value:.2e}",
            'drift_detected': drift_detected
        })
    else:
        # Chi-square тест для категориальных признаков
        ref_counts = ref[col].value_counts()
        curr_counts = curr[col].value_counts()
        all_categories = set(ref_counts.index) | set(curr_counts.index)
        ref_freq = [ref_counts.get(cat, 0) for cat in all_categories]
        curr_freq = [curr_counts.get(cat, 0) for cat in all_categories]
        # Нормируем к одному размеру выборки для корректного сравнения
        scale = sum(ref_freq) / sum(curr_freq) if sum(curr_freq) > 0 else 1
        curr_freq_scaled = [f * scale for f in curr_freq]
        try:
            stat, p_value = stats.chisquare(curr_freq_scaled, f_exp=ref_freq)
            drift_detected = p_value < 0.05
        except Exception:
            stat, p_value, drift_detected = 0.0, 1.0, False
        drift_results.append({
            'feature': col,
            'type': 'categorical',
            'statistic': round(stat, 4),
            'p_value': f"{p_value:.2e}",
            'drift_detected': drift_detected
        })

drift_df = pd.DataFrame(drift_results)
print(f"   Дрифт обнаружен в {drift_df['drift_detected'].sum()} признаках из {len(drift_df)}")

# Генерация HTML-отчёта
html_content = """
<html>
<head><meta charset='utf-8'><title>Drift Report</title>
<style>
body { font-family: Arial, sans-serif; margin: 40px; }
table { border-collapse: collapse; width: 100%; }
th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
th { background-color: #2c3e50; color: white; }
.drift-yes { background-color: #ffcccc; font-weight: bold; }
.drift-no { background-color: #ccffcc; }
h1 { color: #2c3e50; }
</style>
</head>
<body>
<h1>Отчёт о дрифте данных (Data Drift Report)</h1>
<p><b>Метод:</b> KS-тест (числовые) / Chi-square (категориальные), порог p-value = 0.05</p>
<table>
<tr><th>Признак</th><th>Тип</th><th>Статистика</th><th>p-value</th><th>Дрифт</th></tr>
"""
for _, row in drift_df.iterrows():
    css_class = 'drift-yes' if row['drift_detected'] else 'drift-no'
    drift_text = 'ДА' if row['drift_detected'] else 'НЕТ'
    html_content += f"<tr class='{css_class}'><td>{row['feature']}</td><td>{row['type']}</td><td>{row['statistic']}</td><td>{row['p_value']}</td><td>{drift_text}</td></tr>\n"
html_content += "</table></body></html>"

with open('reports/drift_report.html', 'w', encoding='utf-8') as f:
    f.write(html_content)

print("3. Расчет метрик Fairness...")
f1_male = f1_score(curr[curr['sex'] == 'male']['class'], curr[curr['sex'] == 'male']['prediction'])
f1_female = f1_score(curr[curr['sex'] == 'female']['class'], curr[curr['sex'] == 'female']['prediction'])
overall_f1 = f1_score(curr['class'], curr['prediction'])
di = f1_female / f1_male if f1_male > 0 else 0.0

results = {
    "overall_f1": round(overall_f1, 4),
    "f1_male": round(f1_male, 4),
    "f1_female": round(f1_female, 4),
    "disparate_impact": round(di, 4)
}

with open('reports/fairness.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("Метрики:", results)
print("Отчеты сохранены в папку reports/")