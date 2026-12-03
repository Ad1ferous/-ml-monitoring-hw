&#x20;  # Мониторинг и управление рисками моделей МО

&#x20;  

&#x20;  Домашнее задание по курсу "Бизнес-применение МО" (УрФУ/Нетология).

&#x20;  

&#x20;  ## Описание

&#x20;  

&#x20;  Реализован сквозной цикл мониторинга ML-модели кредитного скоринга:

&#x20;  1. Обнаружение дрифта данных (KS-тест, Chi-square)

&#x20;  2. Оценка fairness (Disparate Impact)

&#x20;  3. Экспорт метрик в Prometheus

&#x20;  4. Визуализация в Grafana

&#x20;  5. Алерты при нарушении порогов

&#x20;  

&#x20;  ## Стек

&#x20;  

&#x20;  - Python 3.14, CatBoost, scikit-learn, pandas

&#x20;  - FastAPI + prometheus\_client (экспортер метрик)

&#x20;  - Prometheus + Grafana (мониторинг и алерты)

&#x20;  - Docker (контейнеризация Prometheus/Grafana)

&#x20;  

&#x20;  ## Структура проекта

&#x20;  

&#x20;  - `src/train.py` — обучение модели и симуляция дрифта

&#x20;  - `src/monitor.py` — расчёт дрифта и fairness

&#x20;  - `monitoring/exporter.py` — FastAPI-экспортер метрик

&#x20;  - `monitoring/prometheus.yml` — конфиг Prometheus

&#x20;  - `monitoring/alerts.yml` — правила алертов

&#x20;  - `monitoring/docker-compose.yml` — запуск контейнеров

&#x20;  

&#x20;  ## Запуск

&#x20;  

&#x20;  1. `python src/train.py` — обучение модели

&#x20;  2. `python src/monitor.py` — генерация отчётов

&#x20;  3. `python monitoring/exporter.py` — запуск экспортера

&#x20;  4. `docker-compose -f monitoring/docker-compose.yml up -d` — запуск Prometheus и Grafana

&#x20;  

&#x20;  ## Метрики

&#x20;  

&#x20;  - `model\_f1\_score` — общий F1-score модели

&#x20;  - `model\_disparate\_impact` — отношение F1 female / F1 male

&#x20;  - `model\_drift\_alerts\_total` — счётчик алертов дрифта

&#x20;  

&#x20;  ## Алерты

&#x20;  

&#x20;  - \*\*LowF1Score\*\*: срабатывает при F1 < 0.75 (severity: warning)

&#x20;  - \*\*FairnessViolation\*\*: срабатывает при Disparate Impact < 0.8 (severity: critical)

