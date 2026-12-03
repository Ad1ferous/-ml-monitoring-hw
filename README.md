   # Мониторинг и управление рисками моделей МО
   
   Домашнее задание по курсу "Бизнес-применение МО" (УрФУ/Нетология).
   
   ## Описание
   
   Реализован сквозной цикл мониторинга ML-модели кредитного скоринга:
   1. Обнаружение дрифта данных (KS-тест, Chi-square)
   2. Оценка fairness (Disparate Impact)
   3. Экспорт метрик в Prometheus
   4. Визуализация в Grafana
   5. Алерты при нарушении порогов
   
   ## Стек
   
   - Python 3.14, CatBoost, scikit-learn, pandas
   - FastAPI + prometheus_client (экспортер метрик)
   - Prometheus + Grafana (мониторинг и алерты)
   - Docker (контейнеризация Prometheus/Grafana)
   
   ## Структура проекта
   
   - `src/train.py` — обучение модели и симуляция дрифта
   - `src/monitor.py` — расчёт дрифта и fairness
   - `monitoring/exporter.py` — FastAPI-экспортер метрик
   - `monitoring/prometheus.yml` — конфиг Prometheus
   - `monitoring/alerts.yml` — правила алертов
   - `monitoring/docker-compose.yml` — запуск контейнеров
   
   ## Запуск
   
   1. `python src/train.py` — обучение модели
   2. `python src/monitor.py` — генерация отчётов
   3. `python monitoring/exporter.py` — запуск экспортера
   4. `docker-compose -f monitoring/docker-compose.yml up -d` — запуск Prometheus и Grafana
   
   ## Метрики
   
   - `model_f1_score` — общий F1-score модели
   - `model_disparate_impact` — отношение F1 female / F1 male
   - `model_drift_alerts_total` — счётчик алертов дрифта
   
   ## Алерты
   
   - **LowF1Score**: срабатывает при F1 < 0.75 (severity: warning)
   - **FairnessViolation**: срабатывает при Disparate Impact < 0.8 (severity: critical)

