from fastapi import FastAPI, Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST, Gauge, Counter
import json

app = FastAPI()

F1_SCORE = Gauge('model_f1_score', 'Overall F1 Score')
DISPARATE_IMPACT = Gauge('model_disparate_impact', 'F1 female / F1 male')
DRIFT_ALERTS = Counter('model_drift_alerts_total', 'Total drift alerts')

def update_metrics():
    try:
        with open('reports/fairness.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        F1_SCORE.set(data['overall_f1'])
        DISPARATE_IMPACT.set(data['disparate_impact'])
        if data['disparate_impact'] < 0.8 or data['disparate_impact'] > 1.2:
            DRIFT_ALERTS.inc()
    except Exception as e:
        print(f"Ошибка чтения метрик: {e}")

@app.on_event("startup")
def startup():
    update_metrics()

@app.get("/metrics")
def metrics():
    update_metrics()
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)