FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OPENBLAS_NUM_THREADS=1 ECG_ACCOUNT_DB=/var/lib/ecg/accounts.sqlite3
WORKDIR /srv
COPY requirements-serving.txt .
RUN pip install -r requirements-serving.txt \
    && groupadd --system ecg \
    && useradd --system --gid ecg ecg
COPY app/ app/
COPY src/data.py src/inference.py src/review_policy.py src/
COPY models/final/model.onnx models/final/config.json models/final/metrics.json models/final/selection.json models/final/history.json models/final/
COPY models/catalog/ models/catalog/
COPY results/summary.csv results/
COPY results/rr_ablation.json results/
COPY results/digitization_evaluation.json results/
COPY results/continuous_evaluation.json results/
COPY results/quality_checks.json results/
RUN install -d -o ecg -g ecg /var/lib/ecg
USER ecg
VOLUME ["/var/lib/ecg"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=4).close()"]
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
