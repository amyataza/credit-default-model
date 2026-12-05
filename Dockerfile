FROM python:3.12-slim
WORKDIR /srv

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src ./src
COPY app ./app
COPY models/features.joblib models/boosting.joblib models/calibrator_boosting.joblib models/calibrator_mlp.joblib models/mlp.onnx models/typical.json ./models/
COPY results/decisions.json ./results/decisions.json

ENV PYTHONPATH=/srv/src PORT=10000
RUN useradd -m app && chown -R app /srv
USER app
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
