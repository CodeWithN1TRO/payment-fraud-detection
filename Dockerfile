FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY requirements-api.txt requirements-lock.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-api.txt -c requirements-lock.txt
COPY fraud/__init__.py fraud/api.py fraud/schema.py fraud/scoring.py fraud/dashboard.py ./fraud/
COPY models/classifier.json models/manifest.json ./models/
COPY examples/ ./examples/
COPY web/ ./web/
COPY reports/holdout.json reports/selection.json reports/validation_policy.json ./reports/
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "fraud.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
