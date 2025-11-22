FROM python:3.10-slim

RUN pip install mlflow boto3 psycopg2-binary

CMD mlflow server \
    --backend-store-uri="${BACKEND_STORE_URI}" \
    --default-artifact-root="${ARTIFACT_ROOT}" \
    --host=0.0.0.0 \
    --port=5000
