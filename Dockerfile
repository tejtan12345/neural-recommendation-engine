FROM python:3.12-slim
WORKDIR /app
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt && useradd --system --uid 10001 app
COPY src ./src
ENV PYTHONPATH=/app/src REC_MODEL=/artifacts/sasrec.onnx REC_CATALOG=/artifacts/catalog.npz PYTHONDONTWRITEBYTECODE=1
USER 10001
EXPOSE 8018
CMD ["uvicorn", "recsys.api_v5:app", "--host", "0.0.0.0", "--port", "8018"]
