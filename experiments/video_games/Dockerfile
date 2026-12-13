FROM python:3.12-slim
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
COPY *.py ./
RUN --mount=type=secret,id=ca if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; pip install --no-cache-dir --no-compile torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir --no-compile -r requirements.txt
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]
