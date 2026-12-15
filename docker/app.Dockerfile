# TrustML application image (API + UI share it; see docker-compose.yml).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY trustml ./trustml
COPY api ./api
COPY ui ./ui
COPY benchmark ./benchmark
COPY .streamlit ./.streamlit
ENV SANDBOX=subprocess PYTHONUNBUFFERED=1
EXPOSE 8000 8501
