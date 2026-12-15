# Isolated sandbox for generated code (no network at runtime: run with --network none).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "pandas>=2.2" "numpy>=1.26" "scikit-learn>=1.5" "xgboost>=2.1" "lightgbm>=4.3" "scipy>=1.11" joblib
RUN useradd -m -u 1000 runner
USER runner
WORKDIR /work
CMD ["python", "main.py"]
