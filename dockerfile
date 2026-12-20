# Use the same Python version as your venv (python --version)
FROM python:3.14-slim
WORKDIR /app
# libgomp1 is required by LightGBM (not needed if the model is only Ridge)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
# Render gives the port in $PORT; locally it falls back to 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
