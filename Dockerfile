# Use the same Python version as your venv (python --version)
FROM python:3.14-slim
WORKDIR /app
# libgomp1 is required by LightGBM (not needed if the model is only Ridge)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# Hugging Face Spaces expects port 7860 (set as app_port in README.md).
# Render sets its own PORT at runtime, which overrides this default.
# Spaces run as a non-root user, so logs go to /tmp, which is always writable.
ENV PORT=7860 \
    LOG_DIR=/tmp/logs
EXPOSE 7860

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
