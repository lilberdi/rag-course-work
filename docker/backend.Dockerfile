FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DOWNLOAD_TIMEOUT=60 \
    DISABLE_SAFETENSORS_CONVERSION=1

WORKDIR /app

# CPU-сборка PyTorch: без нескольких гигабайт библиотек CUDA.
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements-web.txt ./
RUN pip install -r requirements.txt -r requirements-web.txt

COPY src ./src
COPY server ./server
COPY eval ./eval

RUN useradd --create-home app \
    && mkdir -p /cache/huggingface /app/chroma_db /app/data /app/results \
    && chown -R app:app /cache /app/chroma_db
USER app

EXPOSE 8000
CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000"]
