# DocVision CPU image: FastAPI backend and Streamlit review UI (same image, two commands).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/home/app/.cache/huggingface

# System package: libglib2.0-0 for EasyOCR / OpenCV (headless). PDF uploads use PyMuPDF (pip), so no Poppler is needed.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app
WORKDIR /app

# CPU-only PyTorch keeps the image small (no CUDA libraries). torchvision is installed from the same
# index so that EasyOCR does not pull a CUDA build of torch from PyPI.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements-demo.txt .
RUN pip install -r requirements-demo.txt

COPY src ./src
COPY configs ./configs
RUN mkdir -p /app/checkpoints /app/data/feedback /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app
USER app

EXPOSE 8000 8501

# Liveness check on the API (GET /health, planned in docs/ui_spec.md). Uses the standard library, no curl.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

# FastAPI app object: docvision.serve.api:app (user#5).
CMD ["uvicorn", "docvision.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]