# Satu image untuk API + frontend. Konteks build: folder demo/
#
#   Ringan (mode simulasi, tanpa model):   docker build -t dataslayer-demo .
#   Model asli, GPU (torch CUDA default):  docker build -t dataslayer-demo --build-arg WITH_ML=true .
#   Model asli, CPU saja (image lebih kecil):
#       docker build -t dataslayer-demo --build-arg WITH_ML=true \
#         --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu .
FROM python:3.11-slim

ARG WITH_ML=false
ARG TORCH_INDEX_URL=
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    FRONTEND_DIR=/srv/frontend \
    SAMPLES_DIR=/srv/samples \
    MODEL_DIR=/srv/models \
    APP_ENV=production

WORKDIR /srv
COPY backend/requirements.txt backend/requirements-ml.txt backend/
RUN pip install -r backend/requirements.txt \
 && if [ "$WITH_ML" = "true" ]; then \
      if [ -n "$TORCH_INDEX_URL" ]; then pip install torch --index-url "$TORCH_INDEX_URL"; fi; \
      pip install -r backend/requirements-ml.txt; \
    fi

COPY backend/app backend/app
COPY frontend frontend
RUN useradd --create-home app && mkdir -p samples models && chown -R app:app /srv
USER app
WORKDIR /srv/backend

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import os,urllib.request as u; u.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('PORT','8000'))"

# $PORT dihormati supaya cocok dengan Render / Railway / Cloud Run / Heroku
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
