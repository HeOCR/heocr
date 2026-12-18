FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base

FROM base AS barcode
# The HeOCR wheel depends on zxing-cpp 2.x, which lacks Linux ARM64 wheels.
RUN apt-get update && apt-get install -y --no-install-recommends g++ make
RUN CMAKE_BUILD_PARALLEL_LEVEL=1 CMAKE_CXX_COMPILER_LAUNCHER="flock;/tmp/compile.lock" \
    nice -n 12 pip wheel --no-deps -w /wheels zxing-cpp==2.3.0

FROM base
ENV HEOCR_NO_UPDATE_CHECK=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt .
RUN --mount=from=barcode,source=/wheels,target=/wheels pip install --find-links=/wheels --no-cache-dir --only-binary=:all: -r requirements.txt
COPY --chmod=644 proxy.py reader.py ./
USER 65534:65534
CMD ["uvicorn", "proxy:app", "--host", "0.0.0.0", "--port", "3003", "--no-access-log", "--limit-concurrency", "16"]
