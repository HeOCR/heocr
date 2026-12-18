FROM ghcr.io/paperless-ngx/paperless-ngx:3.6.2@sha256:c73251886e7a45378371a3995a8dd29868e2e0473b02caf8c1da40f24df52628 AS paperless

# The image uses Python 3.14. HeOCR's barcode dependency may need a
# source build on this Python, so keep the compiler in a temporary stage.
FROM paperless AS barcode
RUN apt-get update && apt-get install -y --no-install-recommends g++ make
RUN CMAKE_CXX_COMPILER_LAUNCHER="flock;/tmp/compile.lock" \
    nice -n 12 uvx pip wheel --no-deps --wheel-dir /tmp/barcode "zxing-cpp==2.3.0"

FROM paperless

# Install Hebrew once at build time so workers can start offline.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr-heb fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*

# Paperless needs zxing-cpp 3.x. Install HeOCR and its 2.x binding in a
# dedicated environment. Only the OCRmyPDF hook loads into the host process.
COPY pyproject.toml README.md LICENSE /tmp/ocrmypdf-heocr/
COPY src/ /tmp/ocrmypdf-heocr/src/
ENV OCRMYPDF_HEOCR_PYTHON=/opt/heocr/bin/python
RUN --mount=type=bind,from=barcode,source=/tmp/barcode,target=/tmp/wheels \
    uv venv /opt/heocr \
    && uv pip install --python "$OCRMYPDF_HEOCR_PYTHON" --no-cache \
        /tmp/wheels/*.whl "heocr==0.4.17" "ocrmypdf==17.12.1" /tmp/ocrmypdf-heocr \
    && uv pip check --python "$OCRMYPDF_HEOCR_PYTHON" \
    && chmod -R a+rX /tmp/ocrmypdf-heocr/src/ocrmypdf_heocr \
    && cp -R /tmp/ocrmypdf-heocr/src/ocrmypdf_heocr "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/" \
    && rm -rf /tmp/ocrmypdf-heocr \
    && runuser -u paperless -- python -c "from ocrmypdf_heocr import HeOcrEngine; assert HeOcrEngine.version() == '0.4.17'" \
    && tesseract --list-langs | grep -qx heb
