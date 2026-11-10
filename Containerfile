FROM python:3.12-slim
ENV OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install --no-cache-dir numpy eval7 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
WORKDIR /bot
