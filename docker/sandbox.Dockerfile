FROM python:3.11-slim
RUN pip install --no-cache-dir pytest==8.* numpy
RUN useradd -u 65534 -M nobody2 || true
WORKDIR /work
