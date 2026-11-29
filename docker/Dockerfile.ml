FROM python:3.11-slim
WORKDIR /opt/water
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
COPY requirements_training.txt .
RUN pip install --no-cache-dir --no-compile -r requirements_training.txt
COPY src src
COPY feature_store feature_store
COPY pipelines/kubeflow pipelines/kubeflow
COPY configs configs
ARG WATER_IMAGE_VERSION
ENV WATER_IMAGE_VERSION=${WATER_IMAGE_VERSION}
LABEL org.opencontainers.image.revision=${WATER_IMAGE_VERSION}
