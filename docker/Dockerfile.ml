FROM python:3.11-slim
ARG WATER_IMAGE_VERSION
ENV WATER_IMAGE_VERSION=${WATER_IMAGE_VERSION}
LABEL org.opencontainers.image.revision=${WATER_IMAGE_VERSION}
WORKDIR /opt/water
ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src src
COPY feature_store feature_store
COPY pipelines/kubeflow pipelines/kubeflow
COPY configs configs
