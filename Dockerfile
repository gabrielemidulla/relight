# CUDA runtime + PyTorch base (GPU workers on Runpod)
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/runpod-volume/huggingface \
    MODEL_DIR=/runpod-volume/models/flux2-klein-9b-sdnq-4bit \
    MODEL_ID=gabrielemidulla/FLUX.2-klein-9B-SDNQ-4bit-dynamic-svd-r32

WORKDIR /app

# build-essential: Triton/SDNQ kernels need a C compiler at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src/ ./src/

WORKDIR /app/src

CMD ["python", "-u", "handler.py"]
