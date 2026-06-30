# Wan2.2-S2V Audio Conditioning Workshop
# ML Systems Workshop · Université de Neuchâtel · July 2026

FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PATH="/opt/venv/bin:$PATH"
ENV VIRTUAL_ENV=/opt/venv
ENV HF_HOME=/workspace/.hf_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates git \
        libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && mv /root/.local/bin/uv  /usr/local/bin/uv \
    && mv /root/.local/bin/uvx /usr/local/bin/uvx

RUN uv venv --python 3.11 /opt/venv

WORKDIR /workspace

RUN uv pip install --python /opt/venv/bin/python \
        "torch==2.11.*" "torchaudio==2.11.*" \
        jupyter notebook ipywidgets \
        transformers librosa soundfile \
        matplotlib pillow huggingface_hub

RUN git clone https://github.com/Wan-Video/Wan2.2.git /workspace/Wan2.2 \
    && cd /workspace/Wan2.2 \
    && grep -v "^flash" requirements.txt > requirements_no_flash.txt \
    && uv pip install --python /opt/venv/bin/python -r requirements_no_flash.txt \
    && uv pip install --python /opt/venv/bin/python \
           einops omegaconf loguru decord peft

RUN uv pip install --python /opt/venv/bin/python \
    "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.33/flash_attn-2.7.4+cu130torch2.11-cp311-cp311-linux_x86_64.whl"

COPY wan22_audio_workshop.ipynb /workspace/

EXPOSE 8888

CMD ["jupyter", "notebook", \
     "--no-browser", \
     "--ip=0.0.0.0", \
     "--port=8888", \
     "--allow-root", \
     "--ServerApp.token=workshop", \
     "--ServerApp.password=", \
     "--ServerApp.disable_check_xsrf=True", \
     "--notebook-dir=/workspace"]
