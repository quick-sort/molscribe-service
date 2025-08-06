from python:3.11
WORKDIR /app
ENV PYTHONPATH=/app

RUN apt update && \
    apt install -y curl && \
    pip install poetry

ADD . /app
RUN mkdir -p /root/.cache/torch/hub/checkpoints && \
    cd /root/.cache/torch/hub/checkpoints && \
    wget -O /root/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth https://download.pytorch.org/models/resnet50-0676ba61.pth && \
    mkdir -p /root/.EasyOCR/model && \
    cd /root/.EasyOCR/model && \
    wget -O /root/.EasyOCR/model/craft.zip https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip && \
    unzip craft.zip  && \
    wget -O english.zip https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip && \
    unzip english.zip

RUN cd /app && \
    POETRY_VIRTUALENVS_CREATE=false poetry install --no-root  && \
    python -c "from huggingface_hub import hf_hub_download;hf_hub_download('Ozymandias314/MolDetectCkpt', 'best_hf.ckpt'); hf_hub_download('yujieq/MolScribe', 'swin_base_char_aux_1m.pth')"

HEALTHCHECK CMD curl --fail http://localhost:8000/docs/
CMD ["uvicorn", "main:app", "--port", "8000", "--host", "0.0.0.0"]
