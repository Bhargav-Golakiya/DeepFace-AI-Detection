FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    DEEPFACE_PUBLIC_DEMO=1 \
    PORT=7860

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements.txt

COPY main.py custom_deepfake_model_torch.pth ./
COPY static/app.html static/app.js static/styles.css static/favicon.ico ./static/

USER app
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port \"$PORT\""]
