---
title: DeepFace AI Detection
sdk: docker
app_port: 7860
---

# DeepFace AI Detection

This FastAPI app provides face attribute analysis, face comparison, and deepfake detection. The public Docker deployment opens the dashboard directly and processes uploaded images on the server.

## Run the Docker image locally

```sh
docker build -t deepface-ai-detection .
docker run --rm -p 127.0.0.1:7860:7860 deepface-ai-detection
```

Open http://localhost:7860. The first face analysis or comparison request may take longer while DeepFace downloads model weights.
