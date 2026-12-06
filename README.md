---
title: DeepFace AI
emoji: 🐠
colorFrom: blue
colorTo: pink
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# DeepFace AI Detection

The Gradio app exposes the repository's three inference tools. DeepFace powers face attribute analysis and face comparison. The included PyTorch model scores images for signs of a deepfake.

## Run locally

```sh
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed by Gradio. The first face analysis or comparison may take longer while DeepFace downloads model weights.
