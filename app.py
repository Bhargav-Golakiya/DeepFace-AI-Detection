from contextlib import contextmanager
import logging
from pathlib import Path

import gradio as gr
import spaces
import torch
from starlette.datastructures import Headers, UploadFile

from main import analyze_face, predict_deepfake, verify_faces

logger = logging.getLogger(__name__)


@contextmanager
def uploaded_image(path):
    if path is None:
        raise gr.Error("Upload an image before running the tool.")
    with open(path, "rb") as image:
        yield UploadFile(image, filename="upload.png", headers=Headers({"content-type": "image/png"}))


def inference_result(response, key):
    if not response["success"]:
        logger.warning("Face inference failed: %s", response.get("error"))
        raise gr.Error("The model could not process the image. Try a clear face photo.")
    return response[key]


async def analyze(path):
    with uploaded_image(path) as image:
        return inference_result(await analyze_face(image), "results")


async def verify(first_path, second_path):
    with uploaded_image(first_path) as first_image, uploaded_image(second_path) as second_image:
        result = inference_result(await verify_faces(first_image, second_image), "result")
    return {
        "Match": result["verified"],
        "Distance": result["distance"],
        "Match threshold": result["threshold"],
    }


@spaces.GPU(duration=30)
def score_on_gpu(content):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return predict_deepfake(content, device)


def detect(path):
    if path is None:
        raise gr.Error("Upload an image before running the tool.")
    try:
        content = Path(path).read_bytes()
        try:
            result = score_on_gpu(content)
        except Exception as error:
            logger.warning("GPU scoring failed, retrying on CPU: %s", error)
            result = predict_deepfake(content, torch.device("cpu"))
    except Exception as error:
        logger.exception("Deepfake inference failed")
        raise gr.Error("The model could not process the image. Try a clear face photo.") from error
    label = result["label"]
    other_label = "real" if label == "fake" else "fake"
    return {label: result["confidence"], other_label: 1 - result["confidence"]}


with gr.Blocks(title="DeepFace AI Detection", delete_cache=(3600, 3600)) as demo:
    gr.Markdown(
        "# DeepFace AI Detection\n"
        "Analyze face attributes, compare two face photos, or check a photo for signs of a deepfake. "
        "Images are uploaded to the server for processing."
    )

    with gr.Tab("Analyze attributes"):
        analysis_image = gr.Image(label="Face photo", sources=["upload"], type="filepath", format="png")
        analysis_button = gr.Button("Analyze face", variant="primary")
        analysis_output = gr.JSON(label="Face attributes")
        analysis_button.click(analyze, analysis_image, analysis_output, api_name="analyze", concurrency_id="inference")

    with gr.Tab("Compare faces"):
        with gr.Row():
            first_face = gr.Image(label="First face", sources=["upload"], type="filepath", format="png")
            second_face = gr.Image(label="Second face", sources=["upload"], type="filepath", format="png")
        verify_button = gr.Button("Compare faces", variant="primary")
        verify_output = gr.JSON(label="Comparison")
        verify_button.click(verify, [first_face, second_face], verify_output, api_name="verify", concurrency_id="inference")

    with gr.Tab("Detect deepfake"):
        detection_image = gr.Image(label="Image to check", sources=["upload"], type="filepath", format="png")
        detection_button = gr.Button("Check image", variant="primary")
        detection_output = gr.Label(label="Model scores", num_top_classes=2)
        detection_button.click(detect, detection_image, detection_output, api_name="detect", concurrency_id="inference")

if __name__ == "__main__":
    demo.queue(max_size=12).launch()
