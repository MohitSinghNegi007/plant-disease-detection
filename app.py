"""Web demo: upload a leaf photo, get the predicted disease, a Grad-CAM heatmap and care tips.

    python app.py
"""
from pathlib import Path

import gradio as gr

from src.disease_info import get_info
from src.model import pretty_name
from src.predict import Predictor

LOW_CONFIDENCE = 0.6

predictor = Predictor()


def analyze(image):
    if image is None:
        return {}, None, ""
    preds = predictor.predict(image, top_k=3)
    top_class, top_prob = preds[0]

    text = f"### {pretty_name(top_class)} ({top_prob:.1%})\n\n{get_info(top_class)}"
    if top_prob < LOW_CONFIDENCE:
        text = ("> **Low confidence.** The model was trained on single leaves on a plain background; "
                "try a closer, well-lit photo of one leaf.\n\n" + text)
    return {pretty_name(c): p for c, p in preds}, predictor.explain(image), text


examples_dir = Path(__file__).parent / "examples"
examples = sorted(str(p) for p in examples_dir.glob("*.jpg")) if examples_dir.exists() else None

demo = gr.Interface(
    fn=analyze,
    inputs=gr.Image(type="pil", label="Leaf photo"),
    outputs=[
        gr.Label(num_top_classes=3, label="Prediction"),
        gr.Image(label="Grad-CAM: where the model looked"),
        gr.Markdown(),
    ],
    title="Plant Disease Detection",
    description="EfficientNet-B0 fine-tuned on PlantVillage (38 classes, 14 crops). "
                "Upload a photo of a single leaf.",
    examples=examples,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
