# 🌿 Plant Disease Detection with Transfer Learning

Detects **38 classes of plant disease across 14 crops** from a single leaf photo, using **EfficientNet-B0** fine-tuned on the PlantVillage dataset. It explains each prediction with a **Grad-CAM** heatmap and gives short care tips through a **Gradio** web app.

![Gradio demo](reports/demo.png)

*The app on a real outdoor photo, not from the dataset. The model has only seen single leaves on a plain background, so it reports low confidence (41%) and shows a warning instead of a confident wrong answer. See [Limitations](#limitations).*

## Results

| Model | Test accuracy | Macro F1 | Training time (RTX 2050) |
|---|---|---|---|
| Simple CNN (from scratch, baseline) | 97.24% | 0.961 | ~17 min |
| **EfficientNet-B0 (transfer learning)** | **99.67%** | **0.994** | ~31 min |

The numbers come from a stratified 70 / 15 / 15 split (38,013 / 8,146 / 8,146 images). The test set is never used during training. Transfer learning cut the error rate from 2.8% to 0.3%, roughly **8× fewer mistakes**.

![training curves](reports/plant_disease_effnet_b0_curves.png)

Train and validation accuracy rise together, so the model isn't overfitting. Validation accuracy jumps from 93% to 99% at epoch 3, which is when the backbone is unfrozen for fine-tuning.

### Error analysis

![misclassified test images](reports/plant_disease_effnet_b0_misclassified.png)

- The most common confusion is **Corn Northern Leaf Blight vs. Cercospora / Gray leaf spot**. Both cause long tan lesions on maize leaves, and they're hard to tell apart even by eye.
- **Potato healthy** is the weakest class (F1 0.95). It has only 152 images in total, the fewest of any class.
- **The dataset has some label noise.** One "Cherry healthy" test image is actually a photo of grass, so a small part of the remaining error comes from wrong labels, not from the model.

The full per-class report is in [reports/](reports/), along with the confusion matrix.

## How it works

1. **Data.** About 54,000 leaf images from PlantVillage (color version), split with stratification so every class keeps its proportions.
2. **Augmentation.** Random crops, flips, rotation and colour jitter, so the model generalises beyond the exact training photos.
3. **Transfer learning in two phases.**
   - Phase 1: the ImageNet-pretrained backbone is frozen and only a new classification head is trained.
   - Phase 2: the whole network is unfrozen and fine-tuned with a 10× smaller learning rate and cosine decay.
4. **Training tricks.** Mixed precision (fits a 4 GB GPU), label smoothing, AdamW, and the best checkpoint is kept by validation accuracy.
5. **Explainability.** Grad-CAM on the last convolutional block shows which leaf regions drove the prediction.

## Limitations

PlantVillage photos are single leaves on a plain background taken under lab conditions. Accuracy on real field photos (cluttered backgrounds, several leaves, different lighting) is noticeably lower. Collecting field images or adding background augmentation would be the next step.

## Project structure

```
plant-disease-cnn/
├── app.py               # Gradio web demo
├── src/
│   ├── config.py        # paths and constants
│   ├── data.py          # stratified split, augmentation, DataLoaders
│   ├── model.py         # EfficientNet-B0 + baseline CNN
│   ├── train.py         # two-phase training loop
│   ├── evaluate.py      # test metrics, confusion matrix, misclassified images
│   ├── predict.py       # single-image prediction (CLI + Predictor class)
│   ├── gradcam.py       # Grad-CAM explanations
│   └── disease_info.py  # descriptions and care tips per disease
├── models/              # trained checkpoint
└── reports/             # metrics and plots
```

## Run it yourself

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU
pip install -r requirements.txt
```

**Dataset:** download [PlantVillage from Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) and copy its `color` folder to `data/color/`.

```bash
python -m src.train --limit-per-class 50 --epochs 2      # quick check that everything works
python -m src.train                                       # full training
python -m src.train --arch simple_cnn --out models/baseline_cnn.pt --epochs 8   # baseline
python -m src.evaluate                                    # test-set report
python -m src.evaluate --checkpoint models/baseline_cnn.pt
python -m src.predict path/to/leaf.jpg --gradcam reports/gradcam.png
python app.py                                             # web app at http://127.0.0.1:7860
```

## Tech stack
Python · PyTorch · torchvision · scikit-learn · Matplotlib · Gradio

## Acknowledgements
Dataset: Hughes, D. P. & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060.

> The care tips are general information, not agronomic advice.
