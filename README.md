# 🌿 LeafLens — Plant Disease Classifier

AI-powered plant disease detection using ResNet18 + Grad-CAM, built with PyTorch and Streamlit.

## Classes
Detects 8 conditions across tomato, potato, and pepper leaves:
- Pepper Bell — Bacterial Spot / Healthy
- Potato — Early Blight / Late Blight
- Tomato — Early Blight / Late Blight / Leaf Mold / Septoria Leaf Spot

## Stack
- Model: ResNet18 (fine-tuned, 2-stage training)
- Explainability: Grad-CAM heatmaps
- UI: Streamlit
- Device: PyTorch MPS (M1 Mac)

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
