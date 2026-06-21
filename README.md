# 🌿 LeafLens — Plant Disease Classifier

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://leaflens-zpwfqsvaczy5qgsrqwvjmt.streamlit.app)

AI-powered plant disease detection using ResNet18 + Grad-CAM, built with PyTorch and Streamlit.

## 🎯 Results
| Metric | Score |
|---|---|
| Test Accuracy | 98.3% |
| Test F1 | 98.3% |

## 🌱 Supported Classes
| Plant | Condition |
|---|---|
| Pepper | Bacterial Spot, Healthy |
| Potato | Early Blight, Late Blight |
| Tomato | Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot |

## 🛠 Stack
- **Model:** ResNet18 (2-stage transfer learning, ImageNet pretrained)
- **Explainability:** Grad-CAM heatmaps
- **UI:** Streamlit
- **Weights:** Hosted on [Hugging Face](https://huggingface.co/Vishalshishodia/leaflens)
- **Device:** PyTorch MPS (M1 Mac) / CPU (cloud)

## 🚀 Run Locally
```bash
git clone https://github.com/vishishodia/leaflens.git
cd leaflens
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Project Structure
leaflens/

├── app.py                        # Streamlit app

├── LeafLens_Training_Fixed.ipynb # Training notebook

├── requirements.txt

└── outputs/

├── class_names.txt

├── reports/                  # Metrics, confusion matrix, plots

└── gradcam/                  # Grad-CAM sample outputs

## 👤 Built by
Vee · B.Tech CSE (AI/ML) · IMSEC, Ghaziabad · 2027
