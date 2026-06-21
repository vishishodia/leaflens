import os
import json
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms, models

import streamlit as st

# ─────────────────────────────────────────────
# PATHS — work both locally and on Streamlit Cloud
# ─────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
OUTPUT_DIR   = BASE_DIR / "outputs"
MODEL_PATH   = OUTPUT_DIR / "best_resnet18_finetuned.pth"
NAMES_PATH   = OUTPUT_DIR / "class_names.txt"
METRICS_PATH = OUTPUT_DIR / "reports" / "metrics.json"
CM_PATH      = OUTPUT_DIR / "reports" / "confusion_matrix.png"

HF_MODEL_URL = (
    "https://huggingface.co/Vishalshishodia/leaflens/resolve/main/"
    "best_resnet18_finetuned.pth"
)

IMG_SIZE      = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

DISEASE_INFO = {
    "Bacterial_spot": {
        "cause": "Xanthomonas bacteria",
        "symptoms": "Small, water-soaked lesions that turn brown with yellow halos.",
        "treatment": "Copper-based bactericides, remove infected tissue, avoid overhead watering.",
    },
    "Early_blight": {
        "cause": "Alternaria solani fungus",
        "symptoms": "Dark concentric rings forming a target-board pattern on older leaves.",
        "treatment": "Fungicides (chlorothalonil/mancozeb), crop rotation, remove debris.",
    },
    "Late_blight": {
        "cause": "Phytophthora infestans (oomycete)",
        "symptoms": "Large, irregular grey-green water-soaked lesions with white mould edge.",
        "treatment": "Copper fungicides, destroy infected plants, avoid wet foliage.",
    },
    "Leaf_Mold": {
        "cause": "Passalora fulva fungus",
        "symptoms": "Pale green-yellow spots on upper surface, olive-green mould on underside.",
        "treatment": "Improve ventilation, reduce humidity, apply appropriate fungicide.",
    },
    "Septoria_leaf_spot": {
        "cause": "Septoria lycopersici fungus",
        "symptoms": "Small circular spots with dark borders and light centres on lower leaves.",
        "treatment": "Remove infected leaves, apply fungicide, avoid wetting foliage.",
    },
    "healthy": {
        "cause": "—",
        "symptoms": "No disease symptoms detected.",
        "treatment": "Continue regular care and monitoring.",
    },
}

# ─────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# ─────────────────────────────────────────────
# AUTO-DOWNLOAD MODEL FROM HUGGING FACE
# ─────────────────────────────────────────────
def ensure_model():
    if MODEL_PATH.exists():
        return
    st.info("⬇️ Downloading model weights from Hugging Face (~45 MB)...")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request
    with urllib.request.urlopen(HF_MODEL_URL) as response:
        data = response.read()
    with open(MODEL_PATH, "wb") as f:
        f.write(data)
    st.success("✅ Model downloaded.")

# ─────────────────────────────────────────────
# LOAD MODEL & CLASS NAMES (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_model_and_classes():
    ensure_model()
    with open(NAMES_PATH) as f:
        class_names = [l.strip() for l in f if l.strip()]
    num_classes = len(class_names)

    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, num_classes)
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model, class_names

@st.cache_resource
def load_cpu_model(num_classes):
    ensure_model()
    m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
    m.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    m.eval()
    for mod in m.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    return m

# ─────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────
infer_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

inv_normalize = transforms.Normalize(
    mean=[-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)],
    std=[1 / s for s in IMAGENET_STD],
)

# ─────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────
def predict(image: Image.Image, model, class_names):
    tensor = infer_transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0]
    top3_probs, top3_idxs = torch.topk(probs, 3)
    return [
        {"class": class_names[i.item()], "prob": round(p.item() * 100, 2)}
        for p, i in zip(top3_probs, top3_idxs)
    ]

# ─────────────────────────────────────────────
# GRAD-CAM (CPU, no hooks — MPS safe)
# ─────────────────────────────────────────────
def gradcam(model_cpu, img_tensor, target_class):
    img = img_tensor.unsqueeze(0).float().cpu()
    x = model_cpu.conv1(img)
    x = model_cpu.bn1(x)
    x = model_cpu.relu(x)
    x = model_cpu.maxpool(x)
    x = model_cpu.layer1(x)
    x = model_cpu.layer2(x)
    x = model_cpu.layer3(x)
    x = model_cpu.layer4(x)
    x.retain_grad()
    feat = x
    out = model_cpu.avgpool(feat)
    out = torch.flatten(out, 1)
    out = model_cpu.fc(out)
    model_cpu.zero_grad()
    out[0, target_class].backward()
    grads   = feat.grad.squeeze(0).detach()
    acts    = feat.squeeze(0).detach()
    weights = grads.mean(dim=(1, 2))
    cam = (weights[:, None, None] * acts).sum(dim=0)
    cam = torch.relu(cam).numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    return cam

def make_overlay(pil_image, cam):
    orig    = np.array(pil_image.resize((IMG_SIZE, IMG_SIZE))).astype(np.float32) / 255.0
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = np.clip(0.5 * orig + 0.5 * heatmap, 0, 1)
    return (overlay * 255).astype(np.uint8)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="LeafLens 🌿",
    page_icon="🌿",
    layout="wide",
)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("🌿 LeafLens")
    st.markdown("**Plant Disease Classifier**")
    st.markdown("ResNet18 · Transfer Learning · 8 Classes")
    st.divider()

    page = st.radio("Navigate", ["🔍 Diagnose", "📊 Model Metrics", "ℹ️ About"])

    st.divider()
    st.caption(f"Device: `{DEVICE}`")

    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            metrics = json.load(f)
        st.metric("Test Accuracy", f"{metrics['test_acc']*100:.1f}%")
        st.metric("Test F1",       f"{metrics['test_f1']*100:.1f}%")

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
try:
    model, class_names = load_model_and_classes()
    model_cpu = load_cpu_model(len(class_names))
except Exception as e:
    st.error(f"❌ Could not load model: {e}")
    st.stop()

# ─────────────────────────────────────────────
# PAGE: DIAGNOSE
# ─────────────────────────────────────────────
if page == "🔍 Diagnose":
    st.title("🔍 Diagnose a Leaf")
    st.markdown("Upload a photo of a plant leaf to detect disease.")

    uploaded = st.file_uploader(
        "Upload leaf image", type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.subheader("Uploaded Image")
            st.image(image, use_container_width=True)

        with st.spinner("Analysing..."):
            results = predict(image, model, class_names)

        top       = results[0]
        top_class = top["class"]
        top_prob  = top["prob"]
        short     = top_class.split("___")[-1]
        plant     = top_class.split("___")[0].replace("_", " ").replace(",", "")

        with col2:
            st.subheader("Diagnosis")

            if "healthy" in top_class.lower():
                st.success(f"✅ **{plant}** — Healthy")
            else:
                st.error(f"⚠️ **{plant}** — {short.replace('_', ' ')}")

            st.metric("Confidence", f"{top_prob}%")

            st.markdown("**Top-3 Predictions**")
            for r in results:
                lbl = r["class"].split("___")[-1].replace("_", " ")
                st.progress(int(r["prob"]), text=f"{lbl} — {r['prob']}%")

            info_key = next((k for k in DISEASE_INFO if k.lower() in short.lower()), "healthy")
            info = DISEASE_INFO[info_key]
            with st.expander("📋 Disease Info", expanded=True):
                st.markdown(f"**Cause:** {info['cause']}")
                st.markdown(f"**Symptoms:** {info['symptoms']}")
                st.markdown(f"**Treatment:** {info['treatment']}")

        st.divider()
        st.subheader("🔥 Grad-CAM — What the model is looking at")

        with st.spinner("Generating Grad-CAM..."):
            top_idx    = class_names.index(top_class)
            img_tensor = infer_transform(image)
            cam        = gradcam(model_cpu, img_tensor, top_idx)
            overlay    = make_overlay(image, cam)

        c1, c2, c3 = st.columns(3)
        c1.image(image.resize((IMG_SIZE, IMG_SIZE)), caption="Original",  use_container_width=True)
        c2.image((cam * 255).astype(np.uint8),       caption="Heatmap",   use_container_width=True, clamp=True)
        c3.image(overlay,                             caption="Overlay",   use_container_width=True)

        st.caption("Red/yellow regions are the areas most influential for the prediction.")

    else:
        st.info("👆 Upload a leaf image to get started.")
        with st.expander("Supported classes"):
            for c in class_names:
                plant   = c.split("___")[0].replace("_", " ").replace(",", "")
                disease = c.split("___")[-1].replace("_", " ")
                st.markdown(f"- **{plant}** → {disease}")

# ─────────────────────────────────────────────
# PAGE: MODEL METRICS
# ─────────────────────────────────────────────
elif page == "📊 Model Metrics":
    st.title("📊 Model Performance")

    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            metrics = json.load(f)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Test Accuracy", f"{metrics['test_acc']*100:.2f}%")
        col2.metric("Test F1",       f"{metrics['test_f1']*100:.2f}%")
        col3.metric("Val Accuracy",  f"{metrics['val_acc']*100:.2f}%")
        col4.metric("Val F1",        f"{metrics['val_f1']*100:.2f}%")

    st.divider()

    if CM_PATH.exists():
        st.subheader("Confusion Matrix")
        st.image(str(CM_PATH), use_container_width=True)

    curves_path = OUTPUT_DIR / "reports" / "training_curves.png"
    if curves_path.exists():
        st.subheader("Training Curves")
        st.image(str(curves_path), use_container_width=True)

    preds_path = OUTPUT_DIR / "reports" / "sample_predictions.png"
    if preds_path.exists():
        st.subheader("Sample Predictions")
        st.image(str(preds_path), use_container_width=True)

    gradcam_path = OUTPUT_DIR / "reports" / "gradcam_grid.png"
    if gradcam_path.exists():
        st.subheader("Grad-CAM Grid (from notebook)")
        st.image(str(gradcam_path), use_container_width=True)

# ─────────────────────────────────────────────
# PAGE: ABOUT
# ─────────────────────────────────────────────
elif page == "ℹ️ About":
    st.title("ℹ️ About LeafLens")
    st.markdown("""
    **LeafLens** is a plant disease classification system built with:

    | Component | Detail |
    |---|---|
    | Model | ResNet18 (pretrained on ImageNet) |
    | Training | 2-stage transfer learning |
    | Dataset | PlantVillage subset (8 classes, ~10k images) |
    | Framework | PyTorch + Streamlit |
    | Explainability | Grad-CAM visualizations |

    ### Classes
    The model can detect diseases across 3 plant types:
    - **Pepper** — Bacterial Spot, Healthy
    - **Potato** — Early Blight, Late Blight
    - **Tomato** — Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot

    ### Architecture
    - Backbone: ResNet18 (frozen in Stage 1, layer4 unfrozen in Stage 2)
    - Classifier head: Dropout(0.3) → Linear(512 → 8)
    - Loss: CrossEntropyLoss with class weights (handles imbalance)
    - Optimizer: Adam with ReduceLROnPlateau scheduler

    ### Built by
    Vee · B.Tech CSE (AI/ML) · IMSEC, Ghaziabad · 2027
    """)