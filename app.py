from pathlib import Path

from PIL import Image, ImageOps
import streamlit as st
import torch
from torchvision import transforms
from transformers import Dinov2ForImageClassification

st.set_page_config(page_title="Skin Lesion Classifier", layout="centered")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASS_KEYS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

ham10000_label_names = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}


@st.cache_resource
def load_my_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = (
        Path(__file__).resolve().parent
        / "model_weights"
        / "model_weights_best.pth"
    )

    model = Dinov2ForImageClassification.from_pretrained(
        "facebook/dinov2-base",
        num_labels=len(CLASS_KEYS),
        ignore_mismatched_sizes=True,
    )

    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    return model, device


model, device = load_my_model()

val_aug = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def preprocess_image(image: Image.Image) -> torch.Tensor:
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB").resize((224, 224), resample=Image.Resampling.BICUBIC)
    tensor = val_aug(image).unsqueeze(0)
    return tensor.to(device)


# --- Streamlit UI ---
st.title("HAM10000 Skin Lesion Classifier")
st.caption("For educational and research demonstration only — not a medical diagnosis.")

uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    with Image.open(uploaded_file) as img:
        image = img.copy()

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    with col2:
        with st.spinner("Classifying..."):
            pixel_values = preprocess_image(image)

            with torch.inference_mode():
                logits = model(pixel_values=pixel_values).logits
                probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

            pred_idx = int(probs.argmax())
            pred_key = CLASS_KEYS[pred_idx]
            pred_full_name = ham10000_label_names[pred_key]
            confidence = probs[pred_idx] * 100

        st.success(f"**{pred_key.upper()}**: {pred_full_name}")
        st.metric("Confidence", f"{confidence:.2f}%")

        st.write("**Probability Breakdown:**")
        chart_data = {
            f"{CLASS_KEYS[i].upper()}": float(probs[i])
            for i in range(len(CLASS_KEYS))
        }
        st.bar_chart(chart_data)