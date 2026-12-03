from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
import torch
from torchvision import transforms
from transformers import Dinov2ForImageClassification

st.set_page_config(
    page_title="Skin Lesion Model Demo",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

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
st.markdown(
    """
    <style>
    :root {
        --herb-ink: #27382c;
        --herb-green: #456848;
        --herb-soft: #e6eee4;
        --yogurt: #f4f8f4;
        --yogurt-warm: #edf3ed;
        --herb-line: #a7b6a5;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, #e8f0e7 0, transparent 38%),
            linear-gradient(140deg, #f4f8f4 0%, #eef4ee 55%, #f4f8f4 100%);
        color: var(--herb-ink);
        font-size: 1.1rem;
    }
    .block-container {
        max-width: 1120px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--yogurt);
        border-color: var(--herb-line);
        border-radius: 18px;
        box-shadow: 0 10px 24px rgba(44, 66, 46, 0.08);
    }
    h1 {
        color: #26392b;
        font-size: clamp(2.5rem, 5vw, 3.4rem) !important;
        letter-spacing: -0.035em;
        line-height: 1.15 !important;
        margin-bottom: 0.55rem !important;
    }
    h2, h3 {
        color: #304a35;
        letter-spacing: -0.015em;
    }
    [data-testid="stMarkdownContainer"] {
        font-size: 1.08rem;
        line-height: 1.6;
    }
    [data-testid="stWidgetLabel"] p,
    [data-testid="stCaptionContainer"] {
        color: #3f5142;
        font-size: 1rem !important;
        line-height: 1.5;
    }
    .hero-kicker, .section-kicker, .prediction-kicker {
        color: #3f6245;
        font-size: 0.98rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .hero-copy {
        color: #3f5142;
        font-size: 1.2rem;
        line-height: 1.65;
        margin: 0 0 1.5rem;
        max-width: 780px;
    }
    [data-testid="stFileUploader"] {
        background: var(--yogurt-warm);
        border: 2px dashed #8ca18a;
        border-radius: 16px;
        padding: 1.2rem;
    }
    [data-testid="stFileUploader"] section {
        border: 0;
    }
    [data-testid="stMetric"] {
        background: var(--herb-soft);
        border: 1px solid #b5c5b2;
        border-radius: 14px;
        padding: 1rem 1.1rem;
    }
    [data-testid="stMetricLabel"] {
        color: #3f5142;
        font-size: 1rem;
    }
    [data-testid="stMetricValue"] {
        color: #26392b;
        font-size: 2rem;
    }
    [data-testid="stProgress"] > div > div {
        background-color: var(--herb-green);
    }
    [data-testid="stAlert"] {
        background: var(--herb-soft);
        border: 1px solid #8ca18a;
        border-radius: 14px;
        color: var(--herb-ink);
        font-size: 1.08rem;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] strong {
        color: #000000 !important;
    }
    [data-testid="stExpander"] {
        background: var(--yogurt);
        border: 1px solid var(--herb-line);
        border-radius: 16px;
    }
    [data-testid="stFileUploader"] button {
        background: var(--herb-green);
        border-color: var(--herb-green);
        border-radius: 12px;
        color: var(--yogurt);
        font-size: 1.05rem;
        font-weight: 700;
        min-height: 3rem;
        padding: 0.5rem 1.1rem;
    }
    button:focus-visible,
    input:focus-visible {
        outline: 3px solid #26392b;
        outline-offset: 3px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero-kicker">HAM10000 · Educational model test</div>',
    unsafe_allow_html=True,
)
st.title("Skin lesion image demo")
st.markdown(
    '<p class="hero-copy">Try this research model with a dermoscopic-style '
    'close-up and see how it scores seven image categories.</p>',
    unsafe_allow_html=True,
)
st.warning(
    "**Important:** This tool is only for education and testing this model. "
    "It is designed for dermoscopic images like those used during model "
    "development. Regular skin photos, including phone snapshots, can produce "
    "false or misleading classifications. Do not use results to check a health "
    "concern or make care decisions."
)

with st.container(border=True):
    st.markdown(
        '<div class="section-kicker">Simple, step-by-step</div>',
        unsafe_allow_html=True,
    )
    st.subheader("How to try the model")
    st.markdown(
        "**1. Choose** a dermoscopic-style close-up image.\n\n"
        "**2. Select** a JPG or PNG file below.\n\n"
        "**3. Review** the scores as an educational model test only."
    )
    uploaded_file = st.file_uploader(
        "Step 2 — Select an image file",
        type=["jpg", "jpeg", "png"],
        help="Choose a JPG or PNG. Ordinary skin photos may be classified incorrectly.",
    )

if uploaded_file is not None:
    try:
        with Image.open(uploaded_file) as uploaded_image:
            image = ImageOps.exif_transpose(uploaded_image).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("This file could not be opened as an image. Please try a JPG or PNG.")
        st.stop()

    image_column, result_column = st.columns([0.9, 1.1], gap="large")

    with image_column:
        with st.container(border=True):
            st.markdown(
                '<div class="section-kicker">Your image</div>',
                unsafe_allow_html=True,
            )
            st.image(image, use_container_width=True)
            st.caption(f"{image.width} × {image.height} pixels")

    with result_column:
        with st.container(border=True):
            st.markdown(
                '<div class="section-kicker">Model output</div>',
                unsafe_allow_html=True,
            )
            with st.spinner("Analyzing image..."):
                pixel_values = preprocess_image(image)

                with torch.inference_mode():
                    logits = model(pixel_values=pixel_values).logits
                    probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

                pred_idx = int(probs.argmax())
                pred_key = CLASS_KEYS[pred_idx]
                pred_full_name = ham10000_label_names[pred_key]
                confidence = float(probs[pred_idx]) * 100

            st.markdown(
                f'<div class="prediction-kicker">Top prediction · {pred_key.upper()}</div>'
                f'<h3>{pred_full_name}</h3>',
                unsafe_allow_html=True,
            )
            st.metric("Top-class score (not certainty)", f"{confidence:.1f}%")
            st.caption(
                "This is a model score, not a medical confidence level or diagnosis."
            )
            st.markdown("**Class probabilities**")

            ranked_indices = sorted(
                range(len(CLASS_KEYS)),
                key=lambda index: probs[index],
                reverse=True,
            )
            for index in ranked_indices:
                class_key = CLASS_KEYS[index]
                probability = float(probs[index])
                st.caption(
                    f"{class_key.upper()} · {ham10000_label_names[class_key]} "
                    f"— {probability * 100:.1f}%"
                )
                st.progress(probability)

with st.expander("What this model can and cannot do"):
    st.markdown(
        "\n".join(
            f"- **{key.upper()}** — {name}"
            for key, name in ham10000_label_names.items()
        )
    )
    st.warning(
        "For educational and research demonstration only. This model is not a "
        "medical device and cannot diagnose skin conditions. Consult a qualified "
        "healthcare professional about medical concerns."
    )