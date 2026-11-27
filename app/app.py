import os

import json
import time
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet50
from PIL import Image

# ============================================================
# ADAPT-WILD CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT = Path(os.environ.get("ADAPT_WILD_CHECKPOINT", ROOT / "models" / "CCT_baseline_resnet50_best.pth"))
CLASS_MAPPING = ROOT / "species_classifier" / "configs" / "CCT_species_class_mapping.json"

NUM_CLASSES = 11
INPUT_SIZE = 224
ROUTING_THRESHOLD = 0.90

COMMON_NAMES = {
    "bos taurus": "Cattle",
    "canis familiaris": "Domestic Dog",
    "canis latrans": "Coyote",
    "didelphis virginiana": "Virginia Opossum",
    "felis catus": "Domestic Cat",
    "lynx rufus": "Bobcat",
    "procyon lotor": "Raccoon",
    "puma concolor": "Puma",
    "sus scrofa": "Wild Boar",
    "taxidea taxus": "American Badger",
    "urocyon cinereoargenteus": "Gray Fox"
}

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ADAPT-Wild | Wildlife AI",
    page_icon="🦊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM DESIGN
# ============================================================

st.markdown("""
<style>
.stApp {
    background-color: #F7F9F7;
    color: #26352D;
}
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
}
.hero {
    padding: 30px;
    border-radius: 18px;
    background: linear-gradient(120deg, #E6F2E9, #D4E8DA);
    margin-bottom: 25px;
    border: 1px solid #C8DDCE;
}
.hero h1 {
    color: #174D35;
    font-size: 38px;
    margin-bottom: 8px;
}
.hero p {
    color: #385B48;
    font-size: 16px;
}
.result-card {
    background: #FFFFFF;
    border: 1px solid #D6E5DA;
    border-radius: 15px;
    padding: 22px;
    margin: 10px 0;
}
.small-muted {
    color: #607568;
    font-size: 13px;
}
h1, h2, h3, h4 { color: #174D35; }
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DCE8DF;
    border-radius: 12px;
    padding: 14px;
}
.stButton > button {
    background: #176B45;
    color: white;
    border: 0;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD CLASS MAPPING
# ============================================================

if not CLASS_MAPPING.exists():
    st.error(f"Class mapping not found: {CLASS_MAPPING}")
    st.stop()

with open(CLASS_MAPPING, "r") as f:
    mapping = json.load(f)

ID_TO_CLASS = mapping["id_to_class"]

# ============================================================
# LOAD RESNET-50
# ============================================================

@st.cache_resource
def load_model():

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    state = checkpoint["model_state"]

    # Handle checkpoints saved with DataParallel
    state = {
        key.replace("module.", "", 1): value
        for key, value in state.items()
    }

    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    return model, device, checkpoint

try:
    model, device, checkpoint = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# ============================================================
# YOLO OBJECT DETECTOR (INDEPENDENT IMAGE-REVIEW FEATURE)
# ============================================================

@st.cache_resource
def load_yolo_detector():
    # Downloads the pretrained COCO YOLOv8 Nano weights on first use.
    from ultralytics import YOLO
    return YOLO(str(ROOT / "detection" / "yolo" / "yolov8n.pt"))


YOLO_ANIMAL_CLASSES = {
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe"
}


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

# Standard ImageNet normalization.
# Confirm this against the original training transforms before
# treating uploaded-image predictions as fully validated.

transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(INPUT_SIZE),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ============================================================
# INFERENCE
# ============================================================

def predict_species(image):

    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    start = time.perf_counter()

    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    elapsed = time.perf_counter() - start

    top_values, top_indices = torch.topk(
        probabilities, k=5
    )

    results = []

    for score, index in zip(
        top_values.cpu().tolist(),
        top_indices.cpu().tolist()
    ):
        scientific = ID_TO_CLASS[str(index)]

        results.append({
            "scientific": scientific,
            "common": COMMON_NAMES.get(scientific, scientific),
            "confidence": score
        })

    return results, elapsed

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("# 🦊 ADAPT-Wild")
st.sidebar.caption("AI-powered wildlife monitoring")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Home",
        "📷 Detect Species",
        "📊 Research Performance",
        "ℹ️ About Project"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### MODEL INFORMATION")
st.sidebar.write("**Architecture:** ResNet-50")
st.sidebar.write("**Dataset:** Caltech Camera Traps")
st.sidebar.write("**Species classes:** 11")
st.sidebar.write("**Input size:** 224 × 224")
st.sidebar.write("**Checkpoint:** Best validation model")
st.sidebar.write(f"**Device:** {device}")

st.sidebar.caption("ADAPT-Wild | CCT Experiment")

# ============================================================
# HOME
# ============================================================

if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <h1>🦊 ADAPT-Wild</h1>
        <p>
        Adaptive Wildlife Detection and Species Classification
        using Camera-Trap Images
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.title("Wildlife Intelligence Platform")

    st.write(
        "An AI-based research platform for identifying wildlife "
        "species from camera-trap imagery using ResNet-50."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test Images", "1,730")
    c2.metric("Species Classes", "11")
    c3.metric("Baseline Accuracy", "94.16%")
    c4.metric("Temporal Accuracy", "94.75%")

    st.divider()

    left, right = st.columns([1.4, 1])

    with left:
        st.subheader("Research Pipeline")

        stages = [
            "01 | Camera-Trap Dataset",
            "02 | MegaDetector V6",
            "03 | ResNet-50 Classification",
            "04 | Confidence Analysis",
            "05 | Adaptive Routing",
            "06 | VLM Verification",
            "07 | Temporal Aggregation",
            "08 | Final Evaluation"
        ]

        for stage in stages:
            st.success(stage)

    with right:
        st.subheader("Research Highlights")

        st.markdown("""
        <div class="result-card">
            <h3>94.16%</h3>
            <p>Baseline test accuracy</p>
        </div>
        <div class="result-card">
            <h3>94.75%</h3>
            <p>Temporal aggregation accuracy</p>
        </div>
        """, unsafe_allow_html=True)

        st.warning(
            "VLM verification is blocked by the available API quota. "
            "No VLM results are reported."
        )

# ============================================================
# DETECT SPECIES
# ============================================================

elif page == "📷 Detect Species":

    st.markdown("""
    <div class="hero">
        <h1>Wildlife Species Detection</h1>
        <p>
        Upload a camera-trap animal image or animal crop
        to identify its species using the trained ResNet-50.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Upload Image")

    uploaded_file = st.file_uploader(
        "Choose a wildlife photograph",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns([1.1, 1])

        with left:
            st.image(
                image,
                caption="Uploaded wildlife image",
                use_container_width=True
            )

        with right:
            st.markdown("### Image Information")
            st.write("**Filename:**", uploaded_file.name)
            st.write("**Image dimensions:**", f"{image.width} × {image.height}")
            st.write("**Model:** ResNet-50")
            st.write("**Input size:** 224 × 224")

        # YOLO is an independent general-purpose detector for quick image review.
        st.divider()
        st.subheader("🐾 YOLO Animal Detection")
        st.caption(
            "Detects and labels general animal categories using pretrained YOLOv8. "
            "This is separate from the CCT ResNet-50 species classifier."
        )

        yolo_confidence = st.slider(
            "YOLO detection confidence",
            min_value=0.10,
            max_value=0.90,
            value=0.35,
            step=0.05,
            key="yolo_confidence"
        )

        if st.button(
            "🎯 DETECT ANIMALS WITH YOLO",
            type="primary",
            use_container_width=True,
            key="run_yolo_detection"
        ):
            try:
                with st.spinner("Loading YOLO and detecting objects..."):
                    yolo_detector = load_yolo_detector()
                    yolo_start = time.perf_counter()
                    yolo_result = yolo_detector.predict(
                        source=image,
                        conf=yolo_confidence,
                        verbose=False
                    )[0]
                    yolo_elapsed = time.perf_counter() - yolo_start

                # Ultralytics plot() returns BGR; convert to RGB for Streamlit.
                annotated = yolo_result.plot()
                annotated = annotated[:, :, ::-1]

                animal_detections = []
                all_detections = []

                if yolo_result.boxes is not None:
                    for box in yolo_result.boxes:
                        class_id = int(box.cls.item())
                        label = yolo_detector.names[class_id]
                        score = float(box.conf.item())
                        coords = [round(float(v), 1) for v in box.xyxy[0].tolist()]

                        row = {
                            "Detected name": label,
                            "Confidence": f"{score * 100:.2f}%",
                            "Bounding box (x1, y1, x2, y2)": str(coords)
                        }
                        all_detections.append(row)

                        if label.lower() in YOLO_ANIMAL_CLASSES:
                            animal_detections.append(row)

                st.markdown("#### YOLO annotated image")
                st.image(
                    annotated,
                    caption="YOLOv8 bounding boxes and detected class labels",
                    use_container_width=True
                )

                y1, y2, y3 = st.columns(3)
                y1.metric("All objects", len(all_detections))
                y2.metric("Animal detections", len(animal_detections))
                y3.metric("YOLO inference", f"{yolo_elapsed:.3f} sec")

                if animal_detections:
                    st.success("Animal detections found!")
                    st.dataframe(
                        animal_detections,
                        use_container_width=True,
                        hide_index=True
                    )
                elif all_detections:
                    st.warning(
                        "YOLO detected objects, but none belong to the "
                        "animal categories selected for this summary."
                    )
                    st.dataframe(
                        all_detections,
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.warning(
                        "No objects detected. Try lowering the confidence threshold."
                    )

                with st.expander("View every YOLO detection"):
                    if all_detections:
                        st.dataframe(
                            all_detections,
                            use_container_width=True,
                            hide_index=True
                        )
                    else:
                        st.write("No detections.")

                st.info(
                    "YOLOv8n uses COCO labels. It can identify broad categories "
                    "such as dog, cat, bird, cow, bear and elephant; it does not "
                    "distinguish all 11 CCT species (for example, coyote vs. gray fox)."
                )

            except ImportError:
                st.error(
                    "Ultralytics is not installed. In a Colab cell, run: "
                    "!pip install -q ultralytics"
                )
            except Exception as e:
                st.error(f"YOLO detection failed: {e}")

        st.divider()

        if st.button(
            "🔍 ANALYZE WILDLIFE IMAGE",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analyzing image with ResNet-50..."):

                results, elapsed = predict_species(image)

            best = results[0]
            confidence = best["confidence"]

            st.divider()
            st.subheader("Species Identification Result")

            result_left, result_right = st.columns(2)

            with result_left:
                st.markdown(
                    f"""
                    <div class="result-card">
                        <p class="small-muted">PREDICTED SPECIES</p>
                        <h2>{best['common']}</h2>
                        <p><i>{best['scientific']}</i></p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with result_right:
                st.markdown(
                    f"""
                    <div class="result-card">
                        <p class="small-muted">MODEL CONFIDENCE</p>
                        <h2>{confidence * 100:.2f}%</h2>
                        <p>Raw softmax confidence</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.subheader("Adaptive Routing Decision")

            if confidence >= ROUTING_THRESHOLD:
                st.success(
                    "LOCAL_CONFIDENT — Prediction meets the "
                    "configured 0.90 confidence threshold."
                )
            else:
                st.warning(
                    "REQUIRES_VERIFICATION — Prediction is below "
                    "the configured 0.90 confidence threshold."
                )

            st.caption(
                "This is a confidence-based routing decision. "
                "It does not mean that VLM verification was performed."
            )

            st.subheader("Top-5 Species Predictions")

            for i, item in enumerate(results, 1):

                st.write(
                    f"**{i}. {item['common']}** "
                    f"({item['scientific']}) — "
                    f"{item['confidence'] * 100:.2f}%"
                )

                st.progress(
                    min(max(item["confidence"], 0.0), 1.0)
                )

            st.info(
                f"Model inference time: {elapsed:.4f} seconds"
            )

            st.caption(
                "This ResNet-50 result is a separate whole-image species "
                "classification output. YOLO animal detection is available "
                "above and provides bounding boxes with general COCO labels."
            )

            st.warning(
                "For meaningful results, upload an animal crop similar "
                "to the CCT training crops. Full-scene photographs may "
                "contain background information that affects classification."
            )

    else:
        st.info(
            "Upload a wildlife image to begin species classification."
        )

# ============================================================
# RESEARCH PERFORMANCE
# ============================================================

elif page == "📊 Research Performance":

    st.title("Research Performance")

    st.subheader("Baseline ResNet-50 Test Results")

    c1, c2, c3 = st.columns(3)

    c1.metric("Accuracy", "94.16%")
    c2.metric("Macro F1", "72.28%")
    c3.metric("Weighted F1", "93.99%")

    st.divider()

    st.subheader("Temporal Aggregation")

    c1, c2 = st.columns(2)

    c1.metric("Frame Accuracy", "94.16%")
    c2.metric(
        "Sequence Accuracy",
        "94.75%",
        delta="+0.59 percentage points"
    )

    st.write(
        "The temporal results use the saved CCT test evaluation. "
        "Majority voting and confidence-weighted voting both "
        "achieved 94.75%."
    )

    st.divider()

    st.subheader("Confidence Calibration")

    c1, c2, c3 = st.columns(3)

    c1.metric("Temperature", "0.732452")
    c2.metric("ECE Before", "0.0825")
    c3.metric("ECE After", "0.0219")

    st.write(
        "Temperature scaling improved calibration metrics "
        "without changing classification accuracy."
    )

    st.divider()

    st.subheader("Research Limitations")

    st.warning(
        "VLM verification was blocked by the free-tier API quota. "
        "No VLM verification results are included."
    )

    st.info(
        "Adaptive routing threshold analysis was performed on "
        "validation data. It must not be interpreted as a test-set "
        "accuracy improvement."
    )

# ============================================================
# ABOUT PROJECT
# ============================================================

elif page == "ℹ️ About Project":

    st.title("About ADAPT-Wild")

    st.write("""
    ADAPT-Wild is a research project focused on adaptive wildlife
    detection and species classification using camera-trap imagery.

    The project uses the Caltech Camera Traps dataset and a
    ResNet-50 species classifier trained across 11 species classes.
    """)

    st.subheader("Experiment Configuration")

    details = {
        "Dataset": "Caltech Camera Traps (CCT)",
        "Architecture": "ResNet-50",
        "Pretrained Weights": "ImageNet-1K V2",
        "Input Size": "224 × 224",
        "Number of Classes": 11,
        "Training Samples": 12909,
        "Validation Samples": 2767,
        "Test Samples": 1730,
        "Random Seed": 20260928,
        "Routing Threshold": 0.90
    }

    for key, value in details.items():
        st.write(f"**{key}:** {value}")

    st.divider()

    st.subheader("Species Supported")

    for index in range(NUM_CLASSES):
        scientific = ID_TO_CLASS[str(index)]
        common = COMMON_NAMES.get(scientific, scientific)
        st.write(f"{index + 1}. {common} — *{scientific}*")

    st.divider()

    st.caption(
        "ADAPT-Wild | Caltech Camera Traps Research Experiment"
    )
