import streamlit as st
from ultralytics import YOLO
import numpy as np
import cv2
from PIL import Image

# ------------- CONFIG -------------
MODEL_PATH = "weights/best.pt"
CONF_THRESHOLD = 0.5
VIOLATION_CLASSES = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}
# ----------------------------------

st.set_page_config(
    page_title="WorkGuardAI",
    page_icon="🦺",
    layout="centered"
)


@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


st.title("🦺 WorkGuardAI")
st.subheader("Construction Site PPE Violation Detection")
st.markdown("Upload a construction site image to detect PPE violations in real time.")
st.divider()

model = load_model()

uploaded_file = st.file_uploader(
    "Upload a construction site image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Original Image**")
        st.image(image, use_column_width=True)

    with st.spinner("Detecting PPE violations..."):
        img_np = np.array(image)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        results = model(img_bgr, conf=CONF_THRESHOLD, verbose=False)
        result = results[0]

        detections = []
        violations = []

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                confidence = round(float(box.conf[0]), 3)
                detections.append({"class": class_name, "confidence": confidence})
                if class_name in VIOLATION_CLASSES:
                    violations.append(class_name)

        annotated_bgr = result.plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    # Show annotated image
    with col2:
        st.markdown("**Detections**")
        st.image(annotated_rgb, use_column_width=True)

    st.divider()

    # Show metrics
    total = len(detections)
    v_count = len(violations)
    unique_violations = sorted(set(violations))

    col3, col4, col5 = st.columns(3)
    with col3:
        st.metric("Total Detections", total)
    with col4:
        st.metric("Violations Found", v_count)
    with col5:
        safety = "🔴 UNSAFE" if v_count > 0 else "🟢 SAFE"
        st.metric("Site Status", safety)

    # Show violations
    if unique_violations:
        st.error(f"⚠️ Violations Detected: {', '.join(unique_violations)}")
    else:
        st.success("✅ No PPE violations detected!")

    # Detailed detection list
    with st.expander("See all detections"):
        for d in detections:
            st.write(f"- {d['class']}: {d['confidence']:.1%}")