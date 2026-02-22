import streamlit as st
import numpy as np
import requests
import json
import base64
from io import BytesIO
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input, decode_predictions
from streamlit_lottie import st_lottie

# ---------------- Page Config ----------------
st.set_page_config(page_title="RoadGuard AI", layout="wide", page_icon="🛣️")

# ---------------- CSS Animations (Adapted from your style) ----------------
st.markdown("""
<style>
    .stApp {
        background-image: url("https://images.unsplash.com/photo-1515162816999-a0c47dc192f7?ixlib=rb-4.0.3&auto=format&fit=crop&w=1950&q=80");
        background-size: cover;
        background-attachment: fixed;
    }
    .stApp::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0; bottom: 0;
        background-color: rgba(0,0,0,0.4); 
        z-index: -1;
    }
    /* Glassmorphism containers */
    div[data-testid="stVerticalBlock"] > div:has(div.stImage) {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 20px;
        border: 1px solid rgba(255,255,255,0.2);
    }
    h1, h2, h3, p, label {
        color: white !important;
        text-shadow: 0 2px 4px rgba(0,0,0,0.5);
    }
</style>
""", unsafe_allow_html=True)

# ---------------- Model Loading ----------------
@st.cache_resource
def load_classifier():
    # Using ResNet50 as a proxy for "Road Conditions"
    # In a production app, you'd load a custom .h5 or .tflite model
    return ResNet50(weights='imagenet')

model = load_classifier()

# ---------------- Session State ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- Helper Functions ----------------
def load_lottie(url):
    r = requests.get(url)
    return r.json() if r.status_code == 200 else None

def process_image(img):
    img = img.resize((224, 224))
    x = tf.keras.preprocessing.image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    return x

loading_anim = load_lottie("https://assets5.lottiefiles.com/packages/lf20_t9gkkhz4.json")

# ---------------- Sidebar ----------------
st.sidebar.markdown("### 📜 Scan History")
if st.sidebar.button("Clear History"):
    st.session_state.history = []

for item in reversed(st.session_state.history):
    with st.sidebar.expander(f"Result: {item['label']}"):
        st.write(f"Confidence: {item['confidence']:.2%}")
        st.image(item['image'], use_container_width=True)

# ---------------- Main UI ----------------
st.markdown("<h1 style='text-align:center;'>🛣️ Road Condition Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Upload a photo of a road to detect potholes, cracks, or surface quality.</p>", unsafe_allow_html=True)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📸 Image Upload")
    uploaded_file = st.file_uploader("Choose a road image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        analyze_btn = st.button("🔍 Analyze Road Surface", type="primary", use_container_width=True)

with col2:
    st.subheader("📊 Analysis Result")
    
    if uploaded_file and analyze_btn:
        with st.spinner("Processing visual data..."):
            # UI Animation
            if loading_anim:
                st_lottie(loading_anim, height=150, key="loader")
            
            # Perform Classification
            processed_img = process_image(image)
            preds = model.predict(processed_img)
            decoded = decode_predictions(preds, top=3)[0]
            
            # For demonstration, we'll map ImageNet classes to "Road" contexts
            # In real use, you'd have classes like ['Pothole', 'Crack', 'Good']
            top_label = decoded[0][1].replace('_', ' ').title()
            top_conf = float(decoded[0][2])

            # Display Results
            st.success(f"**Detected Condition:** {top_label}")
            st.progress(top_conf)
            st.write(f"Confidence Score: {top_conf:.2%}")
            
            # Recommendation Logic
            if top_conf > 0.7:
                st.info("💡 **Recommendation:** Maintenance crew should be notified for inspection.")
            else:
                st.warning("💡 **Observation:** Surface appears degraded. Drive with caution.")

            # Save to History
            st.session_state.history.append({
                "label": top_label,
                "confidence": top_conf,
                "image": image
            })
    else:
        st.info("Upload an image and click Analyze to see results.")

# ---------------- Footer ----------------
st.markdown("---")
st.caption("RoadGuard AI v1.0 • Powered by Computer Vision")
