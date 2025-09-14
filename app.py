import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# ===============================
# STEP 1: Build the Model (Safe Version)
# ===============================
def build_model(num_classes=2, img_size=224):
    # Pre-trained ResNet50 base (imagenet), no top layers
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3)
    )
    base_model.trainable = False  # Freeze base model

    # Custom Dense layers
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax")
    ])
    return model

# ===============================
# STEP 2: Load Model (No custom weights)
# ===============================
@st.cache_resource
def load_model_safely():
    model = build_model(num_classes=2, img_size=224)
    return model

model = load_model_safely()
class_names = ["Bell Pepper", "Chili Pepper"]

# ===============================
# STEP 3: Preprocess Image
# ===============================
def preprocess_image(img):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.resnet50.preprocess_input(img_array)
    return img_array

# ===============================
# STEP 4: Streamlit UI
# ===============================
st.markdown(
    """
    <div style="text-align: center; padding: 20px;">
        <h1 style='color: darkgreen;'>🌶️ Pepper Classifier</h1>
        <h3 style='color: red;'>Custom CNN</h3>
        <p style='font-size: 18px;'>Upload an image of a bell pepper or chili pepper and the model will predict its type.</p>
    </div>
    """,
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    
    st.markdown("<div style='text-align: center; padding: 10px; border: 1px solid #ddd; border-radius: 10px;'>", unsafe_allow_html=True)
    st.image(img, caption="Uploaded Image", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Predict
    if model:
        img_array = preprocess_image(img)
        preds = model.predict(img_array)
        result = class_names[np.argmax(preds)]
        confidence = np.max(preds) * 100

        st.markdown(
            f"""
            <div style="text-align: center; margin-top: 20px; padding: 15px; border-radius: 15px; background-color: #f0f8ff; border: 2px solid #90ee90;">
                <h2>🔮 Prediction: <span style='color: darkgreen;'>{result}</span></h2>
                <p style='font-size: 18px;'>Confidence: <strong>{confidence:.2f}%</strong></p>
            </div>
            """,
            unsafe_allow_html=True
        )
