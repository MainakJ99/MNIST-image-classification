import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

import streamlit as st
import tensorflow as tf

# 1. Define architecture here
def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(784,)),
        tf.keras.layers.Dense(128),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.Dense(64),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    return model

# 2. Load weights here
@st.cache_resource
def load_model():
    model = build_model()
    model.load_weights("mnist_model.weights.h5")
    return model

# 3. Use model
model = load_model()

model = load_model()

st.title("MNIST Digit Classifier")

uploaded_file = st.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("L")  # grayscale
    img = img.resize((28, 28))
    
    st.image(img, caption="Input Image", width=150)
    
    # Preprocess (must match training)
    img_array = np.array(img) / 255.0
    img_array = img_array.reshape(1, 784)   # if Dense model
    
    # Predict
    pred = model.predict(img_array)
    digit = np.argmax(pred)
    
    st.write(f"Predicted Digit: {digit}")