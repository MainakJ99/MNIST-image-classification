# MNIST Digit Classification using Keras and Streamlit

## Overview

This project implements a handwritten digit classifier using a Dense Neural Network trained on the MNIST dataset. The trained model is deployed via a Streamlit web application that allows users to upload or test images for digit prediction.

---

## Features

* Neural network built using TensorFlow/Keras
* Batch normalization for improved training stability
* Streamlit-based interactive UI
* Supports image upload for prediction
* Achieves ~97–98% accuracy on test data

---

## Project Structure

```
mnist-streamlit-app/
│
├── app.py                  # Streamlit application
├── model/
│   └── mnist_model.h5      # trained model
│
├── data/
│   ├── raw/                # original MNIST IDX files (not_tracked)
│   ├── test_images/        # JPG images for testing
│
├── notebooks/
│   └── mnist_classification.ipynb
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Model Details

* Input: 28×28 grayscale images (flattened to 784)
* Architecture:

  * Dense (128) + ReLU + BatchNorm
  * Dense (64) + ReLU + BatchNorm
  * Dense (10) + Softmax
* Loss: Sparse Categorical Crossentropy
* Optimizer: Adam

---

## Preprocessing Pipeline

* Convert image to grayscale
* Resize to 28×28
* Normalize pixel values (divide by 255)
* Flatten to shape (1, 784)

---

## Running the App Locally

### 1. Clone repository

```
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Run Streamlit app

```
streamlit run app.py
```

---

## Usage

* Upload a digit image (PNG/JPG)
* The model predicts the digit (0–9)
* Ensure the image resembles MNIST format (white digit on black background)

---

## Future Improvements

* Replace Dense NN with CNN for higher accuracy (~99%)
* Add drawing canvas input
* Deploy on Streamlit Cloud

---

## License

This project is for educational purposes.
