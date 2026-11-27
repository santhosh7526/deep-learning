import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Create a sample model with Dropout layers
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),  # Active dropout layer
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),  # Active dropout layer
    layers.Dense(10, activation='softmax')
])

# 2. Create a dummy test image (28x28 grayscale)
sample_image = np.random.rand(1, 28, 28).astype(np.float32)

print("--- 1. Problem: Predicting 5 times with Dropout ACTIVE ---")
for i in range(5):
    # Passing training=True keeps dropout active during inference
    preds = model(sample_image, training=True).numpy()
    pred_class = np.argmax(preds)
    confidence = np.max(preds)
    print(f"Prediction {i+1}: Class = {pred_class}, Confidence = {confidence:.4f}")

print("\n--- 2. Fix: Predicting 5 times with Dropout DISABLED ---")
for i in range(5):
    # Passing training=False turns off dropout for deterministic outputs
    preds = model(sample_image, training=False).numpy()
    pred_class = np.argmax(preds)
    confidence = np.max(preds)
    print(f"Prediction {i+1}: Class = {pred_class}, Confidence = {confidence:.4f}")
