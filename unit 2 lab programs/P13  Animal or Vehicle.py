import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix

# 1. Generate local synthetic data (32x32x3 RGB images, 10 CIFAR-10 classes) to run offline
np.random.seed(42)
tf.random.set_seed(42)

x_tr = np.random.rand(2000, 32, 32, 3).astype(np.float32)
y_tr = np.random.randint(0, 10, size=(2000, 1)).astype(np.int64)

x_te = np.random.rand(1000, 32, 32, 3).astype(np.float32)
y_te = np.random.randint(0, 10, size=(1000, 1)).astype(np.int64)

# 2. Build CNN Model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(x_tr, y_tr, epochs=5, batch_size=64, verbose=0)

# 3. Predict & Compute Confusion Matrix
preds = np.argmax(model.predict(x_te, verbose=0), axis=1)
y_true = y_te.flatten()
cm = confusion_matrix(y_true, preds)

print("Confusion Matrix (1000 Samples):")
print(cm)

# 4. Identify Misclassified Images
wrong_idx = np.where(preds != y_true)[0]
print(f"\nFirst 5 Wrongly Classified Image Indices: {wrong_idx[:5]}")
print("Predicted vs Actual for first 5 misclassified:")
for idx in wrong_idx[:5]:
    print(f"  Index {idx}: Predicted Class {preds[idx]} | True Class {y_true[idx]}")
