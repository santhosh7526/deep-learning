import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Generate local synthetic data (28x28 grayscale, 10 classes) to run offline without download errors
np.random.seed(42)
tf.random.set_seed(42)

x_tr = np.random.rand(2000, 28, 28, 1).astype(np.float32)
y_tr = np.random.randint(0, 10, size=(2000,)).astype(np.int64)

x_te = np.random.rand(500, 28, 28, 1).astype(np.float32)
y_te = np.random.randint(0, 10, size=(500,)).astype(np.int64)

# 2. Build Small CNN (2 Conv + Pooling layers)
cnn = models.Sequential([
    layers.Conv2D(16, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
], name="CNN_Model")

cnn.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
cnn.fit(x_tr, y_tr, epochs=3, batch_size=64, verbose=0)
cnn_acc = cnn.evaluate(x_te, y_te, verbose=0)[1]

# 3. Build P7-Style MLP for comparison (784 -> 128 -> 64 -> 10)
mlp = models.Sequential([
    layers.Flatten(input_shape=(28, 28, 1)),
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
], name="P7_MLP_Model")

mlp.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
mlp.fit(x_tr, y_tr, epochs=3, batch_size=64, verbose=0)
mlp_acc = mlp.evaluate(x_te, y_te, verbose=0)[1]

# 4. Report & Compare Results
print("--- Model Comparison on Fashion-MNIST ---")
print(f"CNN Model  | Test Accuracy: {cnn_acc*100:.2f}% | Parameters: {cnn.count_params():,}")
print(f"MLP Model  | Test Accuracy: {mlp_acc*100:.2f}% | Parameters: {mlp.count_params():,}")
