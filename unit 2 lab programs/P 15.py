import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Generate local synthetic data (32x32x3 RGB images) to execute offline without download errors
np.random.seed(42)
tf.random.set_seed(42)

x_train = np.random.rand(2000, 32, 32, 3).astype(np.float32)
y_train = np.random.randint(0, 10, size=(2000, 1)).astype(np.int64)

x_test = np.random.rand(500, 32, 32, 3).astype(np.float32)
y_test = np.random.randint(0, 10, size=(500, 1)).astype(np.int64)


# 2. Base CNN Model builder (2-block architecture from P14)
def get_base_model():
    return models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])


# 3. Hyperparameter Grid Experiments
experiments = [
    {"lr": 0.001, "bs": 32, "opt": "adam"},
    {"lr": 0.01,  "bs": 32, "opt": "adam"},
    {"lr": 0.001, "bs": 64, "opt": "adam"},
    {"lr": 0.001, "bs": 32, "opt": "sgd"}
]

print("| LR    | Batch Size | Optimizer | Test Accuracy |")
print("|-------|------------|-----------|---------------|")

for exp in experiments:
    model = get_base_model()
    if exp["opt"] == "adam":
        opt = tf.keras.optimizers.Adam(learning_rate=exp["lr"])
    else:
        opt = tf.keras.optimizers.SGD(learning_rate=exp["lr"])

    model.compile(optimizer=opt, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, epochs=3, batch_size=exp["bs"], verbose=0)
    acc = model.evaluate(x_test, y_test, verbose=0)[1]
    print(f"| {exp['lr']:<5} | {exp['bs']:<10} | {exp['opt']:<9} | {acc*100:12.2f}% |")
