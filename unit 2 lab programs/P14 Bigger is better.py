import time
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


# 2. Function to build CNN with 'blocks' number of Conv + Pooling layers
def build_cnn(blocks):
    model = models.Sequential()
    for i in range(blocks):
        filters = 32 * (2**i)
        if i == 0:
            model.add(layers.Conv2D(filters, (3, 3), activation='relu', input_shape=(32, 32, 3)))
        else:
            model.add(layers.Conv2D(filters, (3, 3), activation='relu'))
        model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(10, activation='softmax'))
    return model


# 3. Benchmark Architecture Comparisons
print("| Blocks | Parameters | Test Accuracy | Training Time (s) |")
print("|--------|------------|---------------|-------------------|")

for b in [1, 2, 3]:
    m = build_cnn(b)
    m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    t0 = time.time()
    m.fit(x_train, y_train, epochs=3, batch_size=64, verbose=0)
    t1 = time.time()

    acc = m.evaluate(x_test, y_test, verbose=0)[1]
    print(f"|   {b}    | {m.count_params():10,d} | {acc*100:12.2f}% | {t1-t0:17.2f} |")
