import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, callbacks

# 1. Load and prepare Fashion-MNIST dataset (from P9 setup)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# Use 1,000 training images to trigger overfitting conditions, and normalize
x_small, y_small = x_train[:1000] / 255.0, y_train[:1000]
x_test, y_test = x_test / 255.0, y_test


def build_base_model():
    return models.Sequential([
        layers.Flatten(input_shape=(28, 28)),
        layers.Dense(256, activation='relu'),
        layers.Dense(128, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])


# --- Method 1: L2 Regularization ---
m_l2 = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
    layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
    layers.Dense(10, activation='softmax')
])
m_l2.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
h_l2 = m_l2.fit(x_small, y_small, epochs=30, validation_data=(x_test, y_test), verbose=0)

# --- Method 2: Dropout ---
m_do = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(10, activation='softmax')
])
m_do.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
h_do = m_do.fit(x_small, y_small, epochs=30, validation_data=(x_test, y_test), verbose=0)

# --- Method 3: Early Stopping ---
m_es = build_base_model()
m_es.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
h_es = m_es.fit(x_small, y_small, epochs=30, validation_data=(x_test, y_test), callbacks=[early_stop], verbose=0)

# Display Comparison Table
print("| Method           | Train Accuracy | Test Accuracy |")
print("|------------------|----------------|---------------|")
print(f"| L2 Regularization| {h_l2.history['accuracy'][-1]*100:14.2f}% | {h_l2.history['val_accuracy'][-1]*100:13.2f}% |")
print(f"| Dropout (0.4)    | {h_do.history['accuracy'][-1]*100:14.2f}% | {h_do.history['val_accuracy'][-1]*100:13.2f}% |")
print(f"| Early Stopping   | {h_es.history['accuracy'][-1]*100:14.2f}% | {h_es.history['val_accuracy'][-1]*100:13.2f}% |")
