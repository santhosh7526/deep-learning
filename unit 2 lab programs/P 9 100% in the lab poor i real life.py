import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
x_small, y_small = x_train[:1000] / 255.0, y_train[:1000]
x_test, y_test = x_test / 255.0, y_test

# Large Network (Overfitting prone)
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(512, activation='relu'),
    layers.Dense(256, activation='relu'),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history = model.fit(x_small, y_small, epochs=40, validation_data=(x_test, y_test), batch_size=32, verbose=0)

plt.figure(figsize=(6, 4))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title("Demonstration of Overfitting")
plt.xlabel("Epochs"); plt.ylabel("Accuracy"); plt.legend(); plt.grid(True)
plt.savefig("p9_overfitting.png"); plt.close()

print(f"Final Train Acc: {history.history['accuracy'][-1]*100:.2f}%")
print(f"Final Test Acc:  {history.history['val_accuracy'][-1]*100:.2f}%")
