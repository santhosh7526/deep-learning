import numpy as np

# Dataset: [Soil Dry (1=Yes, 0=No), Temp Hot (1=Yes, 0=No)] -> Pump (1=ON, 0=OFF)
X = np.array([
    [0, 0], [0, 1], [1, 0], [1, 1], [0, 0],
    [1, 1], [1, 0], [0, 1], [1, 1], [0, 0]
])
y = np.array([0, 0, 0, 1, 0, 1, 0, 0, 1, 0])

# Initialize weights and bias
weights = np.zeros(2)
bias = 0.0
lr = 0.1
epochs = 0

print("--- Training Progress ---")
while True:
    epochs += 1
    errors = 0
    for i in range(len(X)):
        linear_output = np.dot(X[i], weights) + bias
        y_pred = 1 if linear_output >= 0 else 0
        error = y[i] - y_pred
        if error != 0:
            weights += lr * error * X[i]
            bias += lr * error
            errors += 1
    print(f"Epoch {epochs}: Weights = {np.round(weights, 2)}, Bias = {round(bias, 2)}")
    if errors == 0:
        break

# Final Predictions
final_preds = [1 if (np.dot(x, weights) + bias) >= 0 else 0 for x in X]
print("\nFinal Predictions:", final_preds)
print("Target Values:    ", list(y))
