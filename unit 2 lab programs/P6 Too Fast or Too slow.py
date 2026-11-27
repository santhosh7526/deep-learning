import numpy as np
import matplotlib.pyplot as plt

# 1. Define dataset (X: Normalized Study Hours & Attendance, y: Pass/Fail target)
np.random.seed(10)
study_hours = np.random.uniform(1, 10, 50)
attendance = np.random.uniform(40, 100, 50)
X_raw = np.column_stack((study_hours, attendance))
y = ((0.6 * study_hours + 0.08 * attendance) > 7.0).astype(float).reshape(-1, 1)

# Normalization (Min-Max)
X_min, X_max = X_raw.min(axis=0), X_raw.max(axis=0)
X = (X_raw - X_min) / (X_max - X_min)

# 2. Compare Learning Rates
lrs = [0.001, 0.1, 5.0]
history = {}

for lr in lrs:
    np.random.seed(42)
    W1_c = np.random.randn(2, 4)
    b1_c = np.zeros((1, 4))
    W2_c = np.random.randn(4, 1)
    b2_c = np.zeros((1, 1))
    losses = []
    
    for _ in range(1000):
        a1 = 1 / (1 + np.exp(-(np.dot(X, W1_c) + b1_c)))
        a2 = 1 / (1 + np.exp(-(np.dot(a1, W2_c) + b2_c)))
        loss = np.mean((y - a2)**2)
        losses.append(loss)
        
        dz2 = (a2 - y) * a2 * (1 - a2)
        dW2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)
        dz1 = np.dot(dz2, W2_c.T) * a1 * (1 - a1)
        dW1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)
        
        W2_c -= lr * dW2
        b2_c -= lr * db2
        W1_c -= lr * dW1
        b1_c -= lr * db1
        
    history[lr] = losses

# 3. Plot Loss Curves
plt.figure(figsize=(7, 4))
for lr, loss_vals in history.items():
    plt.plot(loss_vals, label=f"LR = {lr}")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Impact of Learning Rate on Convergence")
plt.legend()
plt.grid(True)
plt.savefig("p6_learning_rates.png")
plt.show()

print("Learning rate experiment complete. Graph saved.")
