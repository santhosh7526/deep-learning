import numpy as np

np.random.seed(10)
# Generate 50 student records: [Hours (1-10), Attendance (40-100%)]
study_hours = np.random.uniform(1, 10, 50)
attendance = np.random.uniform(40, 100, 50)
X_raw = np.column_stack((study_hours, attendance))
y = ((0.6 * study_hours + 0.08 * attendance) > 7.0).astype(float).reshape(-1, 1)

# Normalization (Min-Max)
X_min, X_max = X_raw.min(axis=0), X_raw.max(axis=0)
X = (X_raw - X_min) / (X_max - X_min)

# Train 2-Layer Neural Network (2 -> 4 -> 1)
np.random.seed(1)
W1 = np.random.randn(2, 4); b1 = np.zeros((1, 4))
W2 = np.random.randn(4, 1); b2 = np.zeros((1, 1))

def sigmoid(x): return 1 / (1 + np.exp(-x))

for _ in range(5000):
    a1 = sigmoid(np.dot(X, W1) + b1)
    a2 = sigmoid(np.dot(a1, W2) + b2)
    
    dz2 = a2 - y
    dW2 = np.dot(a1.T, dz2)
    db2 = np.sum(dz2, axis=0, keepdims=True)
    dz1 = np.dot(dz2, W2.T) * a1 * (1 - a1)
    dW1 = np.dot(X.T, dz1)
    db1 = np.sum(dz1, axis=0, keepdims=True)
    
    W2 -= 0.1 * dW2; b2 -= 0.1 * db2
    W1 -= 0.1 * dW1; b1 -= 0.1 * db1

# New Student Test Cases
test_raw = np.array([[2.0, 60.0], [6.0, 90.0]])
test_norm = (test_raw - X_min) / (X_max - X_min)
pred_prob = sigmoid(np.dot(sigmoid(np.dot(test_norm, W1) + b1), W2) + b2)

print(f"Student 1 (2 hrs, 60%): Pass Prob = {pred_prob[0][0]:.4f} -> {'PASS' if pred_prob[0][0]>0.5 else 'FAIL'}")
print(f"Student 2 (6 hrs, 90%): Pass Prob = {pred_prob[1][0]:.4f} -> {'PASS' if pred_prob[1][0]>0.5 else 'FAIL'}")
