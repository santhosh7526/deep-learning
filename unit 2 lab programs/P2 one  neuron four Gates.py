import numpy as np

X = np.array([[0,0], [0,1], [1,0], [1,1]])
gates = {
    "AND":  np.array([0, 0, 0, 1]),
    "OR":   np.array([0, 1, 1, 1]),
    "NAND": np.array([1, 1, 1, 0]),
    "XOR":  np.array([0, 1, 1, 0])
}

def train_perceptron(y):
    w, b = np.zeros(2), 0.0
    for _ in range(100):
        for i in range(4):
            pred = 1 if (np.dot(X[i], w) + b) >= 0 else 0
            err = y[i] - pred
            w += 0.1 * err * X[i]
            b += 0.1 * err
    preds = np.array([1 if (np.dot(x, w) + b) >= 0 else 0 for x in X])
    acc = np.mean(preds == y) * 100
    return acc, preds

for name, y in gates.items():
    acc, preds = train_perceptron(y)
    print(f"{name:4s} Gate | Accuracy: {acc:5.1f}% | Output: {preds}")
