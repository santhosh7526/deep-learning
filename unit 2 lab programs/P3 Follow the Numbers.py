import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu(x):
    return np.maximum(0, x)

# Input
x = np.array([1, 2])

# Explicitly Defined Weights and Biases
W1 = np.array([[0.1, 0.3, -0.2],
               [0.4, -0.5, 0.6]])  # Shape (2, 3)
b1 = np.array([0.1, 0.2, -0.1])      # Shape (3,)

W2 = np.array([[0.7], [-0.4], [0.5]]) # Shape (3, 1)
b2 = np.array([0.05])                 # Shape (1,)

# Forward Pass - Linear step
z1 = np.dot(x, W1) + b1  # [1*0.1 + 2*0.4 + 0.1, 1*0.3 + 2*-0.5 + 0.2, 1*-0.2 + 2*0.6 - 0.1]

# 1. Sigmoid Hidden Layer
a1_sig = sigmoid(z1)
output_sig = sigmoid(np.dot(a1_sig, W2) + b2)

# 2. ReLU Hidden Layer
a1_relu = relu(z1)
output_relu = sigmoid(np.dot(a1_relu, W2) + b2)

print("Pre-activation z1:     ", np.round(z1, 4))
print("Sigmoid Hidden Neurons:", np.round(a1_sig, 4), "--> Final Output:", np.round(output_sig, 4))
print("ReLU Hidden Neurons:   ", np.round(a1_relu, 4), "--> Final Output:", np.round(output_relu, 4))
print("\nShapes:")
print("Input X shape:       ", x.shape)
print("Weight Matrix W1 shape:", W1.shape)
print("Bias Vector b1 shape: ", b1.shape)
print("Weight Matrix W2 shape:", W2.shape)
print("Bias Vector b2 shape: ", b2.shape)
