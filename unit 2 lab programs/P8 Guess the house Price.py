import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error

X, y = fetch_california_housing(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Unscaled Network
mlp_unscaled = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42)
mlp_unscaled.fit(X_train, y_train)
mse_unscaled = mean_squared_error(y_test, mlp_unscaled.predict(X_test))

# Scaled Network
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

mlp_scaled = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42)
mlp_scaled.fit(X_train_scaled, y_train)
mse_scaled = mean_squared_error(y_test, mlp_scaled.predict(X_test_scaled))

print(f"MSE Loss without Input Scaling: {mse_unscaled:.4f}")
print(f"MSE Loss WITH Input Scaling:    {mse_scaled:.4f}")
