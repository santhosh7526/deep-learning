import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

# Model Architecture
class HandwrittenMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 128)  # Layer 1
        self.fc2 = nn.Linear(128, 64)     # Layer 2
        self.fc3 = nn.Linear(64, 10)      # Output
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

model = HandwrittenMLP()
transform = transforms.ToTensor()
train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_data = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = torch.utils.data.DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=1000, shuffle=False)

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# Training loop (2 Epochs for fast lab demonstration)
model.train()
for epoch in range(2):
    for images, labels in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()

# Evaluation & Predictions
model.eval()
images, labels = next(iter(test_loader))
outputs = model(images[:5])
_, preds = torch.max(outputs, 1)

print("Target Labels:   ", labels[:5].numpy())
print("Predicted Digits:", preds.numpy())

# Calculation of parameters
fc1_params = (28 * 28 * 128) + 128
total_params = sum(p.numel() for p in model.parameters())
print(f"First Layer Parameters: {fc1_params}")
print(f"Total Trainable Parameters: {total_params}")
