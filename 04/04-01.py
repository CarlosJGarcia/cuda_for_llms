# PyTorch setup and data loading

import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Seeds the random number generator for reproducible weight initialization
torch.manual_seed(1)

epochs = 10
batch_size = 8
TRAIN_SIZE = 10000
learning_rate = 1e-2

# Enables TensorFloat-32 (TF32) for improved performance on compatible GPUs
torch.set_float32_matmul_precision("high")

X_train_np = np.fromfile("data/X_train.bin", dtype=np.float32).reshape(60000, 784)
y_train_np = np.fromfile("data/y_train.bin", dtype=np.int32)
X_test_np = np.fromfile("data/X_test.bin", dtype=np.float32).reshape(10000, 784)
y_test_np = np.fromfile("data/y_test.bin", dtype=np.int32)

# Applies standard MNIST normalization constants for consistency
mean, std = 0.1307, 0.3081
X_train_np = (X_train_np - mean) / std
X_test_np = (X_test_np - mean) / std

# Converts NumPy arrays to PyTorch tensors and moves them to the GPU immediately
train_data = torch.from_numpy(X_train_np[:TRAIN_SIZE].reshape(-1, 1, 28, 28)).to("cuda")
train_labels = torch.from_numpy(y_train_np[:TRAIN_SIZE]).long().to("cuda")
test_data = torch.from_numpy(X_test_np.reshape(-1, 1, 28, 28)).to("cuda")
test_labels = torch.from_numpy(y_test_np).long().to("cuda")


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_features, num_classes)

    def forward(self, x):
        # Flattens the 28 × 28 image into a 784-element vector
        x = x.reshape(batch_size, 28 * 28)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

model = MLP(in_features=784, hidden_features=256, num_classes=10).to("cuda")

# Disables gradient calculations to manually initialize weights
with torch.no_grad():
    # Applies He initialization to both layers for consistent, reproducible training
    fan_in_fc1 = model.fc1.weight.size(1)
    scale_fc1 = (6.0 / fan_in_fc1) ** 0.5
    model.fc1.weight.uniform_(-scale_fc1, scale_fc1)
    model.fc1.bias.zero_()

    # Applies He initialization to both layers for consistent, reproducible training
    fan_in_fc2 = model.fc2.weight.size(1)
    scale_fc2 = (6.0 / fan_in_fc2) ** 0.5
    model.fc2.weight.uniform_(-scale_fc2, scale_fc2)
    model.fc2.bias.zero_()

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=learning_rate)

print ("\nTodo bien.\n")
