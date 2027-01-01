# PyTorch setup and data loading

import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# MLP
class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_features, num_classes)

    def forward(self, x):
        # Flattens the 28 × 28 image into a 784-element vector
        x = x.reshape(BATCH_SIZE, 28 * 28)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


# Detailed timed training loop
def train_timed(model, criterion, optimizer, epoch, timing_stats, epoch_losses):
    model.train()
    epoch_loss = 0.0
    iters_per_epoch = math.ceil(TRAIN_SIZE / BATCH_SIZE)

    for i in range(iters_per_epoch):
        data_start = time.time()
        data = train_data[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]
        target = train_labels[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]
        data_end = time.time()
        timing_stats['data_loading'] += data_end - data_start        # Times data slicing (data is already on the GPU)

        optimizer.zero_grad()

        forward_start = time.time()
        outputs = model(data)
        forward_end = time.time()
        timing_stats['forward'] += forward_end - forward_start       # Times the forward pass through the model

        loss_start = time.time()
        loss = criterion(outputs, target)
        epoch_loss += loss.item()
        loss_end = time.time()
        timing_stats['loss_computation'] += loss_end - loss_start    # Times the loss calculation

        backward_start = time.time()
        loss.backward()
        backward_end = time.time()
        timing_stats['backward'] += backward_end - backward_start    # Times the backward pass to compute gradients

        update_start = time.time()
        optimizer.step()
        update_end = time.time()
        timing_stats['weight_updates'] += update_end - update_start  # Times the optimizer step to update model weights

    epoch_losses.append(epoch_loss / iters_per_epoch)


# Utility function to monitor gradient health
def check_gradients(gradients, name):
    for param_name, grad in gradients.items():
        grad_norm = np.linalg.norm(grad)
        grad_max = np.max(np.abs(grad))
        print(f"{name} - {param_name}: norm={grad_norm:.6f}, max={grad_max:.6f}")

        if grad_norm > 10:
            print(f"  WARNING: Large gradient norm in {param_name}")
        if grad_max < 1e-6:
            print(f"  WARNING: Very small gradients in {param_name}")


# Seed the random number generator for reproducible weight initialization
torch.manual_seed(1)   

# Enables TensorFloat-32 (TF32) for improved performance on compatible GPUs
torch.set_float32_matmul_precision("high")

EPOCHS = 10            # How many complete passes the model makes through the entire training set of TRAIN_SIZE (10,000) images
BATCH_SIZE = 8         # How many images the model looks at before calculating the average loss and updating its weights (backpropagation and optimization). 
TRAIN_SIZE = 10000     # Training samples (digit images) the model will learn from. The full MNIST dataset has 60.000 train + 10.000 test images.
LEARNING_RATE = 1e-2   # 1e-2 = 10^(-2) = 1/100 = 0'01 : On every training step, the optimizer adjusts each weight by 1% of its calculated gradient.

# Loads the dataset from file into NumPy arrays
X_train_np = np.fromfile("data/X_train.bin", dtype=np.float32).reshape(60000, 784)
y_train_np = np.fromfile("data/y_train.bin", dtype=np.int32)
X_test_np = np.fromfile("data/X_test.bin", dtype=np.float32).reshape(10000, 784)
y_test_np = np.fromfile("data/y_test.bin", dtype=np.int32)

# Applies standard MNIST normalization constants for consistency. This is Z-score normalization (also called standardization), not Softmax.
STD = 0.3081           # Standard deviation of those pixel intensities.
MEAN = 0.1307          # Average pixel intensity across the entire MNIST training set 
X_train_np = (X_train_np - MEAN) / STD
X_test_np = (X_test_np - MEAN) / STD

# Converts NumPy arrays to PyTorch tensors and moves them to the GPU 
train_data = torch.from_numpy(X_train_np[:TRAIN_SIZE].reshape(-1, 1, 28, 28)).to("cuda")
train_labels = torch.from_numpy(y_train_np[:TRAIN_SIZE]).long().to("cuda")
test_data = torch.from_numpy(X_test_np.reshape(-1, 1, 28, 28)).to("cuda")
test_labels = torch.from_numpy(y_test_np).long().to("cuda")


# Creates the MLP instance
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
optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE)


# --- Training loop ---
total_start = time.time()
timing_stats = {'data_loading': 0.0, 'forward': 0.0, 'loss_computation': 0.0, 'backward': 0.0, 'weight_updates': 0.0}
epoch_losses = []

for epoch in range(EPOCHS):
    train_timed(model, criterion, optimizer, epoch, timing_stats, epoch_losses)
    print(f"Epoch {epoch} loss: {epoch_losses[-1]:.4f}", flush=True)

torch.cuda.synchronize()
total_time = time.time() - total_start

print(f"\nTotal training time: {total_time:.1f} seconds", flush=True)
print("\nDetailed Breakdown:", flush=True)
for key, value in timing_stats.items():
    pct = value / total_time * 100
    print(f"  {key:<20} {value:.3f}s ({pct:5.1f}%)")
print()