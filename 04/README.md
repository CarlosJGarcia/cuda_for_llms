# Chapter 04 Tracker

| File | Description | Notes |
|---------|----------|-------|
| 04-01.py | Downloads the MNIST dataset to the 04/data/ folder | Python, PyTorch, NumPy |
| 04-02.py | Implement MLP, train on MNIST, inference and accuracy evaluation | Python, PyTorch with CUDA, NumPy |
| version.py | Shows versions | |
| run_test.sh | Runs and tests all .py files in this folder | |

---
### 2-layer Multi-Layer Perceptron (MLP)

# 1. Network Architecture (MLP)

```text
Input (batch_size, 1, 28, 28)
   └─► reshape(batch_size, 784)          [Flatten]
   └─► fc1: Linear(784 → 256)            [Hidden Layer]
   └─► ReLU()                            [Activation]
   └─► fc2: Linear(256 → 10)             [Output Layer / raw logits]
```


| Layer | Type | Input Size | Output Size (Neurons) | Activation | Weights | Biases | Total Parameters |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Input | Reshaped tensor | 1 × 28 × 28 | 784 | None | — | — | 0 |
| fc1 | nn.Linear (Dense) | 784 | 256 | ReLU | 784 × 256 = 200,704 | 256 | 200,960 |
| fc2 | nn.Linear (Dense) | 256 | 10 | None (raw logits) | 256 × 10 = 2,560 | 10 | 2,570 |
| **Total** | | | | | **203,264** | **266** | **203,530** |

1 × 28 × 28: 1 channel x 28 pixels height x 28 pixels width

# 2. Hyperparameters & Training Configuration

| Category | Setting / Value | Notes |
| :--- | :--- | :--- |
| **Task / Dataset** | MNIST (10-class classification) | Uses first 10,000 of 60,000 training images (`TRAIN_SIZE = 10000`) and all 10,000 test images. |
| **Normalization** | Z-score (`mean=0.1307`, `std=0.3081`) | Standard MNIST dataset constants. |
| **Epochs** | `10` | Full passes over the 10,000 training samples. |
| **Batch Size** | `8` | Very small batch size → `ceil(10000 / 8) = 1,250` iterations per epoch (`12,500` total weight updates). |
| **Learning Rate** | `0.01` (`1e-2`) | Constant (no scheduler). |
| **Optimizer** | `optim.SGD` | Vanilla Stochastic Gradient Descent (no momentum, no weight decay). |
| **Loss Function** | `nn.CrossEntropyLoss()` | Standard multi-class classification loss (mean reduction by default). |
| **Weight Initialization** | He / Kaiming Uniform | $U(-\sqrt{6 / \text{fan\_in}}, +\sqrt{6 / \text{fan\_in}})$ for both `fc1` and `fc2`; biases initialized to `0`. |
| **Random Seed** | `torch.manual_seed(1)` | Reproducible weight initialization. |
| **Compute Precision** | TF32 (`"high"`) | Enables TensorFloat-32 matmuls on Ampere+ NVIDIA GPUs. |
| **Device** | `"cuda"` (hardcoded) | All tensors and model live on GPU immediately to minimize CPU→GPU transfer overhead during timing. |

# 3. Notable Implementation Details & Small Gotchas

ardcoded batch_size in forward():
x = x.reshape(batch_size, 28 * 28)

This works here only because 10000 is evenly divisible by 8. If you change TRAIN_SIZE or batch_size so the last batch is smaller, or pass a single image during inference, this will raise a RuntimeError. Using x.reshape(x.size(0), -1) is safer.
2. Redundant optimizer.zero_grad():
It is called both at the start of each batch and immediately after optimizer.step(). Calling it once per iteration is enough.
3. Timing quirk on GPU:
CUDA kernel execution is asynchronous. Because there is no torch.cuda.synchronize() before stopping time.time(), the timing_stats dictionary measures CPU kernel-launch overhead rather than true GPU compute time.
4. No data shuffling:
train_timed slices sequentially (i * batch_size : (i + 1) * batch_size) every epoch rather than shuffling the indices, which can slightly hurt generalization.
5. He init on fc2:
He uniform ($\sqrt{6 / \text{fan\_in}}$) is designed for layers followed by ReLU (fc1). It's harmless on fc2, though Xavier/Glorot is usually preferred for linear output layers without ReLU.
