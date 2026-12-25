**Conda environment installation and numpy minor update** \
 \
conda create --name cuda_for_llm_cuda --clone llm_scratch_cuda \
conda install -c conda-forge numpy=2.4.4 \



[CUDA for LLMs](https://www.manning.com/books/cuda-for-llms?continue)

- PyTorch: the standard library most deep learning code is built on.
- Hugging Face Transformers: the library most people use on top of PyTorch to load and run popular models.
- Popular models: Llama or GPT-style architectures.


In CUDA programming, you're always working with two separate computing environments that you must coordinate:
- Host: The CPU and its associated system memory (RAM). This is where the main program runs and where you manage the application flow.
- Device: The GPU and its dedicated video memory (VRAM). This is where the parallel magic happens.
- GPU and VRAM: The hardware architecture was built to accelerate graphics, with thousands of simple cores for parallel processing. It is perfect for the massive, parallel computations required to train and run neural networks. So, the "Video" RAM became the workhorse for AI.

- nvcc: Nvidia CUDA Compiler
- CUDA: Compute Unified Device Architecture
- MEAP: Manning Early Access Program
- MLP: Multi Layer Perceptron. Neural network with an input layer, one or several hidden layers and an output layer. The 'hello, world' of neural networks
- MNIST: Modified National Institute of Standards and Technoloy. Refers to the normalized dataset with 70000 handwritten digits 0-9

[Getting started with open models (abalashov/open-models-intro.md)](https://gist.github.com/abalashov/8d0dcc9f036381b235c0e229541b78c0)