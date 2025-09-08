# Use a standard, GPU-enabled base image from Google for deep learning.
# This is a comprehensive image that provides a solid foundation.
FROM gcr.io/deeplearning-platform-release/tf-gpu.2-16

# Set the working directory for our application
WORKDIR /app

# Copy the training code into the container
COPY src/ /app/src/

# Install the complete, multi-framework set of Python libraries
# This environment is equipped for TensorFlow, JAX, and PyTorch,
# as well as the full suite of MLOps and fine-tuning tools.
RUN pip install --no-cache-dir \
    # === Core Hugging Face Libraries ===
    transformers==4.41.2 \
    peft==0.11.1 \
    accelerate==0.30.1 \
    datasets==2.19.1 \
    trl==0.9.4 `# For RLHF` \
    # === PyTorch Stack (Primarily for Quantization) ===
    torch==2.3.1 \
    bitsandbytes==0.43.1 `# For 4-bit Quantization` \
    # === JAX Stack ===
    jax[cuda12]==0.4.26 \
    flax==0.8.4 \
    optax==0.2.2 \
    # === MLOps - Experiment Tracking ===
    mlflow==2.14.1 \
    wandb==0.17.0 \
    # === Google Cloud Integration ===
    gcsfs `# For accessing Google Cloud Storage`

# Set the entrypoint for the container to run our training script
ENTRYPOINT ["python", "-m", "src.train"]

