import argparse
import os
import tensorflow as tf
from datasets import load_from_disk
from transformers import (
    TFAutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType

def train(args):
    """
    The main training function for the Vertex AI Custom Job.
    This script performs PEFT/LoRA fine-tuning on a base model.
    """
    print("--- Starting Vertex AI Custom Fine-Tuning Job ---")
    print(f"Base model: {args.base_model}")
    print(f"Input data directory (from GCS): {args.data_dir}")
    print(f"Model output directory (to GCS): {args.model_dir}")

    # --- 1. Load the pre-processed dataset ---
    # The script expects the data to be in a tokenized format, saved to disk.
    print("Loading tokenized dataset...")
    tokenized_datasets = load_from_disk(args.data_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    # Add a padding token if the tokenizer doesn't have one.
    # This is crucial for creating batches of the same length.
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})

    # --- 2. Configure and load the base model ---
    print("Loading base model for fine-tuning...")
    # TFAutoModelForCausalLM automatically loads the correct TensorFlow-native
    # model architecture based on the model name.
    # `device_map="auto"` intelligently distributes the model across available hardware (GPU).
    model = TFAutoModelForCausalLM.from_pretrained(args.base_model, device_map="auto")

    # --- 3. Configure the LoRA adapter ---
    # This is where we define the parameters for our Parameter-Efficient Fine-Tuning.
    print("Configuring LoRA adapter...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,  # Rank of the update matrices. A smaller rank means fewer trainable parameters.
        lora_alpha=32,  # Alpha parameter for scaling the LoRA weights.
        lora_dropout=0.1, # Dropout probability for LoRA layers.
        target_modules=["q_proj", "v_proj"], # Target only the query and value projection layers for adaptation.
        bias="none",
    )
    # get_peft_model wraps the base model with the LoRA adapter.
    model = get_peft_model(model, lora_config)
    print("PEFT model configured successfully:")
    model.print_trainable_parameters()

    # --- 4. Prepare data for TensorFlow training ---
    print("Preparing TensorFlow datasets...")
    # The data collator handles batching and padding.
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False, return_tensors="tf")

    # Use the Hugging Face `prepare_tf_dataset` method to convert the dataset
    # into a format that Keras can use efficiently.
    tf_train_dataset = model.prepare_tf_dataset(
        tokenized_datasets["train"],
        shuffle=True,
        batch_size=args.batch_size,
        collate_fn=data_collator,
    )

    # --- 5. Compile and run the Keras training loop ---
    print("Compiling model and starting Keras training loop...")
    optimizer = tf.keras.optimizers.AdamW(learning_rate=args.learning_rate)
    # Compile the model with the optimizer. The loss is handled internally by the model.
    model.compile(optimizer=optimizer)

    # The main training step.
    model.fit(tf_train_dataset, epochs=args.epochs)
    print("Training complete.")

    # --- 6. Save the final LoRA adapter ---
    # We are only saving the small, newly trained adapter, not the entire base model.
    # Vertex AI ensures this directory is mapped to your GCS output bucket.
    print(f"Saving LoRA adapter to {args.model_dir}...")
    model.save_pretrained(args.model_dir)
    print("--- Job Finished Successfully ---")


if __name__ == "__main__":
    # This script is designed to be run as a formal job, so we use argparse
    # to accept parameters from the outside (e.g., from our job.yml or run_job.py).
    parser = argparse.ArgumentParser()

    # --- Configurable Hyperparameters ---
    parser.add_argument("--base-model", type=str, default="google/gemma-3-9b-it")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)

    # --- Vertex AI Environment Variables ---
    # Vertex AI automatically sets these environment variables inside the job container
    # to tell the script where to find its input data and where to save its output model.
    parser.add_argument("--data-dir", type=str, default=os.environ.get("AIP_TRAINING_DATA_URI"))
    parser.add_argument("--model-dir", type=str, default=os.environ.get("AIP_MODEL_DIR"))

    args = parser.parse_args()
    train(args)

