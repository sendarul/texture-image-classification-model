#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Texture Classification Model
A Vision Transformer (ViT) fine-tuned on the DTD (Describable Textures Dataset).
This script allows for both training the model and using it for inference on new images.

Original draft by: [User Name]
Refactored for GitHub publication.
"""

import argparse
import sys
import numpy as np
import torch
import requests
from PIL import Image
from datasets import load_dataset
import evaluate
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    TrainingArguments,
    Trainer,
)

# Constants
MODEL_CHECKPOINT = "google/vit-base-patch16-224"
DATASET_NAME = "tanganke/dtd"
OUTPUT_DIR = "./material_robot_model"

def get_device():
    """Returns the available device (CUDA or CPU)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    return device

def load_data():
    """Loads and returns the DTD dataset and label mappings."""
    print(f"Loading dataset: {DATASET_NAME}...")
    dataset = load_dataset(DATASET_NAME)
    
    # Extract labels
    labels = dataset["train"].features["label"].names
    id2label = {i: label for i, label in enumerate(labels)}
    label2id = {label: i for i, label in enumerate(labels)}
    
    print(f"Dataset loaded. {len(labels)} categories found.")
    return dataset, labels, id2label, label2id

def preprocess_data(dataset, processor):
    """Applies preprocessing (resizing/normalization) to the dataset."""
    
    def transform(examples):
        inputs = processor(images=examples["image"], return_tensors="pt")
        inputs["labels"] = examples["label"]
        return inputs

    print("Preprocessing dataset...")
    processed_dataset = dataset.map(
        transform,
        batched=True,
        remove_columns=dataset["train"].column_names
    )
    return processed_dataset

def compute_metrics(eval_pred):
    """Computes accuracy metrics for the trainer."""
    metric = evaluate.load("accuracy")
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

def train_model(epochs=2, batch_size=32):
    """
    Fine-tunes the Vision Transformer on the texture dataset.
    """
    dataset, labels, id2label, label2id = load_data()
    
    # Load Processor
    processor = AutoImageProcessor.from_pretrained(MODEL_CHECKPOINT)
    
    # Preprocess Data
    processed_dataset = preprocess_data(dataset, processor)
    
    # Initialize Model
    print(f"Initializing model: {MODEL_CHECKPOINT}...")
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_CHECKPOINT,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True
    )

    # Training Arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        remove_unused_columns=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=5e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        logging_steps=5,
        fp16=torch.cuda.is_available(), # Use mixed precision if GPU is available
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=processed_dataset["train"],
        eval_dataset=processed_dataset["test"],
        processing_class=processor,
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()
    print(f"Training complete. Model saved to {OUTPUT_DIR}")
    
    # Save the final model and processor explicitly
    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

def predict_image(image_path_or_url, model_path=None):
    """
    Runs inference on a single image.
    Args:
        image_path_or_url: Local path or URL to the image.
        model_path: Path to the fine-tuned model (default: uses constants/base if not trained).
                    If you have a trained model, pass the output directory.
    """
    device = get_device()
    
    # Determine which model to load. 
    # If a specific local path is provided (e.g. the output dir), use that.
    # Otherwise, we warn the user they might be using the base model or need to train first.
    load_path = model_path if model_path else MODEL_CHECKPOINT
    
    print(f"Loading model from: {load_path}")
    
    try:
        processor = AutoImageProcessor.from_pretrained(load_path)
        model = AutoModelForImageClassification.from_pretrained(load_path)
    except OSError:
        print(f"Error: Could not load model from {load_path}. Have you trained it yet?")
        sys.exit(1)

    model.to(device)
    model.eval()

    # Load Image
    try:
        if image_path_or_url.startswith("http"):
            image = Image.open(requests.get(image_path_or_url, stream=True).raw)
        else:
            image = Image.open(image_path_or_url)
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    # Preprocess
    inputs = processor(images=image, return_tensors="pt").to(device)

    # Inference
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    # Decode
    predicted_class_idx = logits.argmax(-1).item()
    predicted_label = model.config.id2label[predicted_class_idx]
    
    print(f"\nPrediction Result: {predicted_label}")
    print("-" * 30)

def main():
    parser = argparse.ArgumentParser(description="Texture Classification Model (ViT Fine-tuning)")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    train_parser.add_argument("--batch_size", type=int, default=32, help="Batch size")

    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Classify an image")
    predict_parser.add_argument("image", type=str, help="URL or local path to image")
    predict_parser.add_argument("--model_dir", type=str, default=OUTPUT_DIR, help="Path to trained model directory")

    args = parser.parse_args()

    if args.command == "train":
        train_model(epochs=args.epochs, batch_size=args.batch_size)
    elif args.command == "predict":
        predict_image(args.image, model_path=args.model_dir)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()