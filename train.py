"""
Main entry point for SDFT-VLM continual learning training.

Usage:
    python train.py --config configs/qwen2vl_2b.yaml

Training sequentially across tasks in config["data"]["tasks"],
measuring forgetting after each task.
"""

import argparse
import logging
import yaml
import torch
from torch.utils.data import DataLoader

from src.model import load_model_and_processor
from src.trainer import SDFTTrainer
from src.evaluate import evaluate_continual, compute_forgetting

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def dummy_samples(task_name: str, n: int = 100):
    """
    Placeholder: returns dummy samples for testing the pipeline.
    Replace with real dataset loading (HuggingFace datasets, etc.)
    """
    from PIL import Image
    import numpy as np

    samples = []
    for i in range(n):
        img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        samples.append({
            "image": img,
            "question": f"What is in this image? (sample {i})",
            "answer": "unknown",
            "task_name": task_name,
        })
    return samples


def collate_fn(batch):
    return {
        "query_image": [b["query_image"] for b in batch],
        "query_text": [b["query_text"] for b in batch],
        "demo_images": [b["demo_images"] for b in batch],
        "demo_texts": [b["demo_texts"] for b in batch],
        "answer": [b["answer"] for b in batch],
        "task_name": [b["task_name"] for b in batch],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/qwen2vl_2b.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    logger.info(f"Loaded config from {args.config}")

    # Load model
    logger.info(f"Loading model: {config['model']['name']}")
    model, processor = load_model_and_processor(
        model_name=config["model"]["name"],
        torch_dtype=torch.bfloat16,
        device_map=config["model"]["device_map"],
    )
    device = next(model.parameters()).device
    logger.info(f"Model loaded on {device}")

    trainer = SDFTTrainer(model, processor, config)

    # Continual learning: train task by task
    task_configs = config["data"]["tasks"]
    all_task_samples = {}        # accumulated eval samples per task
    results_history = {}         # {task_name: accuracy after training that task}

    for task_cfg in task_configs:
        task_name = task_cfg["name"]
        logger.info(f"\n{'='*50}")
        logger.info(f"Starting task: {task_name}")
        logger.info(f"{'='*50}")

        # TODO: Replace dummy_samples with real dataset loading
        train_samples = dummy_samples(task_name, n=200)
        demo_pool = dummy_samples(task_name, n=50)
        eval_samples = dummy_samples(task_name, n=100)
        all_task_samples[task_name] = eval_samples

        from src.dataset import SDFTVLMDataset
        dataset = SDFTVLMDataset(
            samples=train_samples,
            demonstration_pool=demo_pool,
            num_demonstrations=config["sdft"]["num_demonstrations"],
        )
        dataloader = DataLoader(
            dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0,
        )

        # Train on this task
        trainer.train(dataloader, num_epochs=config["training"]["max_epochs"])

        # Evaluate on all seen tasks
        current_results = evaluate_continual(
            model, processor, all_task_samples, after_task=task_name, device=str(device)
        )

        if results_history:
            forgetting = compute_forgetting(results_history, current_results, task_name)
            logger.info(f"Average forgetting after [{task_name}]: {forgetting:.4f}")

        results_history = current_results

    logger.info("\nContinual learning complete.")
    logger.info(f"Final results: {results_history}")


if __name__ == "__main__":
    main()
