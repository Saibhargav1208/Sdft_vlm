"""
Evaluation for SDFT-VLM Continual Learning.

Measures two key metrics after each task:
  - New-task accuracy:     performance on the just-learned task
  - Forgetting:            drop in performance on previously learned tasks

Both are computed using greedy decoding (no demonstration — student mode only).
"""

import torch
from torch.utils.data import DataLoader
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from typing import Dict, List
import logging

from src.dataset import build_qwen_messages_student

logger = logging.getLogger(__name__)


def generate_answer(
    model: Qwen2VLForConditionalGeneration,
    processor: AutoProcessor,
    image,
    question: str,
    max_new_tokens: int = 64,
    device: str = "cuda",
) -> str:
    """Generate a single greedy answer from the student (no demonstration)."""
    messages = build_qwen_messages_student(image, question)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        return_tensors="pt",
        padding=True,
    ).to(device)

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    prompt_len = inputs["input_ids"].shape[1]
    output_ids = generated[:, prompt_len:]
    answer = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    return answer


def exact_match(pred: str, gold: str) -> bool:
    return pred.strip().lower() == gold.strip().lower()


def evaluate_task(
    model: Qwen2VLForConditionalGeneration,
    processor: AutoProcessor,
    samples: List[Dict],
    task_name: str,
    device: str = "cuda",
    max_samples: int = 200,
) -> Dict:
    """
    Evaluate the model on a single task (student mode, greedy decoding).

    Args:
        samples: List of {"image", "question", "answer"} dicts
        task_name: Task identifier for logging
        max_samples: Cap evaluation for speed

    Returns:
        {"task": task_name, "accuracy": float, "n": int}
    """
    model.eval()
    samples = samples[:max_samples]
    correct = 0

    for sample in tqdm(samples, desc=f"Eval [{task_name}]"):
        pred = generate_answer(
            model, processor, sample["image"], sample["question"], device=device
        )
        if exact_match(pred, sample["answer"]):
            correct += 1

    accuracy = correct / len(samples)
    logger.info(f"[{task_name}] Accuracy: {accuracy:.4f} ({correct}/{len(samples)})")
    return {"task": task_name, "accuracy": accuracy, "n": len(samples)}


def evaluate_continual(
    model: Qwen2VLForConditionalGeneration,
    processor: AutoProcessor,
    task_samples: Dict[str, List[Dict]],
    after_task: str,
    device: str = "cuda",
) -> Dict:
    """
    Evaluate all tasks after learning `after_task`.
    Computes per-task accuracy and average forgetting.

    Args:
        task_samples: {task_name: [samples]} for all tasks seen so far
        after_task: The task just trained on (used for logging)

    Returns:
        {task_name: accuracy, "avg_forgetting": float}
    """
    results = {}
    for task_name, samples in task_samples.items():
        res = evaluate_task(model, processor, samples, task_name, device)
        results[task_name] = res["accuracy"]

    logger.info(f"\n=== Evaluation after training on [{after_task}] ===")
    for t, acc in results.items():
        logger.info(f"  {t}: {acc:.4f}")

    return results


def compute_forgetting(
    results_before: Dict[str, float],
    results_after: Dict[str, float],
    current_task: str,
) -> float:
    """
    Average forgetting on all tasks except the current one.

    Forgetting = mean drop in accuracy across previously seen tasks.
    Positive value = forgetting occurred.
    """
    forgetting_scores = []
    for task, acc_before in results_before.items():
        if task == current_task:
            continue
        acc_after = results_after.get(task, 0.0)
        forgetting_scores.append(acc_before - acc_after)

    if not forgetting_scores:
        return 0.0
    return sum(forgetting_scores) / len(forgetting_scores)
