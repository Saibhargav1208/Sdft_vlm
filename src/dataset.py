"""
Dataset utilities for SDFT-VLM continual learning.

Each sample contains:
  - query_image:         PIL image for the student's input
  - query_text:          text instruction/question
  - demonstration_image: PIL image used as the teacher's visual demonstration
  - demonstration_text:  text of the demonstration (question + answer)
  - answer:              ground truth answer (for evaluation only)

The teacher sees (query + demonstration), the student sees (query only).
"""

import random
from typing import List, Dict, Optional, Callable
from PIL import Image
from torch.utils.data import Dataset


class SDFTVLMDataset(Dataset):
    """
    Wraps a base VQA/captioning dataset into the SDFT format.

    For each query sample, a demonstration is randomly drawn from
    a separate demonstration pool (same task distribution).
    This simulates the in-context teacher conditioning.

    Args:
        samples: List of dicts with keys: 'image', 'question', 'answer'
        demonstration_pool: Separate list of samples to draw demonstrations from.
                            Should NOT overlap with samples to avoid leakage.
        num_demonstrations: Number of demonstrations per query (default 1).
        transform: Optional image transform applied to both query and demo images.
    """

    def __init__(
        self,
        samples: List[Dict],
        demonstration_pool: List[Dict],
        num_demonstrations: int = 1,
        transform: Optional[Callable] = None,
    ):
        self.samples = samples
        self.demonstration_pool = demonstration_pool
        self.num_demonstrations = num_demonstrations
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        # Randomly sample demonstration(s) from pool
        demos = random.sample(self.demonstration_pool, k=self.num_demonstrations)

        query_image = sample["image"]
        if self.transform:
            query_image = self.transform(query_image)

        demo_images = []
        demo_texts = []
        for demo in demos:
            demo_img = demo["image"]
            if self.transform:
                demo_img = self.transform(demo_img)
            demo_images.append(demo_img)
            # Demonstration text = question + answer (complete example)
            demo_texts.append(
                f"Question: {demo['question']}\nAnswer: {demo['answer']}"
            )

        return {
            "query_image": query_image,
            "query_text": sample["question"],
            "demo_images": demo_images,
            "demo_texts": demo_texts,
            "answer": sample["answer"],           # for eval only
            "task_name": sample.get("task_name", "unknown"),
        }


def build_qwen_messages_student(query_image: Image.Image, query_text: str) -> List[Dict]:
    """
    Build Qwen2-VL message format for the STUDENT (query only, no demonstration).
    """
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": query_image},
                {"type": "text", "text": query_text},
            ],
        }
    ]


def build_qwen_messages_teacher(
    query_image: Image.Image,
    query_text: str,
    demo_images: List[Image.Image],
    demo_texts: List[str],
) -> List[Dict]:
    """
    Build Qwen2-VL message format for the TEACHER (query + visual demonstrations).

    Demonstrations are prepended as in-context examples before the actual query.
    """
    messages = []

    # Prepend each demonstration as a separate user/assistant turn
    for demo_img, demo_text in zip(demo_images, demo_texts):
        # Split demo_text back into question and answer
        lines = demo_text.split("\nAnswer: ")
        demo_question = lines[0].replace("Question: ", "")
        demo_answer = lines[1] if len(lines) > 1 else ""

        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": demo_img},
                {"type": "text", "text": demo_question},
            ],
        })
        messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": demo_answer}],
        })

    # Append the actual query
    messages.append({
        "role": "user",
        "content": [
            {"type": "image", "image": query_image},
            {"type": "text", "text": query_text},
        ],
    })

    return messages
