"""
SDFT Trainer for Qwen2-VL.

Training loop implements the core SDFT algorithm:
  1. Student forward pass (query only)           → sample response y on-policy
  2. Teacher forward pass (query + demo)         → score y
  3. Student re-forward pass on sampled y        → score y from student's view
  4. Compute reverse KL loss, backprop student

The model weights are shared between teacher and student.
Teacher's forward pass is done under torch.no_grad() (it's the target, not trained).
Only the student is updated.
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from transformers import get_cosine_schedule_with_warmup
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from typing import Dict, Optional
import logging

from src.sdft_loss import sdft_loss
from src.dataset import build_qwen_messages_student, build_qwen_messages_teacher

logger = logging.getLogger(__name__)


class SDFTTrainer:
    """
    Self-Distillation Fine-Tuning Trainer for Qwen2-VL.

    Args:
        model: Qwen2VLForConditionalGeneration
        processor: AutoProcessor for Qwen2-VL
        config: Training config dict (from yaml)
    """

    def __init__(
        self,
        model: Qwen2VLForConditionalGeneration,
        processor: AutoProcessor,
        config: Dict,
    ):
        self.model = model
        self.processor = processor
        self.config = config
        self.device = next(model.parameters()).device

        self.kl_coeff = config["sdft"]["kl_coeff"]
        self.rollout_max_new_tokens = config["sdft"]["rollout_max_new_tokens"]
        self.student_temperature = config["sdft"]["student_temperature"]

        self.output_dir = config["training"]["output_dir"]
        os.makedirs(self.output_dir, exist_ok=True)

    def _prepare_student_inputs(self, batch: Dict) -> Dict:
        """Tokenize student inputs (query only, no demonstration)."""
        all_messages = [
            build_qwen_messages_student(img, text)
            for img, text in zip(batch["query_image"], batch["query_text"])
        ]
        texts = [
            self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in all_messages
        ]
        image_inputs = [process_vision_info(m)[0] for m in all_messages]

        inputs = self.processor(
            text=texts,
            images=image_inputs,
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        return inputs

    def _prepare_teacher_inputs(self, batch: Dict) -> Dict:
        """Tokenize teacher inputs (query + demonstrations)."""
        all_messages = [
            build_qwen_messages_teacher(
                img, text, demo_imgs, demo_texts
            )
            for img, text, demo_imgs, demo_texts in zip(
                batch["query_image"],
                batch["query_text"],
                batch["demo_images"],
                batch["demo_texts"],
            )
        ]
        texts = [
            self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in all_messages
        ]
        image_inputs = [process_vision_info(m)[0] for m in all_messages]

        inputs = self.processor(
            text=texts,
            images=image_inputs,
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        return inputs

    @torch.no_grad()
    def _student_rollout(self, student_inputs: Dict) -> torch.Tensor:
        """
        Sample a response from the student (on-policy rollout).
        Returns sampled token ids: (B, T_sampled)
        """
        generated = self.model.generate(
            **student_inputs,
            max_new_tokens=self.rollout_max_new_tokens,
            do_sample=True,
            temperature=self.student_temperature,
            pad_token_id=self.processor.tokenizer.eos_token_id,
        )
        # Strip the prompt tokens, keep only the generated part
        prompt_len = student_inputs["input_ids"].shape[1]
        sampled_ids = generated[:, prompt_len:]
        return sampled_ids

    def _build_labels_from_sampled(
        self, input_ids: torch.Tensor, sampled_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Concatenate prompt + sampled response and create labels
        where prompt positions are masked with -100.
        """
        prompt_len = input_ids.shape[1]
        full_ids = torch.cat([input_ids, sampled_ids], dim=1)
        labels = full_ids.clone()
        labels[:, :prompt_len] = -100   # mask prompt
        return full_ids, labels

    def train_step(self, batch: Dict, optimizer: torch.optim.Optimizer) -> Dict:
        """Single SDFT training step."""
        self.model.train()

        # --- Step 1: Student on-policy rollout ---
        student_inputs = self._prepare_student_inputs(batch)
        sampled_ids = self._student_rollout(student_inputs)

        # Build full sequence (prompt + response) and labels
        full_input_ids, labels = self._build_labels_from_sampled(
            student_inputs["input_ids"], sampled_ids
        )

        # --- Step 2: Teacher scores sampled response ---
        teacher_inputs = self._prepare_teacher_inputs(batch)
        teacher_full_ids, teacher_labels = self._build_labels_from_sampled(
            teacher_inputs["input_ids"], sampled_ids
        )

        with torch.no_grad():
            teacher_outputs = self.model(
                input_ids=teacher_full_ids,
                attention_mask=(teacher_full_ids != self.processor.tokenizer.pad_token_id).long(),
                labels=teacher_labels,
            )
            teacher_logits = teacher_outputs.logits

        # --- Step 3: Student scores sampled response (with grad) ---
        student_outputs = self.model(
            input_ids=full_input_ids,
            attention_mask=(full_input_ids != self.processor.tokenizer.pad_token_id).long(),
            labels=labels,
        )
        student_logits = student_outputs.logits

        # --- Step 4: SDFT loss ---
        loss_dict = sdft_loss(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
            student_sampled_labels=labels,
            kl_coeff=self.kl_coeff,
        )

        optimizer.zero_grad()
        loss_dict["loss"].backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        optimizer.step()

        return {k: v.item() if torch.is_tensor(v) else v for k, v in loss_dict.items()}

    def train(self, dataloader: DataLoader, num_epochs: int):
        """Full training loop across epochs."""
        lr = self.config["training"]["learning_rate"]
        total_steps = len(dataloader) * num_epochs
        warmup_steps = int(total_steps * self.config["training"]["warmup_ratio"])

        optimizer = AdamW(self.model.parameters(), lr=lr)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        global_step = 0
        for epoch in range(num_epochs):
            logger.info(f"Epoch {epoch + 1}/{num_epochs}")
            for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
                metrics = self.train_step(batch, optimizer)
                scheduler.step()
                global_step += 1

                if global_step % 10 == 0:
                    logger.info(
                        f"Step {global_step} | loss={metrics['loss']:.4f} | "
                        f"kl={metrics['kl']:.4f} | "
                        f"teacher_lp={metrics['teacher_logprob']:.4f} | "
                        f"student_lp={metrics['student_logprob']:.4f}"
                    )

                if global_step % self.config["training"]["save_steps"] == 0:
                    ckpt_path = os.path.join(self.output_dir, f"step_{global_step}")
                    self.model.save_pretrained(ckpt_path)
                    self.processor.save_pretrained(ckpt_path)
                    logger.info(f"Saved checkpoint to {ckpt_path}")
