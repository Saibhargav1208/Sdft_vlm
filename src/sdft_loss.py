"""
SDFT Loss for Vision-Language Models.

Core idea from the paper:
  - Teacher  Q = π(·| x, c)   — same model, conditioned on query + visual demonstration c
  - Student  P = π(·| x)      — same model, conditioned on query only
  - Loss: E_{y ~ P} [ log P(y|x,c) - log Q(y|x) ]
         = on-policy reverse KL:  D_KL(Teacher || Student)

This is on-policy because y is sampled from the student's own distribution.
The teacher then scores those student-generated trajectories.

For VLMs, both x and c are multimodal (image + text).
"""

import torch
import torch.nn.functional as F
from torch import Tensor
from typing import Dict


def compute_sequence_logprobs(
    logits: Tensor,
    labels: Tensor,
    ignore_index: int = -100,
) -> Tensor:
    """
    Compute per-token log-probabilities for a sequence, averaged over non-ignored tokens.

    Args:
        logits: (B, T, V) — raw model logits
        labels: (B, T)   — target token ids, -100 for positions to ignore
        ignore_index: Token id to ignore in loss (padding, prompt tokens)

    Returns:
        (B,) mean log-prob per sequence
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    log_probs = F.log_softmax(shift_logits, dim=-1)

    # Gather log-prob of the actual token at each position
    token_log_probs = log_probs.gather(
        dim=-1,
        index=shift_labels.clamp(min=0).unsqueeze(-1),
    ).squeeze(-1)  # (B, T-1)

    # Mask out ignored positions
    mask = shift_labels != ignore_index  # (B, T-1)
    token_log_probs = token_log_probs * mask

    # Average over valid tokens per sequence
    seq_log_probs = token_log_probs.sum(-1) / mask.sum(-1).clamp(min=1)
    return seq_log_probs


def sdft_loss(
    teacher_logits: Tensor,
    student_logits: Tensor,
    student_sampled_labels: Tensor,
    kl_coeff: float = 1.0,
    ignore_index: int = -100,
) -> Dict[str, Tensor]:
    """
    Compute SDFT on-policy distillation loss.

    The student generates a response y on-policy.
    Teacher and student both score that same response y.
    Loss = - E_{y~P}[ log Q(y|x,c) - log P(y|x) ]
         = KL(Teacher || Student) in the on-policy sense.

    We *minimize* this loss to push the student toward the teacher.

    Args:
        teacher_logits: (B, T, V) logits from teacher forward pass (query + demo)
        student_logits: (B, T, V) logits from student forward pass (query only)
        student_sampled_labels: (B, T) token ids of student's sampled response
        kl_coeff: Scalar weight on KL term.
        ignore_index: Padding/prompt token id.

    Returns:
        dict with 'loss', 'teacher_logprob', 'student_logprob'
    """
    teacher_logprob = compute_sequence_logprobs(
        teacher_logits, student_sampled_labels, ignore_index
    )
    student_logprob = compute_sequence_logprobs(
        student_logits, student_sampled_labels, ignore_index
    )

    # Reverse KL: push student toward teacher
    # Detach teacher scores — they are the target signal, not trained
    kl = (teacher_logprob.detach() - student_logprob)
    loss = -kl_coeff * kl.mean()

    return {
        "loss": loss,
        "teacher_logprob": teacher_logprob.mean().detach(),
        "student_logprob": student_logprob.mean().detach(),
        "kl": kl.mean().detach(),
    }
