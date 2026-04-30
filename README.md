# SDFT-VLM: Self-Distillation Enables Continual Learning in Vision-Language Models

Extending [Self-Distillation Fine-Tuning (SDFT)](https://arxiv.org/abs/2601.19897) to Vision-Language Models.

## Core Idea

SDFT avoids catastrophic forgetting by using the **same model in two roles**:

| Role | Input | Purpose |
|------|-------|---------|
| **Teacher** | Query image + text + visual demonstration | Generates on-policy training signal |
| **Student** | Query image + text only | Trained to match teacher |

The student samples responses on-policy. The teacher (conditioned on a visual demonstration via in-context learning) scores those responses. The reverse KL divergence between teacher and student is minimized — no separate reward function needed.

## VLM-Specific Challenges

- Multimodal in-context learning (image + text demonstrations)
- Richer forgetting dimensions: visual grounding, spatial reasoning, OCR, etc.
- Visual domain shift across continual tasks

## Project Structure

```
sdft-vlm/
├── configs/
│   └── qwen2vl_2b.yaml      # Training config
├── src/
│   ├── model.py             # Qwen2-VL loader
│   ├── sdft_loss.py         # On-policy reverse KL loss
│   ├── dataset.py           # Multimodal continual learning dataset
│   ├── trainer.py           # SDFT training loop
│   └── evaluate.py          # Forgetting + new-task accuracy metrics
└── train.py                 # Main entry point
```

## Supported Models

- [x] Qwen2-VL 2B
- [ ] Qwen2-VL 7B
- [ ] Qwen2.5-VL 7B
- [ ] LLaVA-1.6
- [ ] InternVL2
- [ ] PaliGemma

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python train.py --config configs/qwen2vl_2b.yaml
```

## Citation

```bibtex
@article{shenfeld2026selfdistillation,
  title={Self-Distillation Enables Continual Learning},
  author={Shenfeld, Idan and Damani, Mehul and H{\"u}botter, Jonas and Agrawal, Pulkit},
  journal={arXiv preprint arXiv:2601.19897},
  year={2026}
}
```
