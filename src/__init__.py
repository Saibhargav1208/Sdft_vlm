from src.model import load_model_and_processor
from src.sdft_loss import sdft_loss
from src.dataset import SDFTVLMDataset
from src.trainer import SDFTTrainer
from src.evaluate import evaluate_continual, compute_forgetting
