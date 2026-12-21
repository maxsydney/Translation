import torch
from pathlib import Path

from translator.models.decoder import DecoderTransformer
from translator.models.config import TransformerConfig, ModelArchitecture


def build_model(config: TransformerConfig):
    """
    Construct a model of the selected architecture
    """
    match config.architecture:
        case ModelArchitecture.DECODER:
            return DecoderTransformer(config)
        case _:
            raise ValueError(f"Unsupported architecture: {config.architecture.value}")

def load_model(ckpt_path: Path, map_location: str):
    """
    Load a model from a checkpoint
    """
    ckpt = torch.load(ckpt_path, map_location=map_location)
    model = build_model(TransformerConfig.from_dict(ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    if map_location is not None:
        model.to(map_location)

    return model, ckpt
    
