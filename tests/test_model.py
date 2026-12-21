import pytest
import torch

from translator.models.config import ModelArchitecture, TransformerConfig
from translator.models.factory import build_model, load_model


@pytest.mark.parametrize("architecture", list(ModelArchitecture))
def test_checkpoint_round_trip(tmp_path, architecture: ModelArchitecture):
    """
    Verify that a model can save and load correctly
    """
    config = TransformerConfig(
        architecture=architecture, d_model=12, num_heads=2, num_layers=1
    )
    model = build_model(config).eval()
    path = tmp_path / "model.pt"
    model.save(path, step=7)

    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["config"]["architecture"] == architecture.value

    restored, checkpoint = load_model(path, map_location="cpu")
    assert checkpoint["step"] == 7
    assert type(checkpoint["config"]["architecture"]) is str
    assert restored.config.architecture is architecture
    assert restored.config == config

    tokens = torch.tensor([[1, 2, 3]])
    restored.eval()
    with torch.no_grad():
        assert torch.equal(model(tokens)[0], restored(tokens)[0])


def test_config_rejects_unknown_architecture():
    with pytest.raises(ValueError, match="unknown"):
        TransformerConfig.from_dict({"architecture": "unknown"})
