from dataclasses import asdict, dataclass
from enum import StrEnum, auto
from typing import Self


class ModelArchitecture(StrEnum):
    DECODER = auto()


@dataclass
class TransformerConfig:
    architecture: ModelArchitecture
    vocab_size: int = 65
    block_size: int = 256
    d_model: int = 384
    num_heads: int = 6  # labelled h in paper
    num_layers: int = 6
    dropout: int = 0.2
    bias: bool = True

    def to_dict(self) -> dict:
        """Store the architecture as a plain string for weights-only loading."""
        return {**asdict(self), "architecture": self.architecture.value}

    @classmethod
    def from_dict(cls, config: dict) -> Self:
        fields = config.copy()
        fields["architecture"] = ModelArchitecture(fields["architecture"])
        return cls(**fields)

    @property
    def head_size(self) -> int:
        return self.d_model // self.num_heads
