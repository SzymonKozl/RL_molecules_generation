"""Neural network models for sequential SMILES generation."""

from .stack_gru import StackAugmentedGRU

__all__ = ["StackAugmentedGRU"]
