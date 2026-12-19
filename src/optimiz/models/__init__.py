"""Архитектуры нейросетей, используемые в бенчмарках."""

from .stellar_pinn import StellarPINN
from .tabular_resnet import MagicTabularResNet, ResBlock

__all__ = ["StellarPINN", "MagicTabularResNet", "ResBlock"]