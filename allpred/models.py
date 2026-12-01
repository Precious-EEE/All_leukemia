"""Backbones (torchvision, ImageNet-pretrained) with a dropout head so that
Monte-Carlo dropout can be used at test time."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tvm

ARCHS = {
    "resnet50": (tvm.resnet50, "fc"),
    "resnet18": (tvm.resnet18, "fc"),
    "efficientnet_b0": (tvm.efficientnet_b0, "classifier"),
    "mobilenet_v3_large": (tvm.mobilenet_v3_large, "classifier"),
    "densenet121": (tvm.densenet121, "classifier"),
    "convnext_tiny": (tvm.convnext_tiny, "classifier"),
}


def _in_features(head: nn.Module) -> int:
    if isinstance(head, nn.Linear):
        return head.in_features
    return [m for m in head.modules() if isinstance(m, nn.Linear)][-1].in_features


def build_model(arch: str, num_classes: int = 2, dropout: float = 0.3, pretrained: bool = True) -> nn.Module:
    fn, head_attr = ARCHS[arch]
    model = fn(weights="DEFAULT" if pretrained else None)
    old = getattr(model, head_attr)
    in_f = _in_features(old)
    new_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    if arch == "convnext_tiny":  # keep ConvNeXt's LayerNorm + Flatten
        new_head = nn.Sequential(old[0], old[1], nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    elif arch == "mobilenet_v3_large":  # keep the hidden layer
        new_head = nn.Sequential(old[0], old[1], nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    setattr(model, head_attr, new_head)
    return model


def enable_mc_dropout(model: nn.Module) -> None:
    """Eval mode everywhere (BatchNorm frozen) but dropout layers active."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
