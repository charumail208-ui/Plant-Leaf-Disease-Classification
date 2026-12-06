"""MobileNetV2 transfer-learning model utilities."""
from pathlib import Path
import torch
from torch import nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

def save_checkpoint(path, model, class_names, image_size=224):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "class_names": list(class_names),
        "image_size": int(image_size),
        "architecture": "mobilenet_v2",
    }, path)

def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(len(checkpoint["class_names"]), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint["class_names"], checkpoint.get("image_size", 224)
