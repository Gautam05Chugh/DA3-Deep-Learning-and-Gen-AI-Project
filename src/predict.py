import json
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(model_dir: str):
    model_dir = Path(model_dir)
    classes = json.loads((model_dir / "classes.json").read_text())
    cfg = json.loads((model_dir / "config.json").read_text())
    img_size = int(cfg.get("img_size", 224))

    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(classes))

    state = torch.load(model_dir / "foodvision_efficientnet_b0.pth", map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return model, classes, tf


@torch.no_grad()
def predict_image(model, classes: List[str], tf, image: Image.Image, topk: int = 5) -> List[Tuple[str, float]]:
    device = get_device()
    model = model.to(device)

    x = tf(image.convert("RGB")).unsqueeze(0).to(device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu()

    k = min(topk, probs.numel())
    vals, idxs = torch.topk(probs, k)
    results = [(classes[int(i)], float(v)) for v, i in zip(vals, idxs)]
    return results
