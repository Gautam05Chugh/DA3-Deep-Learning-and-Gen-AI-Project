import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_transforms(img_size: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    ce = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = ce(logits, y)
        loss_sum += float(loss.item()) * x.size(0)
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += x.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


def set_trainable_efficientnet(model, mode: str):
    """
    mode:
      - "head": freeze backbone, train classifier only
      - "partial": unfreeze last blocks (features[-2:], classifier)
      - "all": train everything
    """

    for p in model.features[-4:].parameters():
        p.requires_grad = True

    if mode == "head":
        for p in model.classifier.parameters():
            p.requires_grad = True

    elif mode == "partial":
        # EfficientNet features is a Sequential
        # unfreeze last 2 blocks + classifier
        for p in model.features[-2:].parameters():
            p.requires_grad = True
        for p in model.classifier.parameters():
            p.requires_grad = True

    elif mode == "all":
        for p in model.parameters():
            p.requires_grad = True
    else:
        raise ValueError("mode must be one of: head, partial, all")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="data/processed directory")
    parser.add_argument("--out_dir", type=str, default="models")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs_head", type=int, default=6)
    parser.add_argument("--epochs_ft", type=int, default=10)
    parser.add_argument("--lr_head", type=float, default=1e-3)
    parser.add_argument("--lr_ft", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)  # macOS safe default
    args = parser.parse_args()

    device = get_device()
    print("Device:", device)

    data_dir = Path(args.data_dir)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if not train_dir.exists():
        raise FileNotFoundError(f"train dir not found: {train_dir}")

    train_tf, eval_tf = build_transforms(args.img_size)

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)

    class_names = train_ds.classes
    num_classes = len(class_names)
    print("Classes:", num_classes)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers)

    # Pretrained EfficientNet-B0
    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)
    # Replace classifier head
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    model.to(device)

    ce = nn.CrossEntropyLoss(label_smoothing=0.1)

    def train_loop(epochs, lr, trainable_mode):
        set_trainable_efficientnet(model, trainable_mode)
        params = [p for p in model.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(params, lr=lr)

        best_val_acc = 0.0
        best_state = None

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            pbar = tqdm(train_loader, desc=f"{trainable_mode} epoch {epoch}/{epochs}", leave=False)
            for x, y in pbar:
                x, y = x.to(device), y.to(device)
                optim.zero_grad()
                logits = model(x)
                loss = ce(logits, y)
                loss.backward()
                optim.step()

                running_loss += float(loss.item()) * x.size(0)
                preds = logits.argmax(dim=1)
                correct += int((preds == y).sum().item())
                total += x.size(0)
                pbar.set_postfix(loss=running_loss / max(total, 1), acc=correct / max(total, 1))

            val_loss, val_acc = evaluate(model, val_loader, device)
            print(f"[{trainable_mode}] epoch={epoch} train_loss={running_loss/max(total,1):.4f} "
                  f"train_acc={correct/max(total,1):.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        # restore best in this phase
        if best_state is not None:
            model.load_state_dict(best_state)

    # Phase 1: train head
    train_loop(args.epochs_head, args.lr_head, "head")
    # Phase 2: fine-tune last blocks
    train_loop(args.epochs_ft, args.lr_ft, "partial")

    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f"TEST loss={test_loss:.4f} acc={test_acc:.4f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), out_dir / "foodvision_efficientnet_b0.pth")
    (out_dir / "classes.json").write_text(json.dumps(class_names, indent=2))
    (out_dir / "config.json").write_text(json.dumps({
        "model": "efficientnet_b0",
        "img_size": args.img_size
    }, indent=2))

    print("Saved model + classes to:", out_dir.resolve())


if __name__ == "__main__":
    main()
