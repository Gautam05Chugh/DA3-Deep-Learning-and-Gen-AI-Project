import argparse
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from src.predict import load_model

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

@torch.no_grad()
def eval_split(model, tf, data_dir, batch=32, num_workers=0):
    device = get_device()
    model = model.to(device)
    ds = datasets.ImageFolder(data_dir, transform=tf)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=num_workers)

    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += x.size(0)

    return correct / max(total, 1), total, len(ds.classes)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="models")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=0)
    args = ap.parse_args()

    model, classes, tf = load_model(args.model_dir)
    split_dir = f"{args.data_dir}/{args.split}"

    acc, n, c = eval_split(model, tf, split_dir, batch=args.batch, num_workers=args.num_workers)
    print(f"{args.split.upper()} accuracy: {acc:.4f}  (images={n}, classes={c})")

if __name__ == "__main__":
    main()
