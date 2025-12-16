import argparse
import os
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(class_dir: Path):
    return [p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS and p.is_file()]


def safe_mkdir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def copy_files(files, dest_dir: Path):
    safe_mkdir(dest_dir)
    for f in files:
        shutil.copy2(f, dest_dir / f.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, required=True, help="Path to raw dataset directory containing class folders")
    parser.add_argument("--out_dir", type=str, default="data/processed", help="Output directory")
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if abs((args.train + args.val + args.test) - 1.0) > 1e-6:
        raise ValueError("train+val+test must sum to 1.0")

    random.seed(args.seed)

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    if not raw_dir.exists():
        raise FileNotFoundError(f"raw_dir not found: {raw_dir}")

    class_dirs = [d for d in raw_dir.iterdir() if d.is_dir()]
    if not class_dirs:
        raise RuntimeError(f"No class folders found in {raw_dir}")

    splits = ["train", "val", "test"]
    for s in splits:
        safe_mkdir(out_dir / s)

    print(f"Found {len(class_dirs)} classes.")
    total_counts = {"train": 0, "val": 0, "test": 0}

    for class_dir in sorted(class_dirs, key=lambda x: x.name):
        imgs = list_images(class_dir)
        if len(imgs) < 3:
            print(f"[WARN] Very few images in class {class_dir.name}: {len(imgs)}")
        random.shuffle(imgs)

        n = len(imgs)
        n_train = int(n * args.train)
        n_val = int(n * args.val)
        # remainder to test
        n_test = n - n_train - n_val

        train_files = imgs[:n_train]
        val_files = imgs[n_train:n_train + n_val]
        test_files = imgs[n_train + n_val:]

        # Copy into processed structure
        copy_files(train_files, out_dir / "train" / class_dir.name)
        copy_files(val_files, out_dir / "val" / class_dir.name)
        copy_files(test_files, out_dir / "test" / class_dir.name)

        total_counts["train"] += len(train_files)
        total_counts["val"] += len(val_files)
        total_counts["test"] += len(test_files)

    print("Done.")
    print("Counts:", total_counts)
    print(f"Output written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
