import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from config import DATA_DIR, BEST_MODEL_PATH, SEED, AGE_LOSS_WEIGHT, GENDER_LOSS_WEIGHT
from models.cnn_model import AgeGenderResNet34
from training.dataset import UTKFaceDataset, scan_utkface
from training.utils import set_seed, get_device, save_checkpoint


def run_epoch(model, loader, optimizer, device, scaler, train=True):
    model.train(train)
    age_loss_fn, gender_loss_fn = nn.SmoothL1Loss(), nn.CrossEntropyLoss()
    total_loss, age_errors, correct, count = 0.0, [], 0, 0
    with torch.set_grad_enabled(train):
        for images, ages, genders in tqdm(loader, leave=False):
            images = images.to(device, non_blocking=True)
            ages = ages.to(device, dtype=torch.float32, non_blocking=True)
            genders = genders.to(device, dtype=torch.long, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                pred_age, gender_logits = model(images)
                loss = AGE_LOSS_WEIGHT * age_loss_fn(pred_age, ages) + GENDER_LOSS_WEIGHT * gender_loss_fn(gender_logits, genders)
            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            n = images.size(0)
            total_loss += loss.item() * n
            age_errors.extend((pred_age.detach() - ages).abs().float().cpu().tolist())
            correct += (gender_logits.argmax(1) == genders).sum().item()
            count += n
    return {"loss": total_loss / max(count, 1),
            "age_mae": float(np.mean(age_errors)) if age_errors else float("nan"),
            "gender_accuracy": correct / max(count, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--output", type=Path, default=BEST_MODEL_PATH)
    args = parser.parse_args()
    set_seed(SEED)
    device = get_device()
    records = scan_utkface(args.data_dir)
    n_test, n_val = int(len(records) * args.test_ratio), int(len(records) * args.val_ratio)
    n_train = len(records) - n_val - n_test
    if min(n_train, n_val, n_test) <= 0:
        raise ValueError("Dataset quá nhỏ để chia train/validation/test.")
    generator = torch.Generator().manual_seed(SEED)
    train_part, val_part, test_part = random_split(records, [n_train, n_val, n_test], generator=generator)
    train_records = [records[i] for i in train_part.indices]
    val_records = [records[i] for i in val_part.indices]
    test_records = [records[i] for i in test_part.indices]
    split_path = Path("outputs/data_split.json")
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps({
        "train": [r[0] for r in train_records],
        "validation": [r[0] for r in val_records],
        "test": [r[0] for r in test_records],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    pin = device.type == "cuda"
    train_loader = DataLoader(UTKFaceDataset(train_records, True), batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=pin)
    val_loader = DataLoader(UTKFaceDataset(val_records), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)
    test_loader = DataLoader(UTKFaceDataset(test_records), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)
    model = AgeGenderResNet34(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_mae = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, scaler, True)
        val_metrics = run_epoch(model, val_loader, optimizer, device, scaler, False)
        scheduler.step(val_metrics["age_mae"])
        print(f"Epoch {epoch}/{args.epochs} | train MAE={train_metrics['age_mae']:.2f} | val MAE={val_metrics['age_mae']:.2f} | val label accuracy={val_metrics['gender_accuracy']:.3f}")
        if val_metrics["age_mae"] < best_mae:
            best_mae = val_metrics["age_mae"]
            save_checkpoint(args.output, model, epoch, best_mae, vars(args))
            print(f"Saved checkpoint: {args.output}")
    best = torch.load(args.output, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    test_metrics = run_epoch(model, test_loader, optimizer, device, scaler, False)
    print(f"Held-out test age MAE: {test_metrics['age_mae']:.2f} years")
    print(f"Held-out test label accuracy: {test_metrics['gender_accuracy']:.4f}")
    print("Lưu ý: random image split không đảm bảo tách biệt danh tính.")


if __name__ == "__main__":
    main()
