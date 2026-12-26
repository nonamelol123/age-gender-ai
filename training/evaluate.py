import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, mean_squared_error

from config import DATA_DIR, BEST_MODEL_PATH
from models.cnn_model import AgeGenderResNet34
from training.dataset import UTKFaceDataset, scan_utkface
from training.utils import get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=BEST_MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    device = get_device()
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = AgeGenderResNet34(pretrained=False).to(device)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.eval()
    split_path = Path("outputs/data_split.json")
    if not split_path.exists():
        raise FileNotFoundError("Thiếu outputs/data_split.json; hãy chạy training trước.")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    test_paths = set(split["test"])
    records = [r for r in scan_utkface(args.data_dir) if r[0] in test_paths]
    if not records:
        raise RuntimeError("Không tìm thấy ảnh test theo split manifest; kiểm tra --data-dir.")
    loader = DataLoader(UTKFaceDataset(records), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    true_age, pred_age, true_label, pred_label = [], [], [], []
    with torch.inference_mode():
        for images, ages, labels in loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                age_out, label_out = model(images.to(device))
            true_age.extend(ages.numpy().tolist())
            pred_age.extend(age_out.float().cpu().numpy().tolist())
            true_label.extend(labels.numpy().tolist())
            pred_label.extend(label_out.argmax(1).cpu().numpy().tolist())
    print(f"Age MAE: {mean_absolute_error(true_age, pred_age):.3f} years")
    print(f"Age RMSE: {mean_squared_error(true_age, pred_age) ** 0.5:.3f} years")
    print(f"Gender-label accuracy: {accuracy_score(true_label, pred_label):.4f}")
    print(classification_report(true_label, pred_label, target_names=["Male dataset label", "Female dataset label"], zero_division=0))


if __name__ == "__main__":
    main()
