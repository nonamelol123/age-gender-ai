from pathlib import Path
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def parse_utkface_filename(path: Path):
    try:
        parts = path.name.split("_")
        age, gender = int(parts[0]), int(parts[1])
        if 0 <= age <= 116 and gender in (0, 1):
            return age, gender
    except (ValueError, IndexError):
        pass
    return None


class UTKFaceDataset(Dataset):
    def __init__(self, records, training=False):
        self.records = records
        self.transform = TRAIN_TRANSFORM if training else EVAL_TRANSFORM

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, age, gender = self.records[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), float(age), int(gender)


def scan_utkface(root):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Không tìm thấy dataset: {root}")
    records, skipped = [], 0
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        parsed = parse_utkface_filename(path)
        if parsed is None:
            skipped += 1
            continue
        age, gender = parsed
        records.append((str(path), age, gender))
    if not records:
        raise RuntimeError("Không đọc được ảnh dạng age_gender_race_*.jpg.")
    print(f"Đọc được {len(records):,} ảnh; bỏ qua {skipped:,} file.")
    return records
