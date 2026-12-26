import os
from urllib.request import Request, urlopen

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from config import BEST_MODEL_PATH, GENDER_NAMES
from detection.face_detector import HaarFaceDetector, crop_with_padding
from models.cnn_model import AgeGenderResNet34

st.set_page_config(page_title="Age & Gender-label AI", page_icon="🔎", layout="wide")
st.title("Age & Gender-label Estimation")
st.caption("ResNet34 transfer learning · Age regression · UTKFace binary-label classification")
st.warning("Đây là ước lượng từ hình ảnh, không xác định tuổi thật hoặc bản dạng giới. Nhãn Male/Female chỉ là annotation của UTKFace. Không dùng cho giám sát, xác minh danh tính hoặc quyết định ảnh hưởng đến quyền lợi cá nhân.")


def get_model_url():
    if os.environ.get("MODEL_URL"):
        return os.environ["MODEL_URL"]
    try:
        return st.secrets["MODEL_URL"]
    except Exception:
        return ""


@st.cache_resource
def ensure_checkpoint(model_url: str):
    if BEST_MODEL_PATH.exists():
        return str(BEST_MODEL_PATH)
    if not model_url:
        return None
    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    request = Request(model_url, headers={"User-Agent": "AgeGenderAI/1.0"})
    with urlopen(request, timeout=90) as response:
        length = response.headers.get("Content-Length")
        if length and int(length) > 200 * 1024 * 1024:
            raise ValueError("Checkpoint vượt quá giới hạn 200 MB.")
        data = response.read(200 * 1024 * 1024 + 1)
    if len(data) > 200 * 1024 * 1024 or not data:
        raise ValueError("Checkpoint không hợp lệ hoặc vượt quá 200 MB.")
    BEST_MODEL_PATH.write_bytes(data)
    return str(BEST_MODEL_PATH)


@st.cache_resource
def load_detector():
    return HaarFaceDetector()


@st.cache_resource
def load_model(checkpoint_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AgeGenderResNet34(pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    model.eval()
    return model, device


preprocess = transforms.Compose([
    transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
max_faces = st.sidebar.slider("Số khuôn mặt tối đa", 1, 20, 10)
show_scores = st.sidebar.checkbox("Hiển thị điểm phân loại", value=True)
model_url = get_model_url()
try:
    checkpoint_path = ensure_checkpoint(model_url)
except Exception as exc:
    checkpoint_path = None
    st.error(f"Không tải được checkpoint: {exc}")

if checkpoint_path is None:
    st.info("Chưa có checkpoint. Đặt models/best_model.pth cạnh app.py khi chạy local, hoặc cấu hình MODEL_URL trong Streamlit Secrets để app tải model khi khởi động.")
else:
    uploaded = st.file_uploader("Tải ảnh lên", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        try:
            rgb = np.array(Image.open(uploaded).convert("RGB"))
            boxes = load_detector().detect(rgb)
            if not boxes:
                st.warning("Không phát hiện khuôn mặt. Hãy thử ảnh rõ mặt, đủ sáng và nhìn gần chính diện.")
            else:
                model, device = load_model(checkpoint_path)
                boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:max_faces]
                annotated, results = rgb.copy(), []
                with torch.inference_mode():
                    for index, box in enumerate(boxes, start=1):
                        face = crop_with_padding(rgb, box)
                        if face.size == 0:
                            continue
                        tensor = preprocess(face).unsqueeze(0).to(device)
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                            age_out, label_logits = model(tensor)
                        age = float(np.clip(age_out.float().cpu().item(), 0, 116))
                        probs = torch.softmax(label_logits.float(), dim=1)[0].cpu().numpy()
                        label_id = int(np.argmax(probs))
                        score = float(probs[label_id])
                        x, y, w, h = box
                        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 220, 100), 2)
                        cv2.putText(annotated, f"Face {index}: ~{age:.0f}", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 100), 2)
                        results.append((index, age, GENDER_NAMES[label_id], score, box))
                left, right = st.columns(2)
                with left:
                    st.subheader("Ảnh đầu vào")
                    st.image(rgb, use_container_width=True)
                with right:
                    st.subheader("Kết quả phát hiện")
                    st.image(annotated, use_container_width=True)
                st.subheader(f"Kết quả: {len(results)} khuôn mặt")
                for index, age, label, score, box in results:
                    with st.container(border=True):
                        a, b, c = st.columns(3)
                        a.metric(f"Khuôn mặt {index}", f"~{age:.0f} tuổi")
                        b.metric("Nhãn dataset", label)
                        if show_scores:
                            c.metric("Điểm softmax", f"{score * 100:.1f}%")
                        st.caption(f"Bounding box (x, y, width, height): {box}. Điểm softmax chưa được calibration.")
        except Exception as exc:
            st.error(f"Không thể xử lý ảnh: {exc}")
    else:
        st.write("Tải ảnh chân dung hoặc ảnh nhóm để bắt đầu.")
