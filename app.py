import os
from urllib.request import Request, urlopen

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from config import BEST_MODEL_PATH, GENDER_NAMES
from detection.face_detector import HaarFaceDetector, crop_with_padding
from models.cnn_model import AgeGenderResNet34

st.set_page_config(page_title="Age & Gender-label AI", page_icon="🔎", layout="wide")
st.title("Age & Gender-label Estimation")
st.caption("ResNet34 transfer learning · Age regression · UTKFace binary-label classification")

st.markdown(
    """
    **Tài nguyên dự án**

    - [Mã nguồn GitHub](https://github.com/nonamelol123/age-gender-ai)
    - [Notebook huấn luyện và đánh giá trên Google Colab](https://colab.research.google.com/drive/10ORdd6nCysYsXeym0uiL9CTdN-Ppa8-_?usp=sharing)
    - [Model `best_model.pth` trên Hugging Face](https://huggingface.co/nonamelol123/age-gender-ai/blob/main/best_model.pth)
    """,
    unsafe_allow_html=False,
)
st.warning(
    "Đây là ước lượng từ hình ảnh, không xác định tuổi thật hoặc bản dạng giới. "
    "Nhãn Male/Female chỉ là annotation của UTKFace. Không dùng cho giám sát, "
    "xác minh danh tính hoặc quyết định ảnh hưởng đến quyền lợi cá nhân."
)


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
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    model.eval()
    return model, device


preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def process_image(image_file, checkpoint_path, max_faces, show_scores):
    """Run the same face-detection and prediction pipeline for either input method."""
    image = Image.open(image_file)
    image = ImageOps.exif_transpose(image).convert("RGB")
    rgb = np.array(image)

    boxes = load_detector().detect(rgb)
    if not boxes:
        st.warning(
            "Không phát hiện khuôn mặt. Hãy thử ảnh rõ mặt, đủ sáng "
            "và nhìn gần chính diện."
        )
        st.image(rgb, caption="Ảnh đầu vào", use_container_width=True)
        return

    model, device = load_model(checkpoint_path)
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:max_faces]
    annotated = rgb.copy()
    results = []

    with torch.inference_mode():
        for index, box in enumerate(boxes, start=1):
            face = crop_with_padding(rgb, box)
            if face.size == 0:
                continue

            tensor = preprocess(face).unsqueeze(0).to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                age_out, label_logits = model(tensor)

            age = float(np.clip(age_out.float().cpu().item(), 0, 116))
            probs = torch.softmax(label_logits.float(), dim=1)[0].cpu().numpy()
            label_id = int(np.argmax(probs))
            score = float(probs[label_id])

            x, y, w, h = box
            # Scale annotation thickness with image resolution so it remains
            # visible after Streamlit resizes large uploaded images.
            min_side = min(rgb.shape[:2])
            line_thickness = max(4, int(round(min_side * 0.006)))
            font_scale = max(0.8, min_side / 900)
            text_thickness = max(2, int(round(line_thickness * 0.65)))
            cv2.rectangle(
                annotated,
                (x, y),
                (x + w, y + h),
                (0, 220, 100),
                line_thickness,
            )
            label_text = f"Face {index}: ~{age:.0f}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness
            )
            label_y = y - 10 if y - text_h - 16 >= 0 else y + text_h + 16
            cv2.rectangle(
                annotated,
                (x, max(0, label_y - text_h - 10)),
                (min(rgb.shape[1] - 1, x + text_w + 12), min(rgb.shape[0] - 1, label_y + baseline + 4)),
                (0, 150, 70),
                thickness=-1,
            )
            cv2.putText(
                annotated,
                label_text,
                (x + 6, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                text_thickness,
                cv2.LINE_AA,
            )
            results.append((index, age, GENDER_NAMES[label_id], score, box))

    st.subheader("Kết quả phát hiện")
    st.image(annotated, use_container_width=True)
    with st.expander("Xem ảnh gốc"):
        st.image(rgb, use_container_width=True)

    st.subheader(f"Kết quả: {len(results)} khuôn mặt")
    for index, age, label, score, box in results:
        with st.container(border=True):
            a, b, c = st.columns(3)
            a.metric(f"Khuôn mặt {index}", f"~{age:.0f} tuổi")
            b.metric("Nhãn dataset", label)
            if show_scores:
                c.metric("Điểm softmax", f"{score * 100:.1f}%")
            st.caption(
                f"Bounding box (x, y, width, height): {box}. "
                "Điểm softmax chưa được calibration."
            )


max_faces = st.sidebar.slider("Số khuôn mặt tối đa", 1, 20, 10)
show_scores = st.sidebar.checkbox("Hiển thị điểm phân loại", value=True)
model_url = get_model_url()

try:
    checkpoint_path = ensure_checkpoint(model_url)
except Exception as exc:
    checkpoint_path = None
    st.error(f"Không tải được checkpoint: {exc}")

if checkpoint_path is None:
    st.info(
        "Chưa có checkpoint. Đặt models/best_model.pth cạnh app.py khi chạy local, "
        "hoặc cấu hình MODEL_URL trong Streamlit Secrets để app tải model."
    )
else:
    st.subheader("Chọn cách nhập ảnh")
    input_mode = st.radio(
        "Nguồn ảnh",
        ["Upload ảnh", "Webcam"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if input_mode == "Upload ảnh":
        uploaded_file = st.file_uploader(
            "Chọn ảnh từ máy tính",
            type=["jpg", "jpeg", "png", "webp"],
            key="image_uploader",
        )
        if uploaded_file is not None:
            try:
                process_image(uploaded_file, checkpoint_path, max_faces, show_scores)
            except Exception as exc:
                st.error(f"Không thể xử lý ảnh tải lên: {exc}")
    else:
        st.caption(
            "Cho phép trình duyệt truy cập camera, căn chỉnh khuôn mặt rồi nhấn "
            "Take Photo để chụp. Đây là chụp ảnh tĩnh, không phải luồng video liên tục."
        )
        camera_file = st.camera_input(
            "Chụp ảnh bằng webcam",
            key="webcam_capture",
        )
        if camera_file is not None:
            try:
                process_image(camera_file, checkpoint_path, max_faces, show_scores)
            except Exception as exc:
                st.error(f"Không thể xử lý ảnh từ webcam: {exc}")
