# Age & Gender-label Estimation with ResNet34

Ứng dụng Computer Vision dùng **ResNet34 transfer learning + Streamlit** để ước lượng tuổi (regression) và phân loại nhãn nhị phân Male/Female theo annotation của UTKFace; hỗ trợ một hoặc nhiều khuôn mặt trong ảnh.

> **Giới hạn sử dụng:** Kết quả chỉ là ước lượng từ ảnh, không xác định tuổi thật hoặc bản dạng giới. Nhãn Male/Female chỉ phản ánh nhãn của dataset. Không dùng cho giám sát, xác minh danh tính hoặc quyết định ảnh hưởng đến quyền lợi cá nhân.

## Streamlit Community Cloud

Repository chứa mã nguồn; checkpoint `best_model.pth` (~86 MB) được để ngoài Git. Để app hoạt động, host checkpoint ở URL tải trực tiếp và thêm secret:

```toml
MODEL_URL = "https://your-host/direct-download/model.pth"
```

Trong Streamlit Community Cloud: App → Settings → Secrets. URL phải trả về bytes của file `.pth`, không phải trang preview. App cũng đọc biến môi trường `MODEL_URL`.

Nếu chạy local, đặt checkpoint tại `models/best_model.pth`.

## Chạy local

Python 3.10–3.12:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Dataset & training

Dataset: [UTKFace](https://susanqq.github.io/UTKFace/). Kiểm tra điều khoản dataset trước khi sử dụng; không commit ảnh dataset lên GitHub. Đặt ảnh tại `data/UTKFace/`. Filename convention: `age_gender_race_timestamp.jpg`; gender 0/1 là nhãn dataset.

```bash
python -m training.train --epochs 20 --batch-size 32 --workers 2
python -m training.evaluate --checkpoint models/best_model.pth
```

Training lưu checkpoint tốt nhất vào `models/best_model.pth` và split manifest vào `outputs/data_split.json`. Random split theo ảnh không đảm bảo identity-disjoint; ảnh cùng danh tính có thể xuất hiện ở nhiều tập.

## Checkpoint security

Checkpoint phải tương thích với `AgeGenderResNet34` và chứa `model_state_dict` (hoặc raw state dict). Chỉ tải checkpoint từ nguồn tin cậy: PyTorch pickle có thể chứa mã thực thi.

## Face detection

Bản hiện tại dùng OpenCV Haar Cascade: nhẹ, không cần weights riêng, nhưng có thể bỏ sót mặt nghiêng, nhỏ, che khuất hoặc thiếu sáng.
