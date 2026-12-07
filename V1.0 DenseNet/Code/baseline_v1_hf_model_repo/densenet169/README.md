---
license: apache-2.0
library_name: pytorch
pipeline_tag: image-classification
tags:
- pytorch
- onnx
- image-classification
- medical-imaging
- chest-xray
- covid-19
datasets:
- tawsifurrahman/covid19-radiography-database
---

# Phân loại ảnh X-quang ngực COVID-19 (DenseNet-169)

Mô hình *DenseNet-169* thuộc hệ thống phân loại ảnh X-quang ngực được xây dựng trong phạm vi học phần *Trí tuệ nhân tạo (INT3401)* tại *Trường Đại học Công nghệ – Đại học Quốc gia Hà Nội (VNU-UET)*.

Mô hình được tinh chỉnh (fine-tune) trên bộ dữ liệu [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) nhằm tự động phân loại ảnh X-quang lồng ngực vào 4 nhóm:

- COVID: Tổn thương phổi do COVID-19.
- Lung_Opacity: Tổn thương mờ phổi (không do COVID-19).
- Normal: Phim X-quang phổi bình thường.
- Viral Pneumonia: Viêm phổi do virus khác.

## Cấu hình mô hình & Quá trình huấn luyện

- *Kiến trúc mạng:* densenet169 (torchvision)
- *Dữ liệu đầu vào:* Ảnh RGB kích thước 224 × 224, chuẩn hóa theo chuẩn ImageNet (mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]).
- *Số lớp phân loại (4 lớp):* COVID, Lung_Opacity, Normal, Viral Pneumonia.
- *Định dạng trọng số xuất ra:*
  - model.safetensors: Định dạng lưu trọng số an toàn, tối ưu cho PyTorch.
  - model.onnx: Định dạng ONNX (opset 17, hỗ trợ dynamic batch) phục vụ suy luận đa nền tảng và chạy trực tiếp trên trình duyệt.
- *Chiến lược huấn luyện 2 giai đoạn:*
  1. Giai đoạn 1 — Khởi động lớp phân loại (Warmup Head): Đóng băng backbone trong 2 epoch, chỉ huấn luyện lớp classifier cuối với tốc độ học lr = 0.001 để ổn định trọng số đầu ra.
  2. Giai đoạn 2 — Tinh chỉnh toàn mạng (Full Fine-tune): Mở khóa toàn bộ mô hình, huấn luyện tối đa 8 epoch với lr = 0.0001, lịch giảm tốc độ học CosineAnnealingLR và dừng sớm (patience = 3).
- *Tối ưu hóa & Cân bằng lớp:*
  - Batch size thực tế: 32 (32`/GPU × 1 GPU × accum_steps = 1`).
  - Tăng tốc tính toán bằng độ chính xác hỗn hợp *FP16 AMP*.
  - Giảm quá khớp (overfitting) bằng label_smoothing = 0.05 và cân bằng mẫu giữa các lớp bệnh bằng trọng số lớp (use_class_weights = True).

## Kết quả đánh giá

- *Validation Macro-F1 tốt nhất:* 0.9612
- *Độ chính xác trên tập kiểm thử (Test Accuracy):* 0.9608 (96,08%)
- *Macro-F1 trên tập kiểm thử (Test Macro-F1):* 0.9692

| Lớp bệnh | Precision | Recall | F1-Score | Số mẫu (Support) |
| :--- | :---: | :---: | :---: | :---: |
| COVID | 0.9869 | 0.9888 | 0.9879 | 535 |
| Lung_Opacity | 0.9399 | 0.9357 | 0.9378 | 902 |
| Normal | 0.9602 | 0.9621 | 0.9611 | 1529 |
| Viral Pneumonia | 0.9900 | 0.9900 | 0.9900 | 201 |

*Nhận xét nhanh:* Mô hình đạt độ cân bằng rất cao giữa Precision và Recall trên cả 4 lớp, đặc biệt nổi bật ở Viral Pneumonia (Precision, Recall và F1 đều đạt 0.9900) và COVID (F1 = 0.9879). Với nhóm khó phân tách là Lung_Opacity, độ sâu lớn hơn của DenseNet-169 giúp cân bằng tốt giữa Precision (0.9399) và Recall (0.9357), hạn chế bỏ sót các vùng mờ phổi nhẹ.

## Trực quan hóa kết quả

### Đường cong huấn luyện (Training Curves)
Biểu đồ theo dõi quá trình giảm hàm mất mát (Train/Val Loss) và mức độ cải thiện của Validation Macro-F1 qua các epoch:
![Training Curves](assets/training_curves.png)

### Ma trận nhầm lẫn (Confusion Matrix)
Phân bố chi tiết kết quả dự đoán so với nhãn thực tế trên tập kiểm thử gồm 3.167 ảnh độc lập:
![Confusion Matrix](assets/confusion_matrix.png)

### Giải thích mô hình bằng Grad-CAM
Bản đồ nhiệt thể hiện vùng ảnh X-quang mà mô hình tập trung chú ý nhất khi đưa ra quyết định phân loại cho từng nhóm bệnh:
![Grad-CAM Visualization](assets/grad_cam.png)

## Hướng dẫn sử dụng

### 1. Suy luận với PyTorch

import json
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

repo_id = "hhoangduy2126/covid-19-radiography-densenet169"

# Tải cấu hình tiền xử lý và trọng số từ Hugging Face Hub
with open(hf_hub_download(repo_id=repo_id, filename="config.json"), encoding="utf-8") as f:
    cfg_data = json.load(f)
state_dict = load_file(hf_hub_download(repo_id=repo_id, filename="model.safetensors"))

# Khởi tạo kiến trúc DenseNet-169 và nạp trọng số
model = getattr(models, "densenet169")(weights=None)
model.classifier = nn.Linear(model.classifier.in_features, cfg_data["num_classes"])
model.load_state_dict(state_dict)
model.eval()

# Tiền xử lý ảnh đầu vào khớp với quá trình huấn luyện
tfms = transforms.Compose([
    transforms.Resize((cfg_data["preprocessing"]["img_size"], cfg_data["preprocessing"]["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize(cfg_data["preprocessing"]["mean"], cfg_data["preprocessing"]["std"]),
])

# Dự đoán trên một ảnh X-quang bất kỳ
image = Image.open("chest_xray.png").convert("RGB")
with torch.no_grad():
    probs = model(tfms(image).unsqueeze(0)).softmax(dim=-1)[0]

labels = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
pred_idx = probs.argmax().item()
print(f"Dự đoán: {labels[pred_idx]} ({probs[pred_idx]:.2%})")

### 2. Suy luận với ONNX Runtime / Web Demo (Static Space)

import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
# x: mảng float32 kích thước (1, 3, 224, 224) đã chuẩn hóa RGB theo mean/std trong config.json
logits = session.run(["logits"], {"input": x})[0]

## Thông tin học thuật & Miễn trừ trách nhiệm

- *Bối cảnh thực hiện:* Dự án môn học *Trí tuệ nhân tạo (INT3401)* — Trường Đại học Công nghệ, Đại học Quốc gia Hà Nội (*VNU-UET*).
- *Giới hạn sử dụng:* Mô hình được phát triển phục vụ mục đích học tập, nghiên cứu và đánh giá kỹ thuật thị giác máy tính. Kết quả dự đoán chỉ mang tính tham khảo và *không thay thế* cho chẩn đoán lâm sàng của bác sĩ chuyên khoa.
