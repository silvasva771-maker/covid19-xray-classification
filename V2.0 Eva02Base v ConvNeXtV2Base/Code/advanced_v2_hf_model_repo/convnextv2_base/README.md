---
license: apache-2.0
library_name: timm
pipeline_tag: image-classification
tags:
- timm
- onnx
- image-classification
- medical-imaging
- chest-xray
- covid-19
datasets:
- tawsifurrahman/covid19-radiography-database
---

# Phân loại ảnh X-quang ngực COVID-19 (ConvNeXt V2 Base)

Mô hình *ConvNeXt V2 Base* (kiến trúc mạng tích chập hiện đại — Modern ConvNet) thuộc hệ thống phân loại ảnh X-quang ngực được xây dựng trong phạm vi học phần *Trí tuệ nhân tạo (INT3401)* tại *Trường Đại học Công nghệ – Đại học Quốc gia Hà Nội (VNU-UET)*.

Mô hình được tinh chỉnh (fine-tune) trên bộ dữ liệu [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) nhằm tự động phân loại ảnh X-quang lồng ngực vào 4 nhóm:

- COVID: Tổn thương phổi do COVID-19.
- Lung_Opacity: Tổn thương mờ phổi (không do COVID-19).
- Normal: Phim X-quang phổi bình thường.
- Viral Pneumonia: Viêm phổi do virus khác.

## Cấu hình mô hình & Quá trình huấn luyện

- *Kiến trúc mạng:* convnextv2_base.fcmae_ft_in22k_in1k (timm — Modern ConvNet kết hợp lớp Global Response Normalization, tiền huấn luyện tự giám sát FCMAE trên ImageNet-22K và tinh chỉnh trên ImageNet-1K).
- *Dữ liệu đầu vào:* Ảnh RGB kích thước 224 × 224, chuẩn hóa theo chuẩn ImageNet (mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]).
- *Số lớp phân loại (4 lớp):* COVID, Lung_Opacity, Normal, Viral Pneumonia.
- *Định dạng trọng số xuất ra:*
  - model.safetensors: Định dạng lưu trọng số an toàn, tương thích trực tiếp với timm.
  - model.onnx: Định dạng ONNX (opset 17, hỗ trợ dynamic batch) phục vụ suy luận đa nền tảng và chạy trực tiếp trên trình duyệt.
- *Chiến lược huấn luyện 2 giai đoạn:*
  1. Giai đoạn 1 — Khởi động lớp phân loại (Warmup Head): Đóng băng backbone trong 2 epoch, chỉ huấn luyện lớp classifier cuối với tốc độ học lr = 0.001 để ổn định trọng số đầu ra.
  2. Giai đoạn 2 — Tinh chỉnh toàn mạng (Full Fine-tune): Mở khóa toàn bộ mô hình, huấn luyện tối đa 8 epoch với tốc độ học thấp lr = 3e-05, lịch giảm tốc độ học CosineAnnealingLR và dừng sớm (patience = 3).
- *Tối ưu hóa & Cân bằng lớp:*
  - Batch size thực tế: 32 (16`/GPU × 1 GPU × cộng dồn gradient accum_steps = 2`).
  - Tăng tốc tính toán và tối ưu VRAM bằng độ chính xác hỗn hợp *FP16 AMP*.
  - Giảm quá khớp (overfitting) bằng label_smoothing = 0.05 và cân bằng mẫu giữa các lớp bệnh bằng trọng số lớp (use_class_weights = True).

## Kết quả đánh giá

- *Validation Macro-F1 tốt nhất:* 0.9644
- *Độ chính xác trên tập kiểm thử (Test Accuracy):* 0.9621 (96,21%)
- *Macro-F1 trên tập kiểm thử (Test Macro-F1):* 0.9710

| Lớp bệnh | Precision | Recall | F1-Score | Số mẫu (Support) |
| :--- | :---: | :---: | :---: | :---: |
| COVID | 0.9981 | 0.9850 | 0.9915 | 535 |
| Lung_Opacity | 0.9389 | 0.9368 | 0.9378 | 902 |
| Normal | 0.9597 | 0.9647 | 0.9622 | 1529 |
| Viral Pneumonia | 0.9901 | 0.9950 | 0.9926 | 201 |

*Nhận xét nhanh:*
*ConvNeXt V2 Base* đạt hiệu năng tổng thể rất ấn tượng với Validation Macro-F1 (0.9644) và Test Macro-F1 (0.9710) thuộc nhóm cao nhất. Đặc biệt, mô hình đạt độ chuẩn xác gần như tuyệt đối trên nhóm COVID (Precision = 0.9981, F1 = 0.9915) và độ nhạy rất cao trên nhóm Viral Pneumonia (Recall = 0.9950, F1 = 0.9926), đồng thời duy trì sự cân bằng tốt giữa Precision và Recall trên hai nhóm dễ nhầm lẫn là Lung_Opacity và Normal.

## Trực quan hóa kết quả

### Đường cong huấn luyện (Training Curves)
Biểu đồ theo dõi quá trình giảm hàm mất mát (Train/Val Loss) và mức độ cải thiện của Validation Macro-F1 qua các epoch:
![Training Curves](assets/training_curves.png)

### Ma trận nhầm lẫn (Confusion Matrix)
Phân bố chi tiết kết quả dự đoán so với nhãn thực tế trên tập kiểm thử gồm 3.167 ảnh độc lập:
![Confusion Matrix](assets/confusion_matrix.png)

### Giải thích mô hình bằng Grad-CAM
Bản đồ nhiệt (trích xuất từ tầng đặc trưng sâu cuối cùng của kiến trúc ConvNeXt V2) thể hiện vùng ảnh X-quang mà mô hình tập trung chú ý nhất khi đưa ra quyết định phân loại cho từng nhóm bệnh:
![Grad-CAM Visualization](assets/grad_cam.png)

## Hướng dẫn sử dụng

### 1. Suy luận với PyTorch & timm

import torch
from PIL import Image
import timm

# Tải trực tiếp mô hình và cấu hình từ Hugging Face Hub
model = timm.create_model(
    "hf-hub:hhoangduy2126/covid-19-radiography-convnextv2base",
    pretrained=True,
).eval()

# Tự động thiết lập pipeline tiền xử lý ảnh theo config.json
data_cfg = timm.data.resolve_model_data_config(model)
transform = timm.data.create_transform(**data_cfg, is_training=False)

# Dự đoán trên một ảnh X-quang bất kỳ
image = Image.open("chest_xray.png").convert("RGB")
with torch.no_grad():
    probs = model(transform(image).unsqueeze(0)).softmax(dim=-1)[0]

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
