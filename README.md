# COVID-19 Chest X-Ray Classification: From CNN Baselines (DenseNet) to Self-Supervised Vision Backbones (EVA-02 & ConvNeXt V2)

Kho lưu trữ mã nguồn, kết quả đánh giá định lượng, trực quan hóa vùng tập trung (Grad-CAM) và trọng số mô hình đã tinh chỉnh cho bài toán phân loại tự động 4 nhóm bệnh lý trên ảnh X-quang lồng ngực: **`COVID`**, **`Lung_Opacity`**, **`Normal`**, và **`Viral Pneumonia`**.

---

## 1. Tổng quan & Mục tiêu nghiên cứu

Bài toán phân loại ảnh X-quang phổi đối mặt với hai thách thức chính: **mất cân bằng dữ liệu giữa các lớp** (lớp `Normal` chiếm tỷ lệ lớn hơn nhiều so với `Viral Pneumonia` và `COVID`) và **sự chồng lấp đặc trưng hình thái mờ phổi** giữa viêm phổi do COVID-19 với các tổn thương mờ phổi thông thường (`Lung_Opacity`).

Dự án tiến hành so sánh đối chứng có kiểm soát giữa hai thế hệ kiến trúc trên cùng một quy trình tiền xử lý và phân chia dữ liệu:
* **V1.0 (Baseline — Supervised CNN):** `DenseNet-121` và `DenseNet-169` tiền huấn luyện có giám sát trên ImageNet.
* **V2.0 (Advanced — Self-Supervised Vision Transformer & Modern ConvNet):** `EVA-02 Base` (`eva02_base_patch14_224`, tiền huấn luyện Masked Image Modeling — MIM) và `ConvNeXt V2 Base` (`convnextv2_base.fcmae_ft_in22k_in1k`, tiền huấn luyện Fully Convolutional Masked Autoencoder — FCMAE).

---

## 2. Cấu trúc kho lưu trữ

```text
covid19-xray-classification/
├── V1.0 DenseNet/
│   └── Code/
│       ├── baseline_v1_hf_model_repo/      # Cấu hình & biểu đồ đánh giá DenseNet-121, DenseNet-169
│       │   ├── densenet121/assets/
│       │   └── densenet169/assets/
│       └── baseline_v1_onnx_space/         # Mã nguồn ứng dụng suy luận ONNX cho V1.0
│           ├── densenet121/
│           └── densenet169/
└── V2.0 Eva02Base v ConvNeXtV2Base/
    └── Code/
        ├── advanced_v2_hf_model_repo/      # Cấu hình & biểu đồ đánh giá EVA-02 Base, ConvNeXt V2 Base
        │   ├── eva02_base/assets/
        │   └── convnextv2_base/assets/
        └── advanced_v2_onnx_space/         # Mã nguồn ứng dụng suy luận ONNX cho V2.0
            ├── eva02_base/
            └── convnextv2_base/
