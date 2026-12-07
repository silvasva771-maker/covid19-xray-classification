# Phân loại ảnh X-Quang phổi phát hiện Bệnh lý hô hấp (Pneumonia / COVID-19 Detection)

Kho lưu trữ mã nguồn, kết quả đánh giá định lượng, trực quan hóa vùng tập trung (Grad-CAM) và trọng số mô hình đã tinh chỉnh cho bài toán phân loại tự động 4 nhóm bệnh lý trên ảnh X-quang lồng ngực: **`COVID`**, **`Lung_Opacity`**, **`Normal`**, và **`Viral Pneumonia`**.

---

## 1. Tổng hợp liên kết tài nguyên dự án

| Danh mục | Thành phần | Liên kết truy cập |
| :--- | :--- | :--- |
| **Demo Web trực tuyến** | Ứng dụng suy luận tương tác (Hugging Face Spaces) | [Hugging Face Spaces — ai-midterm-project](https://huggingface.co/spaces/hhoangduy2126/ai-midterm-project) |
| **Mã nguồn** | Kho lưu trữ GitHub chính thức | [GitHub — covid19-xray-classification](https://github.com/silvasva771-maker/covid19-xray-classification) |
| **Lưu trữ tổng hợp** | Toàn bộ tệp dự án, kết quả & trọng số | [Google Drive — Thư mục dự án](https://drive.google.com/drive/u/1/folders/16LROcw-sBjMAq_P__tnXeXJkk77okDTc) |
| **Notebooks thực nghiệm** | Phiên bản V1 (`DenseNet-121` / `DenseNet-169`) | [Google Colab — Notebook V1](https://colab.research.google.com/drive/16JwkSunG3LRUgCCs1WUWm6QbZ-5MU2J6?usp=sharing) |
| **Notebooks thực nghiệm** | Phiên bản V2 (`EVA-02 Base` / `ConvNeXt V2 Base`) | [Google Colab — Notebook V2](https://colab.research.google.com/drive/15ItDdgIAZxJ2PoqvX_ptFosPxM4sdDbi?usp=sharing) |
| **Hugging Face Model (V1.0)** | DenseNet-121 | [hhoangduy2126/covid-19-radiography-densenet121](https://huggingface.co/hhoangduy2126/covid-19-radiography-densenet121) |
| **Hugging Face Model (V1.0)** | DenseNet-169 | [hhoangduy2126/covid-19-radiography-densenet169](https://huggingface.co/hhoangduy2126/covid-19-radiography-densenet169) |
| **Hugging Face Model (V2.0)** | EVA-02 Base | [hhoangduy2126/covid-19-radiography-eva02base](https://huggingface.co/hhoangduy2126/covid-19-radiography-eva02base) |
| **Hugging Face Model (V2.0)** | ConvNeXt V2 Base | [hhoangduy2126/covid-19-radiography-convnextv2base](https://huggingface.co/hhoangduy2126/covid-19-radiography-convnextv2base) |

---

## 2. Tổng quan & Mục tiêu nghiên cứu

Bài toán phân loại ảnh X-quang phổi đối mặt với hai thách thức chính: **mất cân bằng dữ liệu giữa các lớp** (lớp `Normal` chiếm tỷ lệ lớn hơn nhiều so với `Viral Pneumonia` và `COVID`) và **sự chồng lấp đặc trưng hình thái mờ phổi** giữa viêm phổi do COVID-19 với các tổn thương mờ phổi thông thường (`Lung_Opacity`).

Dự án tiến hành so sánh đối chứng có kiểm soát giữa hai thế hệ kiến trúc trên cùng một quy trình tiền xử lý và phân chia dữ liệu:
- **V1.0 (Baseline — Supervised CNN):** `DenseNet-121` và `DenseNet-169` tiền huấn luyện có giám sát trên ImageNet.
- **V2.0 (Advanced — Self-Supervised Vision Transformer & Modern ConvNet):** `EVA-02 Base` (`eva02_base_patch14_224`, tiền huấn luyện Masked Image Modeling — MIM) và `ConvNeXt V2 Base` (`convnextv2_base.fcmae_ft_in22k_in1k`, tiền huấn luyện Fully Convolutional Masked Autoencoder — FCMAE).

---

## 3. Cấu trúc kho lưu trữ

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
