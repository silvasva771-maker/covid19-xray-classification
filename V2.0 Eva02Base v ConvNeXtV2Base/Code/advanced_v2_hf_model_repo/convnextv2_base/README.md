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

# COVID-19 Radiography Classification (convnextv2_base)

Fine-tuned `convnextv2_base.fcmae_ft_in22k_in1k` trên bộ dữ liệu [tawsifurrahman/covid19-radiography-database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) cho bài toán phân loại 4 lớp ảnh X-quang ngực: `COVID`, `Lung_Opacity`, `Normal`, `Viral Pneumonia`.

## Model & Training Configuration

- **Architecture:** `convnextv2_base.fcmae_ft_in22k_in1k`
- **Input size:** `224x224` RGB (mean=`[0.485, 0.456, 0.406]`, std=`[0.229, 0.224, 0.225]`)
- **Classes (4):** `COVID`, `Lung_Opacity`, `Normal`, `Viral Pneumonia`
- **Exported weights:** `model.safetensors`, `model.onnx` (opset 17, dynamic batch)
- **2-Stage Training:** 2 epochs warmup head (`lr=0.001`) + tối đa 8 epochs fine-tune (`lr=3e-05`, CosineAnnealingLR, patience=3)
- **Batch size / Optimization:** `16`/GPU x 1 GPU x accum `2` (effective `32`), FP16 AMP, `label_smoothing=0.05`, `use_class_weights=True`

## Evaluation Metrics

- **Best Validation Macro-F1:** `0.9644`
- **Test Accuracy:** `0.9621`
- **Test Macro-F1:** `0.9710`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| COVID | 0.9981 | 0.9850 | 0.9915 | 535 |
| Lung_Opacity | 0.9389 | 0.9368 | 0.9378 | 902 |
| Normal | 0.9597 | 0.9647 | 0.9622 | 1529 |
| Viral Pneumonia | 0.9901 | 0.9950 | 0.9926 | 201 |

## Visualizations

### Training Curves
![Training Curves](assets/training_curves.png)

### Confusion Matrix
![Confusion Matrix](assets/confusion_matrix.png)

### Grad-CAM Visualization
![Grad-CAM Visualization](assets/grad_cam.png)

## Usage (PyTorch)

```python
import torch
from PIL import Image
import timm
model = timm.create_model("hf-hub:hhoangduy2126/covid-19-radiography-convnextv2-base", pretrained=True).eval()
data_cfg = timm.data.resolve_model_data_config(model)
transform = timm.data.create_transform(**data_cfg, is_training=False)
image = Image.open("chest_xray.png").convert("RGB")
with torch.no_grad():
    probs = model(transform(image).unsqueeze(0)).softmax(dim=-1)[0]
labels = ['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']
pred_idx = probs.argmax().item()
print(f"Prediction: {labels[pred_idx]} ({probs[pred_idx]:.2%})")
```

## Usage (ONNX Runtime / Static Space)

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
# x: float32 array shape (1, 3, 224, 224) đã chuẩn hóa RGB theo mean/std trong config
logits = session.run(["logits"], {"input": x})[0]
```
