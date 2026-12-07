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

# COVID-19 Radiography Classification (eva02_base)

Fine-tuned `eva02_base_patch14_224` trên bộ dữ liệu [tawsifurrahman/covid19-radiography-database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) cho bài toán phân loại 4 lớp ảnh X-quang ngực: `COVID`, `Lung_Opacity`, `Normal`, `Viral Pneumonia`.

## Model & Training Configuration

- **Architecture:** `eva02_base_patch14_224`
- **Input size:** `224x224` RGB (mean=`[0.485, 0.456, 0.406]`, std=`[0.229, 0.224, 0.225]`)
- **Classes (4):** `COVID`, `Lung_Opacity`, `Normal`, `Viral Pneumonia`
- **Exported weights:** `model.safetensors`, `model.onnx` (opset 17, dynamic batch)
- **2-Stage Training:** 2 epochs warmup head (`lr=0.001`) + tối đa 8 epochs fine-tune (`lr=3e-05`, CosineAnnealingLR, patience=3)
- **Batch size / Optimization:** `16`/GPU x 1 GPU x accum `2` (effective `32`), FP16 AMP, `label_smoothing=0.05`, `use_class_weights=True`

## Evaluation Metrics

- **Best Validation Macro-F1:** `0.9598`
- **Test Accuracy:** `0.9615`
- **Test Macro-F1:** `0.9690`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| COVID | 0.9851 | 0.9888 | 0.9869 | 535 |
| Lung_Opacity | 0.9351 | 0.9424 | 0.9387 | 902 |
| Normal | 0.9658 | 0.9595 | 0.9626 | 1529 |
| Viral Pneumonia | 0.9851 | 0.9900 | 0.9876 | 201 |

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
model = timm.create_model("hf-hub:hhoangduy2126/covid-19-radiography-eva02-base", pretrained=True).eval()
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
