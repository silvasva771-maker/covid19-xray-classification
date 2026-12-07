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

# COVID-19 Radiography Classification (densenet121)

Fine-tuned `densenet121` trên bộ dữ liệu [tawsifurrahman/covid19-radiography-database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) cho bài toán phân loại 4 lớp ảnh X-quang ngực: `COVID`, `Lung_Opacity`, `Normal`, `Viral Pneumonia`.

## Model & Training Configuration

- **Architecture:** `densenet121`
- **Input size:** `224x224` RGB (mean=`[0.485, 0.456, 0.406]`, std=`[0.229, 0.224, 0.225]`)
- **Classes (4):** `COVID`, `Lung_Opacity`, `Normal`, `Viral Pneumonia`
- **Exported weights:** `model.safetensors`, `model.onnx` (opset 17, dynamic batch)
- **2-Stage Training:** 2 epochs warmup head (`lr=0.001`) + tối đa 8 epochs fine-tune (`lr=0.0001`, CosineAnnealingLR, patience=3)
- **Batch size / Optimization:** `32`/GPU x 1 GPU x accum `1` (effective `32`), FP16 AMP, `label_smoothing=0.05`, `use_class_weights=True`

## Evaluation Metrics

- **Best Validation Macro-F1:** `0.9600`
- **Test Accuracy:** `0.9621`
- **Test Macro-F1:** `0.9711`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| COVID | 0.9870 | 0.9907 | 0.9888 | 535 |
| Lung_Opacity | 0.9489 | 0.9268 | 0.9377 | 902 |
| Normal | 0.9567 | 0.9686 | 0.9626 | 1529 |
| Viral Pneumonia | 0.9950 | 0.9950 | 0.9950 | 201 |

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
import json
import torch.nn as nn
from torchvision import models, transforms
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
repo_id = "hhoangduy2126/covid-19-radiography-densenet121"
with open(hf_hub_download(repo_id=repo_id, filename="config.json"), encoding="utf-8") as f:
    cfg_data = json.load(f)
state_dict = load_file(hf_hub_download(repo_id=repo_id, filename="model.safetensors"))
model = getattr(models, "densenet121")(weights=None)
model.classifier = nn.Linear(model.classifier.in_features, cfg_data["num_classes"])
model.load_state_dict(state_dict)
model.eval()
tfms = transforms.Compose([
    transforms.Resize((cfg_data["preprocessing"]["img_size"], cfg_data["preprocessing"]["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize(cfg_data["preprocessing"]["mean"], cfg_data["preprocessing"]["std"]),
])
image = Image.open("chest_xray.png").convert("RGB")
with torch.no_grad():
    probs = model(tfms(image).unsqueeze(0)).softmax(dim=-1)[0]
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
