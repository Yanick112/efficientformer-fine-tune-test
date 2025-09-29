from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image, ImageOps
import torch

model_dir = "./model/efficientformer-l1-300"


processor = AutoImageProcessor.from_pretrained("snap-research/efficientformer-l1-300",cache_dir=model_dir)
model = AutoModelForImageClassification.from_pretrained("snap-research/efficientformer-l1-300",cache_dir=model_dir)

image = Image.open("cat.png")
image = ImageOps.exif_transpose(image).convert("RGB")

inputs = processor(image, return_tensors="pt")

with torch.no_grad():
    logits = model(**inputs).logits

probs = torch.softmax(logits, dim=-1)[0]
top5 = torch.topk(probs, k=5)

id2label = model.config.id2label
if not id2label or any(v.startswith("LABEL_") for v in id2label.values()):
    from torchvision.models import ResNet50_Weights
    classes = ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
    id2label = {i: c for i, c in enumerate(classes)}

for p, idx in zip(top5.values.tolist(), top5.indices.tolist()):
    print(f"{id2label[idx]}: {p:.4f}")