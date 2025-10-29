import torch
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import numpy as np
import random

# -----------------------------
# Configuration
# -----------------------------
MODEL_NAME = "prithivMLmods/Deep-Fake-Detector-v2-Model"
BATCH_SIZE = 128  # good for 16GB GPU
NUM_SAMPLES = 1000  # limit dataset for faster evaluation
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Load Dataset and Sample Subset
# -----------------------------
dataset = load_dataset("PrithivMLmods/DeepFake-and-Real-Images")["test"]
if len(dataset) > NUM_SAMPLES:
    dataset = dataset.shuffle(seed=42).select(range(NUM_SAMPLES))

# -----------------------------
# Load Model and Processor
# -----------------------------
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForImageClassification.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()

# -----------------------------
# DataLoader
# -----------------------------
def collate_fn(batch):
    images = [x["image"] for x in batch]
    labels = [x["label"] for x in batch]
    inputs = processor(images=images, return_tensors="pt")
    inputs["labels"] = torch.tensor(labels)
    return inputs

dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)

# -----------------------------
# Evaluation Loop
# -----------------------------
all_preds, all_labels = [], []

with torch.no_grad():
    for batch in dataloader:
        inputs = {k: v.to(DEVICE) for k, v in batch.items()}
        outputs = model(**inputs)
        preds = outputs.logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(inputs["labels"].cpu().numpy())

# -----------------------------
# Metrics
# -----------------------------
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=["Fake", "Real"]))

cm = confusion_matrix(all_labels, all_preds)
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.show()

# -----------------------------
# ROC Curve
# -----------------------------
# If your model has 2 output classes
probs = []
with torch.no_grad():
    for batch in dataloader:
        inputs = {k: v.to(DEVICE) for k, v in batch.items()}
        outputs = model(**inputs)
        probs.extend(torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy())

fpr, tpr, _ = roc_curve(all_labels, probs)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

print(f"ROC AUC: {roc_auc:.4f}")
