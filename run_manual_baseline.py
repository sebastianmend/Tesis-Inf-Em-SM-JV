from utils_hpo import (
    seed_everything, evaluate_val_acc,
    build_dataloaders, build_fresh_hybrid_v2, get_discriminative_optimizer,
    train_one_epoch, compute_disgust_f1, device
)
import torch
import torch.nn as nn
from collections import Counter
import gc

seed_everything(42)
train_loader, val_loader, class_counts_ft = build_dataloaders()

counts = Counter(class_counts_ft)
total_samples = len(class_counts_ft)
num_classes = len(counts)
naive_weights = torch.tensor([total_samples / (num_classes * counts[i]) for i in range(num_classes)], dtype=torch.float32).to(device)

model = build_fresh_hybrid_v2("models/temp_hibrido_v2.pth")
optimizer = get_discriminative_optimizer(model, 1e-6, 1e-4)
criterion = nn.CrossEntropyLoss(weight=naive_weights, label_smoothing=0.1)

best_val_acc = 0.0
for epoch in range(8):
    _ = train_one_epoch(model, train_loader, optimizer, criterion)
    val_acc = evaluate_val_acc(model, val_loader)
    best_val_acc = max(best_val_acc, val_acc)

disgust_f1 = compute_disgust_f1(model, val_loader)

print(f"MANUAL BASELINE (Epoch 8) -> Val Acc: {best_val_acc:.4f} | Disgust F1: {disgust_f1:.4f}")

del model, optimizer, criterion
torch.cuda.empty_cache()
gc.collect()
