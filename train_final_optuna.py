from utils_hpo import (
    seed_everything, evaluate_val_acc,
    build_dataloaders, build_fresh_hybrid_v2, get_discriminative_optimizer,
    compute_disgust_f1, device, ram_checkpoint
)
import torch
import torch.nn as nn
from collections import Counter
import gc
import time
import sys

# Optuna Trial 2 Hyperparameters
LR_BACKBONE = 8.71e-06
LR_HEAD = 4.62e-04
LABEL_SMOOTHING = 0.0319
LOSS_TYPE = "class_balanced"
BETA = 0.9293

print(f"--- TRAINING FINAL WITH OPTUNA TRIAL 2 HYPERPARAMETERS ---")
print(f"LR_BACKBONE={LR_BACKBONE:.2e}, LR_HEAD={LR_HEAD:.2e}, LABEL_SMOOTHING={LABEL_SMOOTHING:.4f}")
print(f"LOSS_TYPE={LOSS_TYPE}, BETA={BETA:.4f}")

seed_everything(42)
train_loader, val_loader, class_counts_ft = build_dataloaders()
counts = Counter(class_counts_ft)
total_samples = len(class_counts_ft)
num_classes = len(counts)

if LOSS_TYPE == "class_balanced":
    weights = []
    for i in range(num_classes):
        effective_num = 1.0 - (BETA ** counts[i])
        weights.append((1.0 - BETA) / effective_num)
    weights = torch.tensor(weights, dtype=torch.float32)
    weights = weights / torch.sum(weights) * num_classes
    weights = weights.to(device)
else:
    weights = torch.tensor([total_samples / (num_classes * counts[i]) for i in range(num_classes)], dtype=torch.float32).to(device)

def train_with_val_checkpointing(model, train_loader, val_loader, optimizer, criterion, max_epochs=35, patience=6, best_model_path='models/best_ft_hibrido_v2_optuna.pth', verbose=True):
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5, verbose=verbose)
    stall_count, best_val_acc = 0, 0.0
    for epoch in range(max_epochs):
        model.train()
        running_loss, start_time = 0.0, time.time()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            if hasattr(outputs, 'logits'): outputs = outputs.logits
            loss = criterion(outputs, labels)
            loss.backward(); optimizer.step()
            running_loss += loss.item()
            del inputs, labels, outputs, loss
        
        torch.cuda.empty_cache(); gc.collect()
        
        avg_loss = running_loss / len(train_loader)
        val_acc = evaluate_val_acc(model, val_loader)
        
        # Check LR before step
        current_lr_head = optimizer.param_groups[0]['lr']
        scheduler.step(val_acc)
        new_lr_head = optimizer.param_groups[0]['lr']
        if new_lr_head < current_lr_head:
            print(f"    [SCHEDULER INTERVENTION] LR reduced from {current_lr_head:.2e} to {new_lr_head:.2e} at epoch {epoch+1}")
        
        if verbose: print(f"Epoch {epoch+1}/{max_epochs} - Train Loss: {avg_loss:.4f} - Val Acc: {val_acc:.4f} - LR Head: {optimizer.param_groups[0]['lr']:.2e} - Time: {time.time()-start_time:.1f}s")
        sys.stdout.flush()
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            stall_count = 0
            torch.save(model.state_dict(), best_model_path)
            if verbose: print(f" -> Nuevo mejor modelo guardado (Val Acc: {val_acc:.4f})")
        else:
            stall_count += 1
            if stall_count >= patience:
                if verbose: print(f"Convergencia de Validacion alcanzada en Epoca {epoch+1} (Patience={patience}).")
                break
                
    if verbose: print(f"Restaurando el mejor modelo (Val Acc: {best_val_acc:.4f})...")
    model.load_state_dict(torch.load(best_model_path, weights_only=True, map_location=device))
    return best_val_acc

model_ft = build_fresh_hybrid_v2("models/temp_hibrido_v2.pth")
opt_ft = get_discriminative_optimizer(model_ft, lr_backbone=LR_BACKBONE, lr_head=LR_HEAD)
criterion_ft = nn.CrossEntropyLoss(weight=weights, label_smoothing=LABEL_SMOOTHING)

best_model_path = 'models/best_ft_hibrido_v2_optuna.pth'
best_val_acc = train_with_val_checkpointing(model_ft, train_loader, val_loader, opt_ft, criterion_ft, max_epochs=35, patience=6, best_model_path=best_model_path)

disgust_f1 = compute_disgust_f1(model_ft, val_loader)
print(f"FINAL VAL EVALUATION -> Val Acc: {best_val_acc:.4f} | Disgust F1: {disgust_f1:.4f}")

# Now evaluate on TEST sets (RAF-DB and FER-2013)
# Note: we need evaluate_model and the test loaders from notebook
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, matthews_corrcoef, cohen_kappa_score

def evaluate_model(model, dataloader, dataset_name):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            if hasattr(outputs, 'logits'): outputs = outputs.logits
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    f1_mac = f1_score(all_labels, all_preds, average='macro')
    f1_wei = f1_score(all_labels, all_preds, average='weighted')
    mcc = matthews_corrcoef(all_labels, all_preds)
    kappa = cohen_kappa_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, digits=4)
    
    print(f"\\n--- Resultados para {dataset_name} ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Macro: {f1_mac:.4f}")
    print(f"F1 Weighted: {f1_wei:.4f}")
    print(f"MCC: {mcc:.4f}")
    print(f"Kappa: {kappa:.4f}")
    print("Classification Report:")
    print(report)
    return acc, f1_mac, f1_wei

# Build Test DataLoaders exactly as in notebook
test_transform_eff = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_dataset_raf = datasets.ImageFolder(root='data/RAF-DB/test', transform=test_transform_eff)
test_loader_raf = DataLoader(test_dataset_raf, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

test_dataset_fer = datasets.ImageFolder(root='data/FER-2013/test', transform=test_transform_eff)
test_loader_fer = DataLoader(test_dataset_fer, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

evaluate_model(model_ft, test_loader_raf, "RAF-DB Test (Optuna Trial 2)")
evaluate_model(model_ft, test_loader_fer, "FER-2013 Test (Optuna Trial 2)")

del model_ft, opt_ft, criterion_ft
torch.cuda.empty_cache(); gc.collect()
print("FINISHED ALL")
