import json
import os
from pathlib import Path

classes = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
models = ['V1', 'V2', 'Optuna2']
splits = ['Train', 'Val', 'Test-RAF', 'Test-FER']

# Load all metrics
metrics = {}
for m in models:
    metrics[m] = {}
    for s in splits:
        p = f'results/metrics/{m}_{s}.json'
        with open(p, 'r') as f:
            metrics[m][s] = json.load(f)

print("=== TABLA ROC-AUC MACRO Y PONDERADO ===")
print("| Modelo | Partición | ROC-AUC Macro | ROC-AUC Ponderado |")
print("|---|---|---|---|")
for m in models:
    for s in splits:
        mac = metrics[m][s]['roc_auc_ovr']['macro']
        wei = metrics[m][s]['roc_auc_ovr']['weighted']
        print(f"| {m} | {s} | {mac:.4f} | {wei:.4f} |")

print("\n=== TABLA ROC-AUC POR CLASE ===")
header = "| Modelo | Partición | " + " | ".join(classes) + " |"
sep = "|---|---|" + "|".join(["---"] * 7) + "|"
print(header)
print(sep)
for m in models:
    for s in splits:
        cls_auc = metrics[m][s]['roc_auc_ovr']['class']
        row = f"| {m} | {s} | " + " | ".join([f"{x:.4f}" for x in cls_auc]) + " |"
        print(row)

print("\n=== TABLA AUC-PR (MACRO Y POR CLASE) ===")
header_pr = "| Modelo | Partición | AUC-PR Macro | " + " | ".join(classes) + " |"
sep_pr = "|---|---|---|" + "|".join(["---"] * 7) + "|"
print(header_pr)
print(sep_pr)
for m in models:
    for s in splits:
        pr_mac = metrics[m][s]['auc_pr']['macro']
        pr_cls = metrics[m][s]['auc_pr']['class']
        row = f"| {m} | {s} | {pr_mac:.4f} | " + " | ".join([f"{x:.4f}" for x in pr_cls]) + " |"
        print(row)

print("\n=== TABLA ECE Y LOG-LOSS ===")
print("| Modelo | Partición | ECE | Log-Loss | Accuracy | F1-Macro |")
print("|---|---|---|---|---|---|")
for m in models:
    for s in splits:
        ece = metrics[m][s]['ece']
        ll = metrics[m][s]['log_loss']
        acc = metrics[m][s]['accuracy']
        f1m = metrics[m][s]['f1']['macro']
        print(f"| {m} | {s} | {ece:.4f} | {ll:.4f} | {acc:.4f} | {f1m:.4f} |")
