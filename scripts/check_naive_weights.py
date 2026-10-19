import torch
from torchvision.datasets import ImageFolder
from collections import Counter
import numpy as np

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# 1. Dataset real counts
ds = ImageFolder('data/RAF-DB/DATASET/train')
gen = torch.Generator().manual_seed(42)
tr_sub, val_sub = torch.utils.data.random_split(range(len(ds)), [0.8, 0.2], generator=gen)
tr_targets = [ds.targets[i] for i in tr_sub]
c_tr = Counter(tr_targets)
real_train_80_counts = [c_tr[i] for i in range(7)]

print("="*75)
print("CONTEOS REALES DEL DATASET RAF-DB TRAIN 80% (Seed 42):")
for name, c in zip(CLASSES, real_train_80_counts):
    print(f"  {name:10s}: {c:5d}")
print(f"  TOTAL     : {sum(real_train_80_counts):5d}")
print("="*75)

# (a) Bloque 10c del campeón original (notebook celda 16)
hardcoded_counts = [5741, 230, 831, 3816, 2244, 577, 1007]
w_a = torch.tensor([1.0/c for c in hardcoded_counts], dtype=torch.float32)
w_a = w_a / w_a.sum() * 7.0

print("\n(a) TENSOR naive_weights EN BLOQUE 10c DEL CAMPEÓN ORIGINAL (Celda 16):")
print(f"Counts usados: {hardcoded_counts} (Suma: {sum(hardcoded_counts)})")
for name, w, c in zip(CLASSES, w_a.tolist(), hardcoded_counts):
    print(f"  {name:10s}: peso = {w:8.4f} (count = {c})")
print(f"  SUMA TOTAL: {w_a.sum().item():.4f}")
print(f"  Razón Máx/Mín: {w_a.max().item() / w_a.min().item():.2f}")

# (b) Ancla de Optuna v2 (scripts/run_optuna_v2.py línea 387)
w_b = torch.tensor([1.0/c for c in hardcoded_counts], dtype=torch.float32)
w_b = w_b / w_b.sum() * 7.0

print("\n(b) TENSOR naive_weights EN EL ANCLA DE OPTUNA v2 (scripts/run_optuna_v2.py):")
print(f"Counts usados: {hardcoded_counts} (Suma: {sum(hardcoded_counts)})")
for name, w, c in zip(CLASSES, w_b.tolist(), hardcoded_counts):
    print(f"  {name:10s}: peso = {w:8.4f} (count = {c})")
print(f"  SUMA TOTAL: {w_b.sum().item():.4f}")
print(f"  Razón Máx/Mín: {w_b.max().item() / w_b.min().item():.2f}")

# (c) Configuración 'campeon' de la CV (scripts/run_cross_validation.py)
# En la CV, counts = tr_counts de cada fold
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
targets = np.array(ds.targets)
folds = list(skf.split(np.zeros(len(targets)), targets))

print("\n(c) TENSOR naive_weights EN CONFIGURACIÓN 'campeon' DE LA CV (scripts/run_cross_validation.py):")
for k, (tr_idx, val_idx) in enumerate(folds):
    fold_tr_counts = [int(np.sum(targets[tr_idx] == c)) for c in range(7)]
    w_c = torch.tensor([1.0/c for c in fold_tr_counts], dtype=torch.float32)
    w_c = w_c / w_c.sum() * 7.0
    print(f"\n  --- Fold {k} (Counts: {fold_tr_counts}, Suma: {sum(fold_tr_counts)}) ---")
    for name, w, c in zip(CLASSES, w_c.tolist(), fold_tr_counts):
        print(f"    {name:10s}: peso = {w:8.4f} (count = {c})")
    print(f"    SUMA TOTAL: {w_c.sum().item():.4f} | Razón Máx/Mín: {w_c.max().item() / w_c.min().item():.2f}")

# (d) Comparación: Qué daría con los conteos REALES del train 80% (558, 576, 224, 3866, 2010, 1579, 1004)
w_real = torch.tensor([1.0/c for c in real_train_80_counts], dtype=torch.float32)
w_real = w_real / w_real.sum() * 7.0
print("\n(d) TENSOR naive_weights TEÓRICO CON CONTEOS REALES DEL TRAIN 80% (Sin hardcoding):")
for name, w, c in zip(CLASSES, w_real.tolist(), real_train_80_counts):
    print(f"  {name:10s}: peso = {w:8.4f} (count = {c})")
print(f"  SUMA TOTAL: {w_real.sum().item():.4f}")
print(f"  Razón Máx/Mín: {w_real.max().item() / w_real.min().item():.2f} (Esperado ≈ 17.26)")
