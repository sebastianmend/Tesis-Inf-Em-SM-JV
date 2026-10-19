import json
import numpy as np
import pandas as pd
import torch
from torchvision.datasets import ImageFolder
from collections import Counter

# 1. Compute REAL counts from dataset RAF-DB train 80% (seed 42)
ds = ImageFolder('data/RAF-DB/DATASET/train')
gen = torch.Generator().manual_seed(42)
tr_sub, _ = torch.utils.data.random_split(range(len(ds)), [0.8, 0.2], generator=gen)
tr_targets = [ds.targets[i] for i in tr_sub]
c_tr = Counter(tr_targets)
counts = np.array([c_tr[i] for i in range(7)]) # [558, 576, 224, 3866, 2010, 1579, 1004]

classes = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
df_trials = pd.read_csv('results/optuna_v2/trials.csv')

target_trials = [0, 15, 16, 19, 20, 21, 22]
results = {}

for t_num in target_trials:
    row = df_trials[df_trials['trial_number'] == t_num].iloc[0]
    loss_type = row['loss_type']
    w_surprise = float(row['w_surprise_mult'])
    lr_bb = float(row['lr_backbone'])
    lr_head = float(row['lr_head'])
    lr_ratio = lr_head / lr_bb
    
    if loss_type == 'weighted':
        w = 1.0 / counts
        w = w / np.sum(w) * 7.0
        w[6] *= w_surprise
    elif loss_type == 'class_balanced':
        beta = float(row['beta'])
        eff_num = 1.0 - np.power(beta, counts)
        w = (1.0 - beta) / eff_num
        w = w / np.sum(w) * 7.0
        w[6] *= w_surprise
        
    ratio_max_min = float(np.max(w) / np.min(w))
    
    results[f"Trial_{t_num}"] = {
        'trial_number': int(t_num),
        'name': row['anchor_name'] if row['is_anchor'] else f"Trial {t_num}",
        'loss_type': loss_type,
        'beta': float(row['beta']) if pd.notna(row['beta']) else None,
        'w_surprise_mult': w_surprise,
        'lr_backbone': lr_bb,
        'lr_head': lr_head,
        'lr_ratio_head_bb': lr_ratio,
        'effective_weights': [float(round(x, 4)) for x in w],
        'max_weight': float(round(np.max(w), 4)),
        'min_weight': float(round(np.min(w), 4)),
        'ratio_max_min': float(round(ratio_max_min, 2)),
        'value_f1': float(row['value']),
        'best_val_acc': float(row['best_val_acc'])
    }

with open('results/optuna_v2/effective_weights_analysis.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2)

print("results/optuna_v2/effective_weights_analysis.json regenerated successfully!")
print("Counts:", counts.tolist())
for k, v in results.items():
    print(f"{k}: ratio={v['ratio_max_min']:.2f}, w={v['effective_weights']}")
