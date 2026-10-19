import json
import hashlib
import platform
from pathlib import Path
import torch
import torchvision
import transformers
import optuna
import sklearn
import onnxruntime
import numpy as np
import pandas as pd
from torchvision.datasets import ImageFolder

def get_sha256(file_path):
    p = Path(file_path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()

def generate_manifest():
    print("=== GENERANDO MANIFIESTO DE REPRODUCIBILIDAD (REGLA R9) ===")
    
    # 1. Versiones de librerías y hardware
    versions = {
        'python': platform.python_version(),
        'os': f"{platform.system()} {platform.release()} ({platform.version()})",
        'torch': torch.__version__,
        'torchvision': torchvision.__version__,
        'transformers': transformers.__version__,
        'optuna': optuna.__version__,
        'scikit_learn': sklearn.__version__,
        'onnxruntime': onnxruntime.__version__,
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'gpu_memory_total_mb': round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 2) if torch.cuda.is_available() else None
    }
    
    # 2. Checkpoints y modelos con SHA256
    model_paths = [
        'models/best_ft_hibrido_v2.pth',
        'models/best_ft_hibrido_v2.onnx',
        'models/temp_hibrido_v2.pth',
        'models/best_hybrid_model.pth',
        'models/final/best_model_trial21_seed42.pth',
        'models/final/best_model_trial21_seed42.onnx'
    ]
    
    models_manifest = {}
    for mp in model_paths:
        p = Path(mp)
        if p.exists():
            models_manifest[mp] = {
                'size_bytes': p.stat().st_size,
                'size_mb': round(p.stat().st_size / (1024**2), 2),
                'sha256': get_sha256(p)
            }
        else:
            models_manifest[mp] = {'status': 'NOT_FOUND_OR_PENDING'}
            
    # 3. Datos y particiones
    train_dir = Path('data/RAF-DB/DATASET/train')
    raw_train = ImageFolder(root=str(train_dir))
    class_to_idx = raw_train.class_to_idx
    classes = [c for c, _ in sorted(class_to_idx.items(), key=lambda x: x[1])]
    
    n_total = len(raw_train)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train
    gen = torch.Generator().manual_seed(42)
    train_idx, val_idx = torch.utils.data.random_split(range(n_total), [n_train, n_val], generator=gen)
    
    train_targets = [raw_train.targets[i] for i in list(train_idx)]
    val_targets = [raw_train.targets[i] for i in list(val_idx)]
    
    raf_test_ds = ImageFolder(root='data/RAF-DB/DATASET/test')
    fer_test_ds = ImageFolder(root='data/FER-2013/test')
    
    counts_train = {classes[c]: train_targets.count(c) for c in range(7)}
    counts_val = {classes[c]: val_targets.count(c) for c in range(7)}
    counts_raf_test = {classes[c]: raf_test_ds.targets.count(c) for c in range(7)}
    counts_fer_test = {classes[c]: fer_test_ds.targets.count(c) for c in range(7)}
    
    partitions_manifest = {
        'class_to_idx': class_to_idx,
        'classes': classes,
        'seeds': {
            'standard_split_seed': 42,
            'train_val_ratio': '80/20',
            'cv_folds': 5,
            'cv_seed': 42
        },
        'counts': {
            'train_80_split': counts_train,
            'val_20_split': counts_val,
            'test_raf_db': counts_raf_test,
            'test_fer_2013': counts_fer_test
        },
        'totals': {
            'train_80': len(train_targets),
            'val_20': len(val_targets),
            'test_raf_db': len(raf_test_ds),
            'test_fer_2013': len(fer_test_ds)
        }
    }
    
    manifest_data = {
        'manifest_version': '1.0.0',
        'generated_at': '2026-10-13T01:45:00-05:00',
        'system_environment': versions,
        'models_sha256': models_manifest,
        'data_partitions': partitions_manifest
    }
    
    out_file = Path('results/manifest.json')
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(manifest_data, f, indent=2)
    print(f"Manifiesto generado exitosamente en: {out_file}")

if __name__ == '__main__':
    generate_manifest()
