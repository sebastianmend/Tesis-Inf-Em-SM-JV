"""
scripts/train_exact_trial21.py

Reentrenamiento formal y exacto de Trial 21 (Modelo Final Definitivo):
- Lee los hiperparámetros como floats exactos desde 'results/optuna_v2/trials.csv' (Trial 21).
- Reutiliza e importa las funciones canónicas de 'scripts/run_cross_validation.py'.
- Protocolo idéntico al CV:
    * Inicialización Etapa A estándar ('models/temp_hibrido_v2.pth').
    * Etapa B (Fine-Tuning completo) por hasta 35 épocas.
    * Scheduler: ReduceLROnPlateau(mode='max', factor=0.5, patience=2) sobre val_acc.
    * Checkpoint y Early Stopping: paciencia de 6 épocas sobre val_f1_macro (mejora > 0.001).
    * Split canónico RAF-DB Train 80% / Val 20% (semilla 42).
- Guarda el log época por época en 'results/final/train_log_trial21_seed42.csv'.
- Guarda el modelo oficial en 'models/final/best_model_trial21_seed42.pth'.
- Evalúa de forma ciega sobre RAF-DB Test (In-Domain) y FER-2013 Test (Cross-Domain).
"""

import sys
import os
import time
import math
import json
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, f1_score

# Asegurar import de scripts
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from scripts.run_cross_validation import (
    HybridFERModelV2,
    get_loss_criterion,
    get_optimizer,
    get_scheduler,
    compute_detailed_metrics,
    seed_everything,
    get_transforms,
    CLASSES
)

def seed_worker(worker_id):
    worker_seed = 42 + worker_id
    np.random.seed(worker_seed)
    import random
    random.seed(worker_seed)

def evaluate_loader(model, loader, criterion, device):
    model.eval()
    val_loss = 0.0
    val_preds_list, val_targets_list, val_probs_list = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            if hasattr(out, 'logits'):
                out = out.logits
            loss = criterion(out, y)
            val_loss += loss.item() * len(y)
            probs = torch.softmax(out, dim=1)
            val_probs_list.append(probs.cpu().numpy())
            val_preds_list.append(out.argmax(dim=1).cpu().numpy())
            val_targets_list.append(y.cpu().numpy())

    y_true = np.concatenate(val_targets_list)
    y_pred = np.concatenate(val_preds_list)
    y_probs = np.concatenate(val_probs_list)
    avg_loss = val_loss / len(loader.dataset)
    metrics = compute_detailed_metrics(y_true, y_pred, y_probs)
    return avg_loss, y_true, y_pred, y_probs, metrics

def main():
    start_total_time = time.perf_counter()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 80)
    print("INICIANDO REENTRENAMIENTO EXACTO DE TRIAL 21 (BLOQUE C1)")
    print(f"Dispositivo: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 80)

    # 1. Cargar hiperparámetros exactos de Trial 21 desde CSV
    trials_csv = Path('results/optuna_v2/trials.csv')
    df_trials = pd.read_csv(trials_csv)
    t21_row = df_trials[df_trials['trial_number'] == 21].iloc[0]

    hparams = {
        'trial_number': 21,
        'seed': int(t21_row['seed']),
        'lr_backbone': float(t21_row['lr_backbone']),
        'lr_head': float(t21_row['lr_head']),
        'weight_decay': float(t21_row['weight_decay']),
        'dropout': float(t21_row['dropout']),
        'loss_type': str(t21_row['loss_type']),
        'beta': float(t21_row['beta']),
        'w_surprise_mult': float(t21_row['w_surprise_mult']),
        'label_smoothing': float(t21_row['label_smoothing']),
        'scheduler': str(t21_row['scheduler']),
        'max_epochs': 35,
        'patience_early_stopping': 6
    }

    print("\nHiperparámetros exactos leídos dinámicamente de results/optuna_v2/trials.csv:")
    for k, v in hparams.items():
        print(f"  {k:25s}: {v}")

    seed_everything(hparams['seed'])

    # 2. Configurar Datasets y Dataloaders (split 80/20 train/val canónico, semilla 42)
    raf_train_dir = Path('data/RAF-DB/DATASET/train')
    raw_dataset = ImageFolder(root=str(raf_train_dir))
    n_total = len(raw_dataset)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train

    gen = torch.Generator().manual_seed(hparams['seed'])
    train_indices, val_indices = torch.utils.data.random_split(range(n_total), [n_train, n_val], generator=gen)
    train_idx = list(train_indices)
    val_idx = list(val_indices)

    train_tf, eval_tf = get_transforms()
    train_dataset = ImageFolder(root=str(raf_train_dir), transform=train_tf)
    val_dataset = ImageFolder(root=str(raf_train_dir), transform=eval_tf)

    train_counts = [int(np.sum(np.array(raw_dataset.targets)[train_idx] == c)) for c in range(7)]
    val_counts = [int(np.sum(np.array(raw_dataset.targets)[val_idx] == c)) for c in range(7)]
    print(f"\nConteos reales train 80% ({len(train_idx)} imgs): {train_counts}")
    print(f"Conteos reales val 20%   ({len(val_idx)} imgs): {val_counts}")

    g_loader = torch.Generator().manual_seed(hparams['seed'])
    train_loader = DataLoader(
        Subset(train_dataset, train_idx), batch_size=32, shuffle=True,
        num_workers=2, persistent_workers=True, worker_init_fn=seed_worker, generator=g_loader
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_idx), batch_size=32, shuffle=False,
        num_workers=2, persistent_workers=True, worker_init_fn=seed_worker
    )

    # 3. Construcción del modelo y carga de Etapa A
    model = HybridFERModelV2(num_classes=7, dropout_p=hparams['dropout']).to(device)
    stage_a_path = Path('models/temp_hibrido_v2.pth')
    if stage_a_path.exists():
        print(f"\nCargando inicialización Etapa A estándar: {stage_a_path}")
        state_a = torch.load(stage_a_path, weights_only=True, map_location=device)
        model.load_state_dict(state_a, strict=False)
    else:
        print("\nAVISO: No se encontró temp_hibrido_v2.pth, entrenando con pesos base ImageNet.")

    for param in model.parameters():
        param.requires_grad = True

    # 4. Optimizador, Scheduler y Función de Pérdida
    optimizer = get_optimizer(model, hparams['lr_backbone'], hparams['lr_head'], hparams['weight_decay'])
    scheduler = get_scheduler(optimizer, hparams['scheduler'])
    criterion = get_loss_criterion(
        hparams['loss_type'], hparams['beta'], hparams['label_smoothing'],
        train_counts, hparams['w_surprise_mult'], device
    )

    out_models_dir = Path('models/final')
    out_models_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_models_dir / 'best_model_trial21_seed42.pth'

    out_results_dir = Path('results/final')
    out_results_dir.mkdir(parents=True, exist_ok=True)
    train_log_path = out_results_dir / 'train_log_trial21_seed42.csv'

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = -1
    best_state = None
    epochs_no_improve = 0
    history = []

    print(f"\nIniciando Etapa B (Fine-Tuning completo) por hasta {hparams['max_epochs']} épocas...")
    print(f"Criterio de guardado: Val F1-Macro (mejora > 0.001) | Early Stopping: paciencia {hparams['patience_early_stopping']}")

    for ep in range(1, hparams['max_epochs'] + 1):
        t0 = time.perf_counter()
        model.train()
        running_train_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            if hasattr(out, 'logits'):
                out = out.logits
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * len(y)

        train_loss = running_train_loss / len(train_loader.dataset)

        # Evaluación en validación
        val_loss, y_val_true, y_val_pred, y_val_probs, val_metrics = evaluate_loader(model, val_loader, criterion, device)
        val_acc = val_metrics['accuracy']
        val_f1 = val_metrics['f1_macro']

        # Scheduler ReduceLROnPlateau reduce learning rate basado en val_acc (idéntico al protocolo de CV)
        if scheduler is not None:
            scheduler.step(val_acc)

        curr_lr = optimizer.param_groups[0]['lr']
        elapsed = time.perf_counter() - t0

        is_best = False
        if val_f1 > best_val_f1 + 0.001:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            is_best = True
            torch.save(best_state, best_ckpt_path)
            best_mark = "--> [MEJOR CHECKPOINT]"
        else:
            epochs_no_improve += 1
            best_mark = ""

        row = {
            'epoch': ep,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_f1_macro': val_f1,
            'lr': curr_lr,
            'elapsed_sec': elapsed,
            'is_best': is_best,
            'epochs_no_improve': epochs_no_improve
        }
        history.append(row)

        print(f"Época {ep:02d}/{hparams['max_epochs']} [{elapsed:.1f}s] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | LR: {curr_lr:.2e} {best_mark}")

        if epochs_no_improve >= hparams['patience_early_stopping']:
            print(f"\nEarly Stopping ejecutado en época {ep} tras {epochs_no_improve} épocas consecutivas sin mejora.")
            break

    # Guardar log época por época
    df_history = pd.DataFrame(history)
    df_history.to_csv(train_log_path, index=False)
    print(f"\nLog de entrenamiento guardado en: {train_log_path}")

    # Restaurar mejor checkpoint
    print(f"\nRestaurando mejor checkpoint de Época {best_epoch} (Val F1-Macro: {best_val_f1:.4f}, Val Acc: {best_val_acc:.4f})...")
    model.load_state_dict(best_state)
    model.eval()

    # 5. Evaluación ciega en Test Sets oficiales
    print("\n" + "=" * 80)
    print("EVALUACIÓN EN CONJUNTOS DE PRUEBA OFICIALES (TEST)")
    print("=" * 80)

    # RAF-DB Test
    raf_test_dir = Path('data/RAF-DB/DATASET/test')
    raf_test_ds = ImageFolder(root=str(raf_test_dir), transform=eval_tf)
    raf_test_loader = DataLoader(raf_test_ds, batch_size=32, shuffle=False, num_workers=2)
    raf_loss, y_raf_true, y_raf_pred, probs_raf, raf_metrics = evaluate_loader(model, raf_test_loader, criterion, device)
    print(f"RAF-DB Test (In-Domain, N={len(y_raf_true)}):")
    print(f"  Accuracy: {raf_metrics['accuracy']*100:.2f}% | F1-Macro: {raf_metrics['f1_macro']:.4f} | Log-Loss: {raf_metrics['log_loss']:.4f}")
    print(f"  Disgust Recall: {raf_metrics['per_class']['Disgust']['recall']*100:.2f}% | Disgust Ratio: {raf_metrics['disgust_ratio_pred_real']:.4f}")
    print(f"  Surprise Recall: {raf_metrics['per_class']['Surprise']['recall']*100:.2f}% | Surprise Ratio: {raf_metrics['surprise_ratio_pred_real']:.4f}")

    # Guardar predicciones RAF
    np.savez_compressed(
        out_results_dir / 'final_model_preds_raf.npz',
        y_true=y_raf_true, y_pred=y_raf_pred, probs=probs_raf
    )

    # FER-2013 Test
    fer_test_dir = Path('data/FER-2013/test')
    fer_test_ds = ImageFolder(root=str(fer_test_dir), transform=eval_tf)
    fer_test_loader = DataLoader(fer_test_ds, batch_size=32, shuffle=False, num_workers=2)
    fer_loss, y_fer_true, y_fer_pred, probs_fer, fer_metrics = evaluate_loader(model, fer_test_loader, criterion, device)
    print(f"\nFER-2013 Test (Cross-Domain, N={len(y_fer_true)}):")
    print(f"  Accuracy: {fer_metrics['accuracy']*100:.2f}% | F1-Macro: {fer_metrics['f1_macro']:.4f} | Log-Loss: {fer_metrics['log_loss']:.4f}")
    print(f"  Disgust Recall: {fer_metrics['per_class']['Disgust']['recall']*100:.2f}% | Disgust Ratio: {fer_metrics['disgust_ratio_pred_real']:.4f}")
    print(f"  Surprise Recall: {fer_metrics['per_class']['Surprise']['recall']*100:.2f}% | Surprise Ratio: {fer_metrics['surprise_ratio_pred_real']:.4f}")

    # Guardar predicciones FER
    np.savez_compressed(
        out_results_dir / 'final_model_preds_fer.npz',
        y_true=y_fer_true, y_pred=y_fer_pred, probs=probs_fer
    )

    # 6. Guardar final_model_metrics.json
    final_metrics_data = {
        'model_name': 'Trial 21 Exact (Final Seed 42)',
        'best_epoch': best_epoch,
        'hyperparameters': hparams,
        'training_time_sec': time.perf_counter() - start_total_time,
        'val_metrics_best_epoch': {
            'accuracy': best_val_acc,
            'f1_macro': best_val_f1
        },
        'test_raf_metrics': raf_metrics,
        'test_fer_metrics': fer_metrics
    }

    final_metrics_path = out_results_dir / 'final_model_metrics.json'
    with open(final_metrics_path, 'w', encoding='utf-8') as f:
        json.dump(final_metrics_data, f, indent=2)
    print(f"\nMétricas consolidadas guardadas en: {final_metrics_path}")

    total_time_min = (time.perf_counter() - start_total_time) / 60.0
    print(f"\nREENTRENAMIENTO EXACTO COMPLETADO EN {total_time_min:.2f} MINUTOS.")

if __name__ == '__main__':
    main()
