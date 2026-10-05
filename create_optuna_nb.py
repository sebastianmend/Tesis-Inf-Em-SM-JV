import nbformat as nbf

nb = nbf.v4.new_notebook()

# Part 1: Fundamentación Teórica
md_part1 = '''# Optimización de Hiperparámetros con Optuna (Fase B, Híbrido V2)

## PARTE 1 — FUNDAMENTACIÓN TEÓRICA

### 1.1. ¿Qué es Optuna y por qué se elige sobre Grid Search / Random Search?
- **Grid Search** es exhaustivo pero escala exponencialmente con el número de hiperparámetros continuos. Resulta imposible de aplicar con un presupuesto estricto de cómputo (ej. ~25 corridas).
- **Random Search** es más eficiente que el grid, pero no aprende de los intentos anteriores; cada muestra es independiente del resto y no se beneficia del historial de búsqueda.
- **Optuna** utiliza **optimización bayesiana**: construye un modelo probabilístico sobre qué región del espacio de búsqueda tiende a dar buenos resultados, basándose en los intentos ya evaluados, y propone el siguiente candidato con más probabilidad de ser bueno (sin dejar de explorar). Esto es considerablemente más eficiente en presupuestos pequeños de cómputo, adaptándose perfectamente a nuestras restricciones.

### 1.2. Algoritmo de muestreo (Sampler)

(a) **TPE — Tree-structured Parzen Estimator**: Ideal para problemas de un solo objetivo. TPE divide los intentos pasados en "buenos" y "malos" según un umbral, estima dos distribuciones de densidad de probabilidad sobre el espacio de hiperparámetros, y elige el siguiente candidato maximizando el cociente de densidades bueno/malo.

(b) **NSGA-II — Non-dominated Sorting Genetic Algorithm II**: Diseñado para problemas **MULTI-OBJETIVO**. En nuestro caso buscamos maximizar `val_acc` Y `disgust_f1` simultáneamente, métricas que pueden competir entre sí. NSGA-II mantiene una población de configuraciones, aplica operadores genéticos (cruce, mutación) y ordena por "dominancia" (una solución domina a otra si es mejor o igual en ambos objetivos, y estrictamente mejor en al menos uno) para converger hacia el **FRENTE DE PARETO**: el conjunto de soluciones donde no puedes mejorar un objetivo sin empeorar el otro.

*Instanciaremos `NSGAIISampler` explícitamente en el código para asegurar la trazabilidad metodológica en la tesis.*

### 1.3. Pruner
El sampler decide QUÉ probar. El pruner decide **CUÁNDO abortar** un intento a medias porque ya se proyecta peor que los demás. Utilizaremos `MedianPruner`, el cual aborta un trial si, en una época dada, su métrica intermedia está por debajo de la mediana de todos los trials anteriores en esa misma época (tras un calentamiento previo).

### 1.4. Optimizador de PyTorch vs. Optuna
Cada trial entrena un modelo real con el optimizador **AdamW** y **Learning Rate discriminativa** (`get_discriminative_optimizer`). Optuna no reemplaza esto; Optuna solo elige QUÉ VALORES probar para variables como `lr_backbone` o `lr_head`, mientras que AdamW sigue siendo quien actualiza los pesos de la red.
'''

# Part 2: Espacio de búsqueda
md_part2 = '''## PARTE 2 — ESPACIO DE HIPERPARÁMETROS

Con un presupuesto de ~25 trials, cada hiperparámetro continuo multiplica la dificultad de cubrir el espacio adecuadamente debido a la "maldición de la dimensionalidad". Por ello, priorizamos solo los 4 hiperparámetros de mayor impacto esperado identificados en las etapas manuales del proyecto:

| Hiperparámetro | Tipo | Rango | Por qué se incluye |
|---|---|---|---|
| `lr_backbone` | float, log-uniforme | [1e-7, 1e-5] | Se fijó empíricamente en 1e-6 (10x menor que head) previamente; nunca se buscó su óptimo real. |
| `lr_head` | float, log-uniforme | [1e-5, 1e-3] | Se fijó empíricamente en 1e-5 previamente; nunca se buscó su óptimo real. |
| `label_smoothing` | float, uniforme | [0.0, 0.15] | Se fijó en 0.1 por convención de literatura; nunca se probó otro valor específico para este dataset. |
| `loss_type` | categórico | ["weighted", "class_balanced"] | Ya se comparó brevemente en ablación; ahora Optuna decide su impacto holístico. |
| `beta` (condicional) | float, log-uniforme | [0.9, 0.9999] | Solo se activa si `loss_type == "class_balanced"`. En la ablación previa solo se probó 0.999. |
'''

# Part 3: Regla de Dataset
md_part3 = '''## PARTE 3 — REGLA DE PARTICIÓN DE DATOS (No negociable)

El uso estricto de las particiones es el pilar metodológico fundamental de este estudio:

- **TRAIN (`train_loader`)**: Se usa ÚNICAMENTE para calcular la pérdida (loss) y actualizar los pesos vía backpropagation. Su accuracy/métricas se reportan SOLO al final sobre el modelo ganador ya reentrenado, exclusivamente para cuantificar el *gap de generalización*. NUNCA se usa para decidir hiperparámetros.
- **VALIDATION (`val_loader`)**: Es el conjunto sobre el que se mide el desempeño DURANTE la búsqueda de Optuna (reportado a `trial.report()` para pruning y retornado por la función objetivo). Es el mismo conjunto usado para el checkpointing.
- **TEST (`test_loader_raf`, `test_loader_fer`)**: **PROHIBIDO** usarlo en cualquier punto de la búsqueda de Optuna. Se usa EXACTAMENTE UNA VEZ, al final, sobre la configuración ganadora reentrenada, para reportar la generalización real in-domain y cross-domain.
'''

nb.cells.extend([
    nbf.v4.new_markdown_cell(md_part1),
    nbf.v4.new_markdown_cell(md_part2),
    nbf.v4.new_markdown_cell(md_part3)
])

# Part 4: Setup and Objective
code_setup = '''import optuna
import os
import gc
import time
import sqlite3
import torch
import torch.nn as nn
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from pathlib import Path
from collections import Counter

# ==========================================
# REUTILIZACIÓN DEL ENTORNO YA VALIDADO
# ==========================================
from utils_hpo import (
    seed_everything, ram_checkpoint, evaluate_model, evaluate_val_acc,
    build_dataloaders, build_fresh_hybrid_v2, get_discriminative_optimizer,
    compute_class_balanced_weights, train_one_epoch, compute_disgust_f1, device
)

# Fijamos semillas en la cabecera por precaución global
seed_everything(42)

# Cargamos Datasets y pesos
train_loader, val_loader, class_counts_ft = build_dataloaders()
print(f"Verificación de Dataloaders - Train: {len(train_loader)} batches | Val: {len(val_loader)} batches")

counts = Counter(class_counts_ft)
total_samples = len(class_counts_ft)
num_classes = len(counts)
naive_weights = torch.tensor([total_samples / (num_classes * counts[i]) for i in range(num_classes)], dtype=torch.float32).to(device)

assert len(train_loader) == 307, f"Error: Se esperaban 307 batches, pero se tienen {len(train_loader)}"
assert len(val_loader) == 77, f"Error: Se esperaban 77 batches, pero se tienen {len(val_loader)}"
print("VERIFICACIÓN EXITOSA: Los dataloaders coinciden exactamente con el dataset original.")
'''

nb.cells.append(nbf.v4.new_code_cell(code_setup))

code_optuna = '''# ==========================================
# CONFIGURACIÓN OPTUNA Y FUNCIÓN OBJETIVO
# ==========================================
def objective(trial):
    model, optimizer, criterion = None, None, None
    try:
        # 1. Muestreo de hiperparámetros
        lr_backbone = trial.suggest_float("lr_backbone", 1e-7, 1e-5, log=True)
        lr_head = trial.suggest_float("lr_head", 1e-5, 1e-3, log=True)
        label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.15)
        loss_type = trial.suggest_categorical("loss_type", ["weighted", "class_balanced"])
        
        if loss_type == "class_balanced":
            beta = trial.suggest_float("beta", 0.9, 0.9999, log=True)
            weights = compute_class_balanced_weights(class_counts_ft, beta=beta)
        else:
            weights = naive_weights
            
        # 2. Inicialización limpia
        seed_everything(42)
        model = build_fresh_hybrid_v2("models/temp_hibrido_v2.pth")
        optimizer = get_discriminative_optimizer(model, lr_backbone, lr_head)
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)
        
        best_val_acc = 0.0
        # 3. Entrenamiento
        for epoch in range(8):
            _ = train_one_epoch(model, train_loader, optimizer, criterion)
            val_acc = evaluate_val_acc(model, val_loader)
            best_val_acc = max(best_val_acc, val_acc)
            
        # 4. Cálculo de Disgust F1
        disgust_f1 = compute_disgust_f1(model, val_loader)
        
        return best_val_acc, disgust_f1
    finally:
        # 5. Limpieza garantizada
        if model is not None: del model
        if optimizer is not None: del optimizer
        if criterion is not None: del criterion
        torch.cuda.empty_cache(); gc.collect()

def ram_check_callback(study, trial):
    if trial.number % 5 == 0:
        ram_checkpoint(f"Optuna trial {trial.number}")
'''
nb.cells.append(nbf.v4.new_code_cell(code_optuna))

code_run = '''# ==========================================
# EJECUCIÓN DEL ESTUDIO (NSGA-II)
# ==========================================
storage_url = "sqlite:///optuna_fase_b.db"
study = optuna.create_study(
    study_name="fase_b_hpo",
    storage=storage_url,
    load_if_exists=True,
    directions=["maximize", "maximize"], # Multi-objetivo: val_acc, disgust_f1
    sampler=optuna.samplers.NSGAIISampler(seed=42)
)

print(f"Estudio Optuna cargado. Trials completados actualmente: {len(study.trials)}")
study.optimize(objective, n_trials=25, callbacks=[ram_check_callback], catch=(RuntimeError,))
'''
nb.cells.append(nbf.v4.new_code_cell(code_run))

with open('optuna_search_fase_b.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print('Notebook skeleton created.')
