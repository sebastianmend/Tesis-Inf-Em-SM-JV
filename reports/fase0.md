# Fase 0 - Reconciliación y Auditoría (Corregida V2)

## 0.1 Registro de Configuraciones
A continuación el contenido extraído con líneas de código y archivos reales de la configuración de V1 y V2.

```json
{
    "V1_Baseline_FaseA": {
        "file": "notebooks/fase2_modelado_evaluacion.ipynb (Celda 21)",
        "architecture": "HybridFERModel() (EfficientNet-B0 congelado + Transformer Encoder)",
        "optimizer": "AdamW(model.parameters(), lr=1e-3) (L117)",
        "scheduler": "Ninguno",
        "loss": "CrossEntropyLoss() (L116)",
        "label_smoothing": "0.0 (por defecto)",
        "augmentation": "Resize, RandomHorizontalFlip, RandomRotation(15), ColorJitter, Grayscale, ToTensor, Normalize, RandomErasing(0.2)",
        "batch_size": 32,
        "epochs": 5,
        "early_stopping": "Ninguno",
        "init": "Pretrained EfficientNet-B0",
        "seed": 42,
        "seed_order": "Antes de los dataloaders"
    },
    "V1_Baseline_FaseB": {
        "file": "notebooks/fase2_modelado_evaluacion.ipynb (Celda 26)",
        "architecture": "EfficientNet-B0 + Transformer Encoder (descongelado)",
        "optimizer": "AdamW(champion_model.parameters(), lr=1e-5, weight_decay=1e-4) (L21)",
        "scheduler": "CosineAnnealingLR(optimizer_ft, T_max=25) (L22)",
        "loss": "CrossEntropyLoss(weight=class_weights, label_smoothing=0.1) (L20)",
        "label_smoothing": 0.1,
        "augmentation": "Resize, RandomHorizontalFlip, RandomRotation(15), ColorJitter(brightness=0.2, contrast=0.2), Grayscale, ToTensor, Normalize, RandomErasing(p=0.2)",
        "batch_size": 32,
        "epochs": 25,
        "early_stopping": "Ninguno (se guarda el de mejor epoch 20)",
        "init": "champion_model = HybridFERModel().to(device) (L2). Se inicializa DESDE CERO (EfficientNet preentrenado + Transformer aleatorio), NO carga los pesos de la Fase A.",
        "seed": 42,
        "seed_order": "Antes de entrenar"
    },
    "V2_EtapaA": {
        "file": "notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 10, Bloque 8)",
        "architecture": "HybridFERModelV2 (features=frozen, pos_embedding, transformer, classifier)",
        "optimizer": "AdamW(filter(lambda p: p.requires_grad, model_v2.parameters()), lr=1e-3) (L47)",
        "scheduler": "ReduceLROnPlateau(optimizer, mode='min', patience=1, factor=0.5) (L8, def de train_until_convergence en Celda 6)",
        "loss": "CrossEntropyLoss() (L82 - criterion_temp)",
        "label_smoothing": 0.0,
        "augmentation": "RandomResizedCrop(224, scale=(0.8,1.0), ratio=(0.9,1.1)), RandomHorizontalFlip, RandomRotation(15), ColorJitter(0.2,0.2), Grayscale(3), ToTensor, Normalize, RandomErasing(p=0.2)",
        "batch_size": 32,
        "epochs": 25,
        "early_stopping": "min_delta=0.01, patience=2 (L54, en train_until_convergence)",
        "init": "Pretrained EfficientNet-B0",
        "seed": 42,
        "seed_order": "Celda 3, antes de construir Dataloaders"
    },
    "V2_Campeon": {
        "file": "notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 17, Bloque 10c)",
        "architecture": "HybridFERModelV2 (fine-tuning completo)",
        "optimizer": "AdamW([{'params': cnn_params, 'lr': 1e-4}, {'params': head_params, 'lr': 1e-3}]) (Celda 16)",
        "scheduler": "ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5)",
        "loss": "CrossEntropyLoss(weight=naive_weights, label_smoothing=0.1) (L61)",
        "naive_weights": "[1.2087, 1.1710, 3.0111, 0.1744, 0.3355, 0.4271, 0.6718] (Suman 7.0 exactos. Calculado en L36-37 Celda 16)",
        "label_smoothing": 0.1,
        "augmentation": "RandomResizedCrop(224, scale=(0.8,1.0), ratio=(0.9,1.1)), RandomHorizontalFlip, RandomRotation(15), ColorJitter(0.2,0.2), Grayscale(3), ToTensor, Normalize, RandomErasing(p=0.2)",
        "batch_size": 32,
        "epochs": 35,
        "early_stopping": "patience=6",
        "init": "models/temp_hibrido_v2.pth",
        "seed": 42,
        "seed_order": "seed_everything(42) va DESPUÉS de construir modelo/optimizador/criterio y antes de entrenar (Celda 17, L63)"
    },
    "Optuna_1": {
        "file": "notebooks/optuna_search_fase_b.ipynb",
        "architecture": "HybridFERModelV2",
        "optimizer": "AdamW(lr_backbone=[1e-7,1e-5], lr_head=[1e-5,1e-3])",
        "scheduler": "Ninguno",
        "loss": "CrossEntropyLoss(weight=weighted|class_balanced, label_smoothing=[0.0,0.15])",
        "label_smoothing": "[0.0, 0.15]",
        "augmentation": "RandomResizedCrop(224, scale=(0.8,1.0), ratio=(0.9,1.1)), RandomHorizontalFlip, RandomRotation(15), ColorJitter(0.2,0.2), Grayscale(3), ToTensor, Normalize, RandomErasing(p=0.2)",
        "batch_size": 32,
        "epochs": 8,
        "early_stopping": "Ninguno",
        "init": "models/temp_hibrido_v2.pth",
        "seed": 42,
        "seed_order": "Antes de construir el modelo"
    }
}
```

## 0.2 Conteos Reales por Clase, Pesos del Campeón y Proporcionalidad

### Conteos en Train 80%
Sorpresa NO es la clase más pequeña en Test-RAF, ni en el 80% Train, ni en Train Completo. En el split Train 80%, la clase Sorpresa cuenta con **1004 imágenes (10.2%)**, lo cual la ubica en el **4º lugar**, superando abiertamente a Angry (558), Disgust (576) y Fear (224). La clase más representada, Happy, tiene 3866 imágenes, estableciendo un **ratio de desbalance Happy/Fear de ~17.2x**.

Conteos reales en Train 80% ($N = 9817$, $K = 7$):
- Angry: 558
- Disgust: 576
- Fear: 224
- Happy: 3866
- Neutral: 2010
- Sad: 1579
- Surprise: 1004

### (a) Tensor `naive_weights` del Campeón V2
Fórmula empleada en `notebooks/fase2_modelado_evaluacion_v2.ipynb` (Celda 16, L36-37):
$$\text{naive\_weights} = \frac{1 / C_k}{\sum_{j=1}^K (1 / C_j)} \times K$$

Tensor completo de PyTorch:
```python
tensor([1.208786, 1.171012, 3.011172, 0.174470, 0.335573, 0.427171, 0.671815])
```

Valores por clase:
- **Angry**: 1.208786
- **Disgust**: 1.171012
- **Fear**: 3.011172
- **Happy**: 0.174470
- **Neutral**: 0.335573
- **Sad**: 0.427171
- **Surprise**: 0.671815
- **Suma total del tensor**: **7.000000** (exactamente $K=7$, con promedio $\bar{w} = 1.0$)

### Proporcionalidad entre V1 y Campeón V2
En V1 (`fase2_modelado_evaluacion.ipynb`), los pesos se definieron como:
$$w_k^{V1} = \frac{N}{K \cdot C_k} = \frac{N}{K} \cdot \frac{1}{C_k}$$
En el Campeón V2, los pesos se definieron como:
$$w_k^{V2} = \frac{1 / C_k}{\sum_{j=1}^K 1 / C_j} \cdot K = \left( \frac{K}{\sum_{j=1}^K 1 / C_j} \right) \cdot \frac{1}{C_k}$$

Ambos esquemas son estrictamente proporcionales al inverso de la frecuencia ($1/C_k$). La razón de escala entre ambos es idéntica para todas las clases:
$$\frac{w_k^{V1}}{w_k^{V2}} = \frac{N \sum_{j=1}^K (1 / C_j)}{K^2} \approx 2.079204 \quad (\forall k \in \{1, \dots, K\})$$
- Angry: $w^{V1} = 2.513313 = 2.079204 \times 1.208786$
- Disgust: $w^{V1} = 2.434772 = 2.079204 \times 1.171012$
- Fear: $w^{V1} = 6.260842 = 2.079204 \times 3.011172$
- Happy: $w^{V1} = 0.362760 = 2.079204 \times 0.174470$
- Neutral: $w^{V1} = 0.697726 = 2.079204 \times 0.335573$
- Sad: $w^{V1} = 0.888175 = 2.079204 \times 0.427171$
- Surprise: $w^{V1} = 1.396841 = 2.079204 \times 0.671815$

**Invarianza de la función de pérdida:**
En PyTorch, `nn.CrossEntropyLoss(weight=w, reduction='mean')` calcula:
$$\mathcal{L} = \frac{\sum_{i=1}^B w_{y_i} \ell_i}{\sum_{i=1}^B w_{y_i}}$$
Si escalamos todos los pesos por un factor constante $c > 0$ ($w'_k = c \cdot w_k$):
$$\mathcal{L}' = \frac{\sum_{i=1}^B (c \cdot w_{y_i}) \ell_i}{\sum_{i=1}^B (c \cdot w_{y_i})} = \frac{c \sum_{i=1}^B w_{y_i} \ell_i}{c \sum_{i=1}^B w_{y_i}} = \frac{\sum_{i=1}^B w_{y_i} \ell_i}{\sum_{i=1}^B w_{y_i}} = \mathcal{L}$$
Por tanto, la escala global no cambia la pérdida ponderada con `reduction='mean'` ni sus gradientes $\nabla_\theta \mathcal{L}$.

### Razones de Surprise frente a cada clase (calculadas por código)
Evaluando $w_{\text{Surprise}} / w_k$ y $w_k / w_{\text{Surprise}}$:
- **Surprise / Angry**: $0.671815 / 1.208786 = \mathbf{0.5558}$ (Angry / Surprise = $\mathbf{1.7993}$)
- **Surprise / Disgust**: $0.671815 / 1.171012 = \mathbf{0.5737}$ (Disgust / Surprise = $\mathbf{1.7431}$)
- **Surprise / Fear**: $0.671815 / 3.011172 = \mathbf{0.2231}$ (Fear / Surprise = $\mathbf{4.4821}$)
- **Surprise / Happy**: $0.671815 / 0.174470 = \mathbf{3.8506}$ (Happy / Surprise = $\mathbf{0.2597}$)
- **Surprise / Neutral**: $0.671815 / 0.335573 = \mathbf{2.0020}$ (Neutral / Surprise = $\mathbf{0.4995}$)
- **Surprise / Sad**: $0.671815 / 0.427171 = \mathbf{1.5727}$ (Sad / Surprise = $\mathbf{0.6358}$)
- **Surprise / Surprise**: $0.671815 / 0.671815 = \mathbf{1.0000}$ (Surprise / Surprise = $\mathbf{1.0000}$)


## 0.3 Auditoría Optuna vs Campeón

| Parámetro | Campeón V2 | Optuna 1 | ¿Dentro de Optuna 1? | Efecto probable |
|---|---|---|---|---|
| `lr_backbone` | 1e-4 | [1e-7, 1e-5] | **NO** | HIPÓTESIS: Optuna evaluó LRs 10x más lentos, induciendo convergencia prematura suave y que derivaría en underfitting. |
| `lr_head` | 1e-3 | [1e-5, 1e-3] | **Sí (Límite)** | Restringió LRs altos efectivos para la cabeza. |
| `weight_decay` | No explícito (por defecto PyTorch 0.01) | No explícito (por defecto PyTorch 0.01) | Sí | Ninguno (ambos usaron el default). |
| `loss_type` | `weighted` (naive_weights) | `weighted`, `class_balanced` | Sí | Optuna probó ambas, pero combinó `class_balanced` con LRs muy bajos. |
| `beta` | N/A (usa naive_weights) | [0.9, 0.9999] | Sí | Optuna (Trial 2) seleccionó beta 0.9293 (suave) vs 0.999 empírico. |
| `dropout` | 0.3 | Fijo a 0.3 (hardcodeado en arq) | Sí | No se optimizó, pero coincide. |
| `scheduler` | `ReduceLROnPlateau(patience=2)` | Ninguno | **NO** | Optuna no adaptó el LR al acercarse a mínimos. |
| `épocas` | 35 | Proxy de 8 | **NO** | Optuna priorizó inicio rápido pero corto recorrido. |
| `early_stopping`| `patience=6` | Ninguno | **NO** | Sin ES, es un proxy estricto de época 8. |
| `inicialización` | `models/temp_hibrido_v2.pth` | `models/temp_hibrido_v2.pth` | Sí | Coinciden. |
| `augmentation` | `train_transforms_v2` | `train_transforms_v2` | Sí | Coinciden. |
| `split/semilla` | Seed 42, 80/20 | Seed 42, 80/20 | Sí | Coinciden. |
| `métrica de selección` | `val_acc` (early stopping) | NSGA-II multiobjetivo (`val_acc`, `disgust_f1`) | N/A | Optuna no pudo podar por ser multiobjetivo. |
| `label_smoothing`| 0.1 | [0.0, 0.15] | Sí | HIPÓTESIS: Optuna tendió a LS bajos (0.0319 en Trial 2), reduciendo calibración. |

**Conclusión:** Optuna no contuvo la configuración ganadora. La inicialización `temp_hibrido_v2.pth` **no** contaminó la validación estándar (ya que no vio el subset Val 20%), sin embargo, de realizarse Cross Validation reutilizándola, sí contaminaría los futuros folds.

## 0.4 Cross-Validation (grep recursivo en raíz)

Comando ejecutado:
```powershell
Get-ChildItem -Recurse -File -Include *.py,*.ipynb | Where-Object { $_.FullName -notmatch '\\venv\\' } | Select-String -Pattern 'KFold|StratifiedKFold|cross_val'
```

Salida cruda del comando:
```text
(Salida vacía - Exit code: 0 - 0 coincidencias encontradas)
```
Se confirma empíricamente que no existe ninguna implementación previa de KFold, StratifiedKFold o cross_val en el código fuente histórico de V1 o V2.

## 0.5 Correcciones (D1-D7)
- [PENDIENTE en Fase 8] D1. Tablas provendrán estrictamente de arrays exportados en numpy/json.
- [PENDIENTE en Fase 8] D2. La reescritura de `fase2_notebook_definitivo.ipynb` en Fase 8 incluirá el TOC, teorías, y ROC/AUC/CV desde los results guardados.
- [PENDIENTE en Fase 8] D3. Sobreajuste documentado sin "saludable/excelente".
- [PENDIENTE en Fase 8] D4. Error del Baseline corregido.
- [PENDIENTE en Fase 8] D5. Las constantes hardcodeadas se leen de la BD u origen directo en Fase 8.
- [PENDIENTE en Fase 7] D6. Se explorará empíricamente el truncamiento de `PIL` en Fase 7.
- [CORREGIDO] D7. El anexo de Optuna se corrigió ("tasas de aprendizaje significativamente menores" en lugar de "altos LR").
```diff
- Optuna premió altos Learning Rates en el backbone...
+ Optuna eligió tasas de aprendizaje significativamente menores en el backbone...
```
