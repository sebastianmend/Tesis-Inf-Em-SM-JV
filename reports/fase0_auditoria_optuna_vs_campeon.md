# Auditoría "qué se olvidó en Optuna"

| Parámetro | Campeón V2 (`best_ft_hibrido_v2.pth`) | Optuna 1 | ¿Dentro del espacio de Optuna 1? | Efecto probable |
|---|---|---|---|---|
| `lr_backbone` | 1e-4 | [1e-7, 1e-5] | **NO** | Optuna evaluó LRs 10x más lentos, induciendo infraajuste y convergencia prematura suave. |
| `lr_head` | 1e-3 | [1e-5, 1e-3] | **Sí (Límite estricto superior)** | Restringió la exploración de LRs altos efectivos para la cabeza. |
| `weight_decay` | No explícito (por defecto PyTorch 0.01) | No explícito (por defecto PyTorch 0.01) | Sí | Ninguno (ambos usaron el default). |
| `label_smoothing` | 0.1 | [0.0, 0.15] | Sí | Optuna tendió a LS bajos (0.0319 en Trial 2), reduciendo calibración. |
| `loss_type` | `weighted` (naive_weights) | `weighted`, `class_balanced` | Sí | Optuna probó ambas, pero combinó `class_balanced` con LRs muy bajos. |
| `beta` | N/A (usa naive_weights) | [0.9, 0.9999] | Sí | Optuna (Trial 2) seleccionó beta 0.9293 (suave) vs 0.999 empírico. |
| `dropout` | 0.3 | Fijo a 0.3 (hardcodeado en arq) | Sí | No se optimizó, pero coincide. |
| `scheduler` | `ReduceLROnPlateau(patience=2)` | Ninguno | **NO** | Optuna no pudo adaptar dinámicamente el LR al acercarse a mínimos locales. |
| `épocas` | Máximo 35 | Proxy de 8 | **NO** | Optuna priorizó configuraciones de inicio rápido (suave) pero corto recorrido. |
| `early_stopping` | `patience=6` | Ninguno (corre 8 épocas fijas) | **NO** | Sin ES, Optuna no penaliza overfitting tardío ni frena trials muertos, y es proxy estricto de época 8. |
| `inicialización` | `models/temp_hibrido_v2.pth` | `models/temp_hibrido_v2.pth` | Sí | Coinciden, pero contamina validación en ambos casos (split seed 42 train leak). |
| `augmentation` | `train_transforms_v2` | `train_transforms_v2` | Sí | Coinciden. |
| `split/semilla` | Seed 42, 80/20 | Seed 42, 80/20 | Sí | Coinciden. |
| `métrica de selección` | `val_acc` (early stopping) | NSGA-II multiobjetivo (`val_acc`, `disgust_f1`) | N/A | Optuna no pudo podar por ser multiobjetivo. |

## Conclusión
Optuna 1 **no contuvo la configuración del Campeón en su espacio de búsqueda**. El `lr_backbone` del Campeón (1e-4) estaba a 10x de desborde por encima del límite superior de Optuna (1e-5). Además, al usar un proxy muy corto (8 épocas) **sin el scheduler** (ReduceLROnPlateau) que el campeón sí utilizó, Optuna premió configuraciones con LRs conservadores (e.g. 8.71e-6) que subían la métrica de forma estable pero muy lenta en las primeras 8 épocas (evitando picos ruidosos), pero que irremediablemente derivarían en *underfitting* (infraajuste) a largo plazo, limitando el F1-macro y Disgust-F1.
