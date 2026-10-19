# Fase 3: Optimización Bayesiana de Hiperparámetros (Optuna v2) y Trazabilidad de Pesos

**Estado:** BORRADOR PARA REVISIÓN
**Regla R1:** Datos extraídos de `results/optuna_v2/trials.csv`, `results/optuna_v2/champion_replicas_noise.json` y `results/optuna_v2/baseline_weights_audit.json`.

## 1. Trazabilidad de Pesos de Clase y Pérdida Class-Balanced (Bloques A1, E1, E5, F9)

### 1.1 Tabla de las Cuatro Líneas Base de Pesos (Configuración y Entrenamiento PyTorch GPU FP32)
| Línea Base | Función de Pérdida | Vector de Conteos Alimento | Pesos Efectivos Normalizados | Label Smoothing | Fuente Primaria en Repositorio |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Campeón Histórico** | CrossEntropyLoss (naive_weights) | `[5741, 230, 831, 3816, 2244, 577, 1007]` | `[0.1331, 3.3229, 0.9197, 0.2003, 0.3406, 1.3245, 0.7589]` | 0.10 | `notebooks/fase2_modelado_evaluacion_v2.ipynb` |
| **Campeón CV 5-Folds** | CrossEntropyLoss (inverse-frequency) | `[558, 576, 224, 3866, 2010, 1579, 1004]` | `[1.2088, 1.171, 3.0112, 0.1745, 0.3356, 0.4272, 0.6718]` | 0.10 | `scripts/run_cross_validation.py` |
| **Anclas de Optuna (T0-T4)** | Weighted CE / Class-Balanced | `[558, 576, 224, 3866, 2010, 1579, 1004]` | Variables según trial de exploración (wCE o CB; LS explorado) | 0.10 | `results/optuna_v2/trials.csv` |
| **Trial 21 (Modelo Final)** | Class-Balanced (beta=0.974525, w_surprise=1.5800) | `[558, 576, 224, 3866, 2010, 1579, 1004]` | `[0.923, 0.923, 0.926, 0.923, 0.923, 0.923, 1.458]` | 0.1007 | `results/optuna_v2/trials.csv` |

### 1.2 Evidencia Literal de Ejecución en el Notebook Histórico
Se comprobó la existencia y ejecución del vector hardcodeado en `notebooks/fase2_modelado_evaluacion_v2.ipynb`:
```python
# Celda 16, Líneas 35-37:
counts = [5741, 230, 831, 3816, 2244, 577, 1007]
naive_weights = torch.tensor([1.0 / c for c in counts], dtype=torch.float32)
naive_weights = naive_weights / naive_weights.sum() * len(counts)
# Salida impresa registrada en el notebook:
# Naive Weights: [0.13312268, 3.3228574, 0.91968393, 0.20027712, 0.34057814, 1.3245362, 0.7589448]

# Celda 17, Línea 61:
criterion_ft = nn.CrossEntropyLoss(weight=naive_weights.to(device), label_smoothing=0.1)
# Salida impresa registrada en el notebook:
# Restaurando el mejor modelo (Val Acc: 0.7624)...
# Guardado en models/best_ft_hibrido_v2.pth
```
- **Conclusión de Auditoría:** El notebook asignó y ejecutó el vector hardcodeado literal, guardando el checkpoint oficial histórico. Dicho vector no representaba la distribución de entrenamiento del split train (donde Happy es 3866 y la suma es 9817).
- **Ajuste Metodológico:** Como el Campeón re-entrenado en CV ya empleó los conteos reales derivados de los datos, la comparación **'Trial 21 vs Campeón CV' no constituye un cambio de 'pesos corregidos', sino un cambio formal en el esquema de regularización de la pérdida** (transición de inverse-frequency agresiva a Class-Balanced casi uniforme con modulación de Sorpresa x1.5800) sumado a la sintonización bayesiana de hiperparámetros.

## 2. Definición de Anclas y Piso de Ruido

- **Media F1-Macro Campeón (3 réplicas):** 0.6538 (semillas reales 42, 1, 2: 0.6556, 0.6281, 0.6779).
- **Desviación Estándar (Ruido):** 0.0249
- **Umbral de Diferencia Relevante:** **2 sigma (0.0498 = 2 x 0.0249)**

## 3. Resultados de la Exploración Optuna v2

- **Total de Trials Evaluados:** 26 (18 completos, 8 podados por MedianPruner).
- **Estructura del Estudio:** `trials.csv` contiene 26 filas indexadas correlativamente: 5 anclas metodológicas (T0 a T4) y 21 ensayos de exploración bayesiana (13 completos y 8 podados por MedianPruner).
- **Mejor Trial:** Trial 21 con Val F1-Macro = **0.7549** (métrica de validación en época de mejor F1 en split canónico, columna `value` de `trials.csv`).
- **Exactitud en época de mejor F1:** **82.76%** | **Exactitud máxima:** **82.93%**.
- **Superación del Piso de Ruido:** Delta de T21 vs media del campeón = **+0.1011** (0.7549 - 0.6538 = +0.1011), superando holgadamente el umbral de ruido relevante de 0.0498.
- **Nota Metodológica sobre Sesgo de Selección:** La selección de hiperparámetros basada en la partición de validación del split canónico 80/20 conlleva un riesgo inherente de sesgo de selección hacia esa partición. La validación cruzada de 5 folds (Fase 4) y la evaluación sobre conjuntos de prueba externos fijos e independientes (RAF-DB Test y FER-2013 Test) mitigan y cuantifican este riesgo, evaluando la estabilidad del modelo fuera de la partición de optimización (ver results/cv/test_metrics/cv_test_statistical_report.json (procedencia no verificada) y results/final/final_model_metrics.json).

### Tabla Top 5 Trials de Optuna v2 (Exploración Bayesiana PyTorch GPU FP32)
| Trial | Val F1-Macro | Val Acc (Mejor F1) | Val Acc Máx | lr_backbone | lr_head | Weight Decay | Dropout | Loss Type | beta | w_surprise |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 21 | 0.7549 | 82.76% | 82.93% | 3.31e-04 | 3.54e-04 | 0.0229 | 0.3551 | class_balanced | 0.974525 | 1.5800 |
| 16 | 0.7487 | 81.26% | 81.26% | 4.08e-04 | 6.01e-04 | 0.0096 | 0.4557 | class_balanced | 0.999112 | 1.0163 |
| 22 | 0.7397 | 82.07% | 82.07% | 1.41e-04 | 1.18e-03 | 0.0589 | 0.3933 | class_balanced | 0.972196 | 1.0804 |
| 15 | 0.7222 | 80.24% | 80.24% | 2.78e-04 | 7.44e-04 | 0.0069 | 0.3854 | class_balanced | 0.999481 | 1.3130 |
| 19 | 0.7189 | 79.99% | 80.73% | 1.79e-04 | 2.22e-04 | 0.0097 | 0.3201 | class_balanced | 0.977118 | 1.8209 |
