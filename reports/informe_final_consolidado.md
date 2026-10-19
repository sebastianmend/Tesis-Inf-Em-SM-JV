# Informe Final Consolidado — Auditoría y Evaluación Integral FER en Edge Computing

**Proyecto de Titulación:** Reconocimiento de Expresiones Faciales (FER) en Edge Computing.
**Auditoría Metodológica:** Cierre de Fases 3 a 6 (Octubre 2026).
**Estado:** BORRADOR PARA REVISIÓN
**Regla R1:** Cobertura: ver salida del verificador (scripts/check_consistency_v6.py) desde archivos primarios en `results/`.

## 1. Resumen Ejecutivo y Métricas Oficiales de Despliegue

Las cifras oficiales de la tesis corresponden al **modelo único reentrenado** (`models/final/best_model_trial21_seed42.onnx`, inferencia titular ONNX CPU FP32):

- **Exactitud Oficial RAF-DB Test (In-Domain, N=3068, ONNX CPU FP32):** **84.16%** (IC 95%: **[82.89%, 85.46%]**) | F1-Macro: **0.7631** | Log-Loss: 0.5260 | ECE: 0.0369.
- **Exactitud Oficial FER-2013 Test (Cross-Domain, N=7178, ONNX CPU FP32):** **48.57%** (IC 95%: **[47.38%, 49.72%]**) | F1-Macro: **0.3981** | Log-Loss: 1.9210 | ECE: 0.3101.
- **Referencia de Entrenamiento en PyTorch GPU TF32:** RAF-DB Test Acc = 84.22% [82.95%, 85.53%] | FER-2013 Test Acc = 48.58% [47.38%, 49.74%].
- **Tamaño en Disco:** **60.63 MiB (63.58 MB)**.
- **Latencia Titular Web (Node WASM monohilo):** **118.52 ms** (~8.4 FPS). Latencia CPU nativa host: 8.68 ms como referencia.

### Tabla 1: Métricas Oficiales de Evaluación por Backend de Ejecución
| Backend de Ejecución | Partición | Exactitud (IC 95%) | F1-Macro | Log-Loss | ECE (15 Bins) | Disgust Ratio | Surprise Ratio |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ONNX CPU FP32 (despliegue titular)** | RAF-DB Test (In-Domain) | **84.16% [82.89%, 85.46%]** | **0.7631** | 0.5260 | 0.0369 | 1.07x | 1.00x |
| **ONNX CPU FP32 (despliegue titular)** | FER-2013 Test (Cross-Domain) | **48.57% [47.38%, 49.72%]** | **0.3981** | 1.9210 | 0.3101 | 3.37x | 2.22x |
| **PyTorch GPU TF32 (entrenamiento / ref)** | RAF-DB Test (In-Domain) | **84.22% [82.95%, 85.53%]** | **0.7639** | 0.5260 | 0.0363 | 1.0562 | 1.0030 |
| **PyTorch GPU TF32 (entrenamiento / ref)** | FER-2013 Test (Cross-Domain) | **48.58% [47.38%, 49.74%]** | **0.3983** | **1.9209** | **0.3099** | **3.36x** | **2.22x** |

## 2. Auditoría de la Línea Base Histórica (Fase 1 y Bloques A6, E5)

- **Train Accuracy Línea Base:** **89.43%**.
- **Val Accuracy Línea Base:** **76.24%**.
- **RAF-DB Test Línea Base:** **75.78%** (F1 Disgust = 0.3760).
- **FER-2013 Test Línea Base:** **42.35%**.

## 3. Desglose Exhaustivo de Falsos Positivos de Asco (Modelo Final Nuevo, Inferencia ONNX CPU FP32) (Bloques A7, E1)

En FER-2013 Test ($N=7178$), el modelo final predijo **374** muestras como Asco (frente a 111 reales, ratio **3.37x**), con **49 verdaderos positivos** (recall **44.14%**). Las cuentas por clase real suman exactamente 374 muestras predichas:
- **Angry:** 109 imágenes (29.1%)
- **Disgust:** 49 imágenes (13.1%)
- **Fear:** 72 imágenes (19.3%)
- **Happy:** 26 imágenes (7.0%)
- **Neutral:** 51 imágenes (13.6%)
- **Sad:** 63 imágenes (16.8%)
- **Surprise:** 4 imágenes (1.1%)

En RAF-DB Test ($N=3068$), el modelo predijo **171** muestras como Asco (frente a 160 reales, ratio **1.07x**), con **93 verdaderos positivos** (recall **58.13%**). Las cuentas suman exactamente 171:
- **Angry:** 11 imágenes (6.4%)
- **Disgust:** 93 imágenes (54.4%)
- **Fear:** 4 imágenes (2.3%)
- **Happy:** 21 imágenes (12.3%)
- **Neutral:** 23 imágenes (13.5%)
- **Sad:** 12 imágenes (7.0%)
- **Surprise:** 7 imágenes (4.1%)

## 4. Comparación de Tres Familias (Bloques C3, E4, F1, F7)

Bajo la misma receta de entrenamiento de T21 (hasta 35 épocas, paciencia 6, CB loss, semilla 42):
- **CNN Pura (EfficientNet-B0):** RAF Acc = **85.92%** | FER Acc = **49.12%** | Parámetros: 4,016,515 (8,967 entrenables en Etapa A) | Tamaño: 15.31 MiB (16.05 MB) | Latencia CPU Nativa: **5.30 ms** | Épocas: 32 ejecutadas (mejor: 26).
- **MobileViT-small:** RAF Acc = **84.65%** | FER Acc = **47.17%** | Parámetros: 4,942,119 (4,942,119 entrenables en Etapa A) | Tamaño: 19.13 MiB (20.06 MB) | Latencia CPU Nativa: **19.21 ms** | Épocas: 21 ejecutadas (mejor: 15).
- **Híbrido:** RAF Acc = **84.16%** | FER Acc = **48.57%** | Parámetros: 15,889,283 (11,881,735 entrenables en Etapa A) | Tamaño: 60.63 MiB (63.58 MB) | Latencia CPU Nativa: **8.68 ms** | Épocas: 30 ejecutadas (mejor: 24).
- **Tasas de Confusión Neutral Reconciliadas:** Híbrido FER Neutral->Disgust **51/1233 (4.14%)**, Surprise **198/1233 (16.06%)**; CNN Pura FER Neutral->Disgust **63/1233 (5.11%)**, Surprise **210/1233 (17.03%)**; MobileViT FER Neutral->Disgust **58/1233 (4.70%)**, Surprise **187/1233 (15.17%)**.
- **Declaración Conforme a Reglas E4 y F9:** La diferencia puntual entre CNN e Híbrido en FER (+0.56 pp) cruza el cero en el IC bootstrap 95% [-0.29 pp, +1.42 pp], y la CNN presenta desventajas en FER (ratio Disgust 4.58x frente a 3.37x del híbrido bajo inferencia ONNX CPU FP32) (ver `results/final/three_families_statistical_comparison.json`). Al basarse en una sola corrida (semilla 42), las diferencias estocásticas no permiten afirmar una ventaja generalizada de una arquitectura sobre otra.

## 5. Resumen de Diagnóstico Fisiológico y Mitigaciones (Fase 6 y Bloque F6)

- **Oclusión Regional Facial:** Ninguna zona facial dirigida causa mayor degradación que una banda aleatoria de igual área ($z > 0$). La banda superior resulta menos dañina ($z = +3.14$, percentil empírico rank 98.3% frente a 30 controles con empate en 77.48% en la réplica 17 con y=1 por solapamiento del 98.67% con la banda superior [0, 75); ver results/fase6/occlusion_raw.json). No se encontró evidencia de dependencia funcional general de ojos o boca.
- **Alineación Anatómica:** Auditada con MediaPipe FaceMesh en 216 rostros detectados; el 76.25% de los landmarks oculares caen en el Tercio Medio (mediana $y=78.08$ px, IQR: 5.77 px).
- **Atribución de Sorpresa:** Surprise en tercio inferior cae a 61.70% ($z = -1.27$ vs control $71.34% \pm 7.58%$, no evidencia dependencia bucal estadísticamente distinguible). Disgust en tercio inferior retiene 35.63% ($z = +2.31$ vs control $25.83% \pm 4.25%$).
- **Ajuste de Logits Post-Hoc (E3, Inferencia PyTorch GPU TF32):** Incrementó la sobrepredicción de Disgust en FER (3.36x -> 3.94x) y redujo la exactitud in-domain en RAF (84.22% -> 83.74%), sin mitigar el sesgo fuera de dominio.

## 6. Auditoría Edge y ONNX Runtime (Bloques A2, A4, C2, E6, E7, F7, F8)

- **Modelo ONNX Oficial:** `models/final/best_model_trial21_seed42.onnx`.
- **Hardware Host:** CPU: **12th Gen Intel(R) Core(TM) i7-12700H**.
- **Latencia Web Titular (Node WASM monohilo):** **118.52 ms** (mediana), **123.91 ms** (p95), ~8.4 FPS. Inferencia nativa host CPU: 8.68 ms como referencia.
- **Paridad de Gris en templates/index.html:** Línea 466 implementa fórmula flotante `(0.299*R + 0.587*G + 0.114*B)/255.0`, causando 1 cambio de clase en 300 imágenes (0.33%). En navegador real: **NO VERIFICADO EN NAVEGADOR**.
- **Paridad Numérica PyTorch vs ONNX:** Max Diff Logits = **2.58e-05** en CPU FP32 (discrepancia en GPU TF32 = 0.0102).

## 7. Limitaciones Críticas y Cierre

1. **Persistencia del Sesgo Fuera de Dominio (Inferencia ONNX CPU FP32):** En FER-2013 persiste una marcada sobrepredicción de Asco (ratio **3.37x**) y Sorpresa (ratio **2.22x**), con ECE de **0.3101**.
2. **Bug de Webcam No Validado en Navegador:** La hipótesis de mitigación en el cliente web **NO CUENTA CON VALIDACIÓN EMPÍRICA EN NAVEGADOR REAL**.
3. **Protocolo de Validación Futuro:** Requiere captura de secuencias de frames continuos en navegador con webcam real y registro del ratio de falsos positivos.
