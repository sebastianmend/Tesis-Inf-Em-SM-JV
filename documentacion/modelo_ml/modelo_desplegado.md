# Modelo Desplegado y Límites Operativos en Producción

**Artefacto Analizado:** Modelo Híbrido Final (Trial 21 recipe) y Checkpoint Desplegado (`best_model_trial21_seed42.onnx` / `best_ft_hibrido_v2.onnx`).  
**Fecha:** 13 de Octubre de 2026.  
**Fuente de Datos:** Programática desde `results/final/` y `results/cv/test_metrics/`.

---

## 1. Métricas Oficiales de Rendimiento

Todas las métricas presentadas a continuación provienen de los artefactos generados por código:

### 1.1 Rendimiento en Validación Cruzada Estratificada (5 Folds - Fase 4)
- **F1-Macro Medio en Validación:** **$0.7303 \pm 0.0101$** (vs Campeón $0.6756 \pm 0.0125$, $\Delta = +5.47\text{ pp}$, test pareado $t = 5.25$, $p = 0.0063$).
- **Val Accuracy Media:** **$81.18\% \pm 0.81\%$** (vs Campeón $76.84\% \pm 0.89\%$, $\Delta = +4.34\text{ pp}$, test pareado $t = 8.87$, $p = 0.0009$).
- **Brecha de Generalización (Train Acc - Val Acc):** **$9.61\text{ pp}$** en Trial 21 vs **$14.28\text{ pp}$** en Campeón (reducción sustancial del sobreajuste en $4.67\text{ pp}$).
- **Razón de Sobre-predicción de Asco en Val:** **$0.866$** (dentro del rango ideal $0.8 - 1.2$, eliminando el sesgo patológico histórico de $1.513$).

### 1.2 Evaluación No Sesgada en Test (Fase 4.7 y 5.1)
- **RAF-DB Test (In-Domain, $N=3068$):**
  - Accuracy: **$82.69\%$** (Checkpoint Seed 42) / **$83.77\% \pm 0.41\%$** (Ensemble CV 5 folds).
  - F1-Macro: **$0.7408$** (Seed 42) / **$0.7466 \pm 0.0064$** (Ensemble CV).
  - Precisión de Asco (*Disgust Precision*): **$54.25\%$** (Seed 42) / **$56.86\% \pm 1.63\%$** (CV) vs **$37.60\%$** histórico.
  - Log-Loss en Test: **$0.5353$** (reducción masiva frente a $0.8632$ del campeón, test pareado $t = -14.77$, $p < 0.0001$).
- **FER-2013 Test (Cross-Domain / Estrés Fuera de Dominio, $N=7178$):**
  - Accuracy: **$48.76\%$** (Seed 42) / **$48.51\% \pm 0.55\%$** (CV) vs **$42.35\%$** histórico.
  - F1-Macro: **$0.3923$** (Seed 42) / **$0.3879 \pm 0.0042$** (CV) vs **$0.3472$** histórico.

---

## 2. Parámetros de Edge Computing y Huella Computacional (Fase 5.3)

| Parámetro | Valor Medido | Dispositivo / Entorno | Fuente |
|---|---|---|---|
| **Parámetros Totales** | $15,889,283$ ($15.89$ M) | Arquitectura PyTorch | `edge_latency_benchmark.json` |
| **Tamaño Archivo .pth** | $60.91$ MB | Checkpoint PyTorch FP32 | Disco Local |
| **Tamaño Archivo .onnx** | $60.63$ MB | Grafo ONNX FP32 Opset 17 | Disco Local |
| **Latencia CPU (ONNX Runtime)** | **Mediana: 8.73 ms** (P95: 10.19 ms, Media: $8.98 \pm 1.74$ ms) | CPU x86_64, batch=1, 250 runs | `edge_latency_benchmark.json` |
| **Latencia GPU (PyTorch CUDA)** | **Mediana: 10.24 ms** (P95: 11.75 ms, Media: $10.38 \pm 0.80$ ms) | NVIDIA RTX 4070 Laptop, batch=1, con `cuda.synchronize()` | `edge_latency_benchmark.json` |
| **Rendimiento Máximo Estimado** | $\approx 114$ FPS en CPU | Inferencia Edge en tiempo real | Cálculo directo ($1000 / 8.73\text{ ms}$) |

---

## 3. Limitaciones Críticas y Condiciones de Validez

1. **Memoria y Latencia en Navegador Web:**
   Las mediciones reportadas corresponden al entorno de benchmarking en Python (`onnxruntime` CPU y PyTorch CUDA). La latencia y memoria reales en el navegador web varían según el motor WebAssembly del cliente, las extensiones activas y la contención de hilos con MediaPipe y Web Speech.
2. **Caída Fuera de Dominio (Cross-Dataset Shift):**
   Existe una caída de precisión de $\approx 34\text{ pp}$ ($82.69\% \to 48.76\%$) al transferir de RAF-DB a FER-2013, originada por diferencias de iluminación, resolución nativa ($48 \times 48$ redimensionada a $224 \times 224$), etiquetas ambiguas y artefactos de compresión.
3. **Dependencia Cinemática de la Expresión de Sorpresa:**
   El modelo híbrido depende conjuntamente del levantamiento de cejas y de la apertura bucal. En pruebas de oclusión facial (Fase 2.3), tapar la boca reduce el recall de Sorpresa en $-21.58\text{ pp}$, mientras que tapar las cejas lo reduce en $-31.91\text{ pp}$. En aplicaciones conversacionales donde el usuario habla continuamente, la apertura de la boca puede generar disparos espurios hacia Sorpresa si no se emplean filtros temporales o compuertas de coherencia.
