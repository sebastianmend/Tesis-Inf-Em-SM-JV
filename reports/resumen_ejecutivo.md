# Resumen Ejecutivo — Cierre y Auditoría Metodológica Consolidada

**Estado:** BORRADOR PARA REVISIÓN
**Regla R1:** Cifras extraídas de fuentes primarias en `results/`.

## Principales Hallazgos y Síntesis Metodológica

- **Modelo Oficial de Despliegue (ONNX CPU FP32, Trial 21 exacto, semilla 42):**
   * **Exactitud Titular RAF-DB Test (In-Domain):** **84.16%** | F1-Macro: **0.7631** | Log-Loss: 0.5260 | ECE: 0.0369.
   * **Exactitud Titular FER-2013 Test (Cross-Domain):** **48.57%** | F1-Macro: **0.3981** | Log-Loss: 1.9210 | ECE: 0.3101.
   * *Referencia de Entrenamiento en PyTorch GPU TF32:* RAF-DB Test Acc = 84.22% | FER-2013 Test Acc = 48.58%.
- **Trazabilidad de Pesos de Entrenamiento:** Se verificó mediante las salidas registradas del notebook v2 que el Campeón Histórico asignó un vector de conteos hardcodeado de un split preliminar distinto al entrenamiento canónico. La comparación contra el modelo re-entrenado en CV corresponde a un cambio de formulación de función de pérdida (inverse-frequency -> Class-Balanced casi uniforme con multiplicador de Sorpresa) junto con sintonización bayesiana.
- **Paridad Numérica y Despliegue Edge:** El modelo ONNX FP32 ocupa **60.63 MiB (63.58 MB)**. La latencia titular de despliegue web en Node.js (WASM monohilo) es de **118.52 ms** (~8.4 FPS). La latencia en CPU nativa host es de **8.68 ms** como referencia.

### Tabla Resumen de Métricas Oficiales del Modelo Final (Trial 21) [Inferencia ONNX CPU FP32 y PyTorch GPU TF32]
| Backend | Partición de Evaluación | Exactitud (Acc) | F1-Macro | Log-Loss | ECE-15 | Ratio Disgust | Ratio Surprise |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ONNX CPU FP32 (titular)** | RAF-DB Test (In-Domain, N=3068) | 84.16% | 0.7631 | 0.5260 | 0.0369 | 1.07x | 1.00x |
| **ONNX CPU FP32 (titular)** | FER-2013 Test (Cross-Domain, N=7178) | 48.57% | 0.3981 | 1.9210 | 0.3101 | 3.37x | 2.22x |
| **PyTorch GPU TF32 (referencia)** | RAF-DB Test (In-Domain, N=3068) | 84.22% | 0.7639 | 0.5260 | 0.0363 | 1.06x | 1.00x |
| **PyTorch GPU TF32 (referencia)** | FER-2013 Test (Cross-Domain, N=7178) | 48.58% | 0.3983 | 1.9209 | 0.3099 | 3.36x | 2.22x |

### Comparación Global de Familias de Arquitectura (Inferencia ONNX CPU FP32)
| Familia de Arquitectura | Parámetros Totales | Parámetros Entrenables | Tamaño ONNX (MB) | Latencia CPU (ms) | RAF-DB Test Acc | RAF-DB F1 | FER-2013 Test Acc | FER-2013 F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Híbrido (EfficientNet-B0 + Transformer)** | 15,889,283 | 11,881,735 | 63.58 MB | 8.68 ms | 84.16% | 0.7631 | 48.57% | 0.3981 |
| **CNN Pura (EfficientNet-B0)** | 4,016,515 | 8,967 | 16.05 MB | 5.30 ms | 85.92% | 0.7790 | 49.12% | 0.3944 |
| **MobileViT (MobileViT-small)** | 4,942,119 | 4,942,119 | 20.06 MB | 19.21 ms | 84.65% | 0.7569 | 47.17% | 0.3824 |

## Sección Crítica: Resultados Desfavorables (Bloques B3, E1, E4, E6, F4)

En estricto apego al principio de transparencia científica, se destacan los siguientes resultados empíricos desfavorables:
- **Log-Loss en FER-2013:** Trial 21 CV obtuvo un Log-Loss de **1.8539**, resultando peor que el Campeón Histórico CV (**1.7893**) por $\Delta = +0.0646$ ($p_{\text{NB}} = 0.2951$).
- **Descalibración Severa Fuera de Dominio (ECE-15 elevado):** En FER-2013 Test, el Expected Calibration Error alcanza **0.3101** (frente a 0.0369 in-domain), indicando que las probabilidades predichas no son confiables como medidas de certeza fuera de dominio.
- **Sobrepredicción Extrema de Asco en FER (Ratio 3.37x):** Bajo inferencia ONNX CPU FP32, el modelo predice 374 muestras como Asco (frente a 111 reales, 49 verdaderos positivos, recall 44.14%), confundiéndose predominantemente con Angry (109 casos), Fear (72), Sad (63) y Neutral (51).
- **Sobrepredicción de Sorpresa en FER (Ratio 2.22x):** Bajo inferencia ONNX CPU FP32, se sobrepredice en un factor de 2.22x en dominio cruzado.
- **E3 Aumentó la Sobrepredicción (Inferencia PyTorch GPU TF32):** El ajuste post-hoc de logits aumentó el ratio de Disgust en FER de **3.36x a 3.94x**, sin mitigar el sesgo fuera de dominio.
- **Desempeño de la CNN Pura:** La CNN pura (EfficientNet-B0) alcanzó 85.92% en RAF-DB (+1.76 pp sobre el híbrido 84.16%, McNemar $p=0.0043$), mientras que en FER-2013 obtuvo 49.12% (+0.56 pp puntual sobre 48.57% del híbrido). No obstante, el intervalo de confianza bootstrap 95% [-0.29 pp, +1.42 pp] incluye el cero, y la CNN exhibió un ratio de Disgust aún más desbalanceado (4.58x vs 3.37x del híbrido bajo inferencia ONNX CPU FP32) y menor F1-macro (0.3944 vs 0.3981), evidenciando que bajo una sola semilla (42) no existe fundamento estadístico para sostener una ventaja generalizada de una arquitectura sobre otra.

## Estado de Despliegue y Limitaciones Pendientes

- La sobrepredicción de emociones minoritarias en imágenes fuera de dominio persiste como una limitación fundamental.
- El bug de clasificación errónea de rostros neutrales en cámara web **no cuenta con validación empírica en el navegador real**.
