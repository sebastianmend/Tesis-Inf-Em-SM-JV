# Fase 6: Experimentos de Mitigación y Diagnóstico Fisiológico

**Estado:** BORRADOR PARA REVISIÓN
**Regla R1:** Datos extraídos de `results/fase6/occlusion_raw.json`, `results/fase6/landmarks_distribution_audit.json`, `results/fase6/e1_w_surprise_analysis.json` y `results/fase6/e3_logit_adjustment_results.json`.

## 1. Experimento de Oclusión Regional Facial Controlada (Bloques C2, E3, F6)

- **Dataset y Muestra:** RAF-DB Test ($N=3068$).
- **Metodología de Control:** Se implementó un **control aleatorio de igual área** (224x75 px, 30 repeticiones con semilla fija 42).
- **Interpretación Rigurosa de z-score (Bloque E3, F6):** $z > 0$ indica **MENOR daño que una banda aleatoria de igual área** (mayor exactitud residual). Ninguna de las tres bandas dirigidas produce una caída de exactitud mayor que el control aleatorio arbitrario.
- **Conclusión Reinterpretada:** **No se encontró evidencia de que alguna zona facial sea más informativa que una banda aleatoria de igual área; la banda superior resulta menos dañina** ($z = +3.14$, percentil empírico rank **98.3%** frente a 30 controles con 26 posiciones únicas y empate exacto en 77.48% en la réplica 17 con y_start=1 por solapamiento del 98.67% con la banda superior [0, 75); al excluir réplicas con solapamiento $\ge 90%$, N=29, $z = +3.97$, percentil rank **100.0%**; ver results/fase6/occlusion_raw.json). No se encontró evidencia de dependencia funcional general de ojos o boca.
- **Causa Determinada Empíricamente de la Discrepancia 84.16% vs 84.22%:** Al evaluar el modelo final PyTorch frente a ONNX Runtime CPU en RAF-DB Test (N=3068), exactamente **2 imágenes cambian de predicción** debido a diferencias infinitesimales de punto flotante en muestras límite: **índice 2258** (clase real Neutral, acertada por PyTorch pero clasificada como Disgust por ONNX) e **índice 2725** (clase real Sad, acertada por PyTorch pero clasificada como Disgust por ONNX). PyTorch acierta 2584/3068 (84.22%) y ONNX acierta 2582/3068 (84.16%) (ver `results/fase6/discrepancy_8416_vs_8422.json` (procedencia no verificada)).
- **Verificación Anatómica con MediaPipe (Bloque F6):** Auditada en 216 rostros detectados en las primeras 250 imágenes evaluadas de una muestra estratificada de 782 imágenes de RAF-DB test (tasa de detección: 86.4% = 216/250; el script `scripts/generate_stratified_mean_face_and_landmarks.py` solo evalúa 250 de las 782; `results/fase6/raf_test_mean_face_bands.png`):
  * **Cejas:** Mediana $y = 51.29$ px (IQR: 9.82 px) $\rightarrow$ Tercio Superior.
  * **Ojos:** Mediana $y = 78.08$ px (IQR: 5.77 px) $\rightarrow$ **76.25% en Tercio Medio**.
  * **Nariz:** Mediana $y = 134.81$ px (IQR: 11.17 px) $\rightarrow$ Tercio Medio.
  * **Boca:** Mediana $y = 167.16$ px (IQR: 14.91 px) $\rightarrow$ Tercio Inferior.

### Tabla de Oclusión: Bandas Dirigidas vs Control Aleatorio (Inferencia PyTorch GPU FP32)
| Zona Ocluida | Exactitud | Disgust Recall | Surprise Recall | Disgust Ratio | z contra Control (Global / Filtrado) | Percentil Empírico Rank (Global / Filtrado) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Línea Base (Sin Oclusión)** | 84.16% | 58.13% | 84.50% | 1.0688 | N/A | N/A |
| **Tercio Superior (Frente / Pelo)** | 77.48% | 25.62% | 81.76% | 0.4125 | +3.14 / +3.97 | 98.3% / 100.0% |
| **Tercio Medio (Ojos / Cejas / Nariz)** | 70.66% | 26.25% | 76.60% | 0.7375 | +0.63 / +0.90 | 73.3% / 75.9% |
| **Tercio Inferior (Boca / Labios / Mentón)** | 71.97% | 35.63% | 61.70% | 0.8125 | +1.11 / +1.49 | 95.0% / 98.3% |

- **Control Aleatorio Completo (30 réplicas, 26 posiciones únicas):** Exactitud Media = **68.96% ± 2.71% (Rango: [64.21%, 77.48%])**.
- **Control Filtrado (29 réplicas, excluyendo réplica 17 con y_start=1 por solapamiento $\ge 90%$):** Exactitud Media = **68.67% ± 2.22% (Rango: [64.21%, 71.97%])**.
- **Barrido Exhaustivo de 150 Posiciones ($y=0..149$):** Exactitud Media = **69.48% ± 2.57% (Rango: [64.21%, 77.48%])**.
- **Atribución de Sorpresa y Asco:** Para Sorpresa en el tercio inferior, recall = 61.70%. Para Asco en el tercio inferior, recall = 35.63%. La degradación no es estadísticamente distinguible de una perturbación aleatoria equivalente.

## 2. Experimentos E1, E2 y E3

### 2.1 E1 — Análisis de Correlación de `w_surprise_mult`
- **Correlación Spearman (F1 vs w_surprise):** $r_s = 0.3076$ ($p = 0.2143$).
- **Correlación Spearman (Val Acc vs w_surprise):** $r_s = 0.3368$ ($p = 0.1717$).
- **Conclusión:** No existe evidencia de asociación lineal o monótona significativa entre el multiplicador y el desempeño global.

### 2.2 E2 — Mitigación por Oclusión Regional
- **HIPÓTESIS NO PROBADA:** La aplicación de máscaras oclusivas regionales en inferencia es una hipótesis exploratoria no probada en producción ni validada en entorno operativo.

### 2.3 E3 — Ajuste de Logits Post-Hoc (tau*=0.55 calibrado sobre la partición de validación) [Inferencia PyTorch GPU TF32 con Calibración Post-Hoc]
| Partición | Accuracy Antes | Accuracy Después | Disgust Ratio Antes | Disgust Ratio Después | Disgust Recall Antes | Disgust Recall Después | F1-Macro Antes | F1-Macro Después |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RAF-DB Test (In-Domain, PyTorch GPU TF32)** | 84.22% | 83.74% | 1.0562 | 1.3125 | 58.13% | 65.00% | 0.7639 | 0.7619 |
| **FER-2013 Test (Cross-Domain, PyTorch GPU TF32)** | 48.58% | 48.29% | 3.3604 | 3.9369 | 44.14% | 47.75% | 0.3983 | 0.4032 |

- **Declaración Conforme a Reglas E6 y F9:** El ajuste de logits post-hoc (evaluado bajo inferencia PyTorch GPU TF32) **no mitigó la sobrepredicción de Disgust en FER** (el ratio aumentó de 3.3604 a 3.9369); sí incrementó ligeramente el F1-macro en FER (0.3983 -> 0.4032) y el recall de Disgust (44.14% -> 47.75%); mientras que en RAF-DB redujo la exactitud de 84.22% a 83.74%.

## 3. Oclusión en los cuatro modelos (ONNX Runtime CPU FP32)

Generado por `scripts/run_occlusion_four_models_onnx.py`; datos en `results/fase6/occlusion_four_models_onnx.json` y predicciones en `results/fase6/occlusion_four_models_onnx_preds.npz`. Misma banda (75 de 224 px, gris medio de ImageNet) y mismas 30 posiciones aleatorias (semilla 42) para todos los modelos.

| Condición | M1 CNN pura | M2 MobileViT-S | M3 Híbrido campeón | M4 Híbrido Trial 21 |
| :--- | :---: | :---: | :---: | :---: |
| Sin oclusión | 85.92% | 84.65% | 75.78% | 84.16% |
| Tercio superior | 74.28% | 71.51% | 64.44% | 77.48% |
| Tercio medio | 65.22% | 62.52% | 67.18% | 71.19% |
| Tercio inferior | 65.61% | 64.28% | 60.72% | 71.97% |
| Banda aleatoria (30 posiciones) | 62.99% ± 6.34 | 58.27% ± 8.37 | 61.64% ± 3.48 | 68.96% ± 2.71 |

- M4 supera a M1 con banda aleatoria por 5.97 pp (IC 95% [5.00, 6.97], bootstrap pareado) y en los tres tercios (McNemar, p de Holm < 0.0001).
- Limitación: M3 y M4 se entrenaron con Random Erasing y RandomResizedCrop; M1 y M2 solo con volteo y rotación. La ventaja no puede atribuirse a la auto-atención sin reentrenar M1 y M2 con el mismo aumento.
- El tercio medio de M4 da 71.19% con ONNX Runtime CPU frente al 70.66% reportado arriba con PyTorch GPU.
