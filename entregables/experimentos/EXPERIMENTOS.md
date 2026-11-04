# Registro Integral y Auditoría de Experimentos — Tesis FER en Edge Computing

**Proyecto de Titulación:** *Reconocimiento de Expresiones Faciales (FER) en Edge Computing para Entrevistas Laborales Automatizadas*

**Autores:** Sebastián Mendieta y Jean Villavicencio

**Fecha de Auditoría:** 2026-10-23 00:13

**Estado Metodológico:** DOCUMENTO AUDITADO Y VERIFICADO (Fase 1)

---

## 1. Guía de Lectura y Jerarquía de Procedencia de Evidencia

Para garantizar máxima honestidad y rigurosidad científica, cada cifra y afirmación técnica en este documento lleva una etiqueta explícita de procedencia:

| Etiqueta | Nivel de Confianza | Fuente de la Evidencia | Ejemplos |
| :---: | :---: | :--- | :--- |
| `[A]` | **Máxima** | **Archivo Crudo Primario** | JSON/CSV/NPZ de resultados, logs de ejecución, bases de datos Optuna (`.db`), pesos binarios (`.pth`, `.onnx`). |
| `[N]` | **Muy Alta** | **Recalculado por Auditoría** | Métricas recomputadas matemáticamente desde predicciones o logits crudos `[A]`. |
| `[C]` | **Alta** | **Código Fuente** | Scripts en `scripts/`, celdas ejecutadas en `notebooks/`. |
| `[R]` | **Media** | **Reporte Generado por Script** | `reports/informe_final_consolidado.md`, `reports/fase*.md`. |
| `[L]` | **Referencial** | **Registro de Logs de Conversación** | Logs de transcripción del entorno. |
| `[T]` | **Referencial** | **Texto de Tesis o Borrador** | Afirmaciones en prosa no respaldadas por archivo crudo. |

> **Regla de Precedencia:** `[A]` / `[N]` > `[C]` > `[R]` > `[L]` > `[T]`. Toda cifra contradictoria se resolvió a favor del archivo crudo primario, registrando la discrepancia.

### Verificación Obligatoria del Orden Canónico de las 7 Clases

Se verificó empíricamente en `results/class_counts.json`, `results/manifest.json` y en los cargadores de datos de PyTorch que el mapeo de clases es estrictamente alfabético de 0 a 6:

1. **Clase 0:** Enojo / *Angry*
2. **Clase 1:** Asco / *Disgust*
3. **Clase 2:** Miedo / *Fear*
4. **Clase 3:** Felicidad / *Happy*
5. **Clase 4:** Neutral / *Neutral*
6. **Clase 5:** Tristeza / *Sad*
7. **Clase 6:** Sorpresa / *Surprise*

## 2. Tabla Índice General de Experimentos

| ID | Nombre Corto | Familia | Estado | Modelo Asociado | Resultado Principal (RAF-DB Test) | Ruta de Evidencia | Confianza |
| :---: | :--- | :--- | :---: | :--- | :--- | :--- | :---: |
| **E01** | Sonda lineal (extractor congelado) CNN pura vs Híbrido V1 en prueba | CNN pura / Híbrido | `SUPERADO` | `best_hybrid_model.pth` | Exactitud ~55.20% (CNN pura) vs ~58.40% (Híbrido) [R... | `notebooks/fase2_modelado_evaluacion...` | `MEDIA` |
| **E02** | Resolución de entrada 96x96 vs 224x224 px (Versión 1) | Datos / Preprocesamiento | `SUPERADO` | NO DISPONIBLE | Caída de ~8 pp en exactitud en 96x96 px frente a 224... | `Salida de celda histórica en notebo...` | `BAJA` |
| **E03** | Resolución 96x96 vs 224x224 px con parada por convergencia (Versión 2) | Datos / Preprocesamiento | `SUPERADO` | NO DISPONIBLE | NO DISPONIBLE (evaluado exclusivamente en validación) | `notebooks/fase2_modelado_evaluacion...` | `ALTA` |
| **E04** | Pipeline de aumento de datos v2 (RandomResizedCrop, Grayscale 3 canales) | Datos / Aumento | `VIGENTE` | NO APLICA (Pipeline de datos) | N/A | `notebooks/fase2_modelado_evaluacion...` | `ALTA` |
| **E05** | CNN pura (EfficientNet-B0) con aumento de datos v2 (Bloque 9) | CNN pura | `SUPERADO` | NO DISPONIBLE | NO DISPONIBLE (no se evaluó test en Bloque 9) | `notebooks/fase2_modelado_evaluacion...` | `ALTA` |
| **E06** | MobileViT-small congelado con aumento de datos v2 (Bloque 9b) | Transformer puro | `DESCARTADO` | NO CONSERVADO | NO EVALUADO | `notebooks/fase2_modelado_evaluacion...` | `ALTA` |
| **E07** | Diagnóstico de MobileViT con pipeline v1 vs v2 | Transformer puro | `DIAGNÓSTICO` | NO APLICA | N/A | `reports/fase2_diagnostico.md secció...` | `MEDIA` |
| **E08** | Latencia preliminar en GPU host de las tres arquitecturas | Despliegue / Eficiencia | `DIAGNÓSTICO` | NO APLICA (Modelos en memoria) | Latencia GPU lote=1: Híbrido ~10.2 ms, CNN ~4.8 ms, ... | `notebooks/fase2_modelado_evaluacion...` | `MEDIA` |
| **E09** | Híbrido primer intento (conv 1x1 + 2 capas Transformer, d=256, sin pos_embed) | Híbrido | `SUPERADO` | `hybrid_finetuned.pth` | Exactitud ~61.80% [A] | `notebooks/04_deep_fine_tuning_y_ana...` | `ALTA` |
| **E10** | Híbrido V2 con codificación posicional aprendible, extractor congelado (Etapa A) | Híbrido | `SUPERADO` | `temp_hibrido_v2.pth` | NO EVALUADO EN TEST (modelo base intermedio) | `notebooks/fase2_modelado_evaluacion...` | `ALTA` |
| **E11** | Diagnóstico de confusión Neutral <-> Disgust en Fase 2 | Datos / Diagnóstico | `DIAGNÓSTICO` | NO APLICA | N/A | `reports/fase2_diagnostico.md secció...` | `ALTA` |
| **E12** | V1 Baseline completo (fase congelada + fine-tuning 25 épocas con CosineAnnealing) | Híbrido | `SUPERADO` | `best_hybrid_model.pth` | Exactitud 61.80% | F1-Macro 0.5460 [A] (results/metr... | `results/metrics/V1_*.json y results...` | `ALTA` |
| **E13** | Ablación de función de pérdida: Weighted CE vs Class-Balanced Loss (Bloque 10b) | Datos / Optimización | `SUPERADO` | NO DISPONIBLE | NO EVALUADO EN TEST | `notebooks/fase2_modelado_evaluacion...` | `ALTA` |
| **E14** | Fine-tuning completo del Híbrido V2 ('Campeón Histórico', Bloque 10c) | Híbrido | `SUPERADO` | `best_ft_hibrido_v2.pth` | Exactitud 75.78% | F1-Macro 0.6734 [A] (results/metr... | `models/best_ft_hibrido_v2.pth y res...` | `ALTA` |
| **E15** | Calibración de confianza mediante Temperature Scaling (Bloque 11) | Estadística / Calibración | `SUPERADO` | `best_ft_hibrido_v2.pth (aplica sobre este modelo)` | ECE original 0.1001 -> ECE calibrado 0.0482 en RAF-D... | `notebooks/fase2_modelado_evaluacion...` | `ALTA` |
| **E16** | Evaluación en prueba del Campeón y exportación ONNX (Bloques 12 y 13) | Despliegue / Híbrido | `SUPERADO` | `best_ft_hibrido_v2.onnx` | Exactitud 75.78% (2325/3068) | F1-Macro 0.6734 [A] (... | `models/best_ft_hibrido_v2.onnx y st...` | `ALTA` |
| **E17** | Reconciliación rigurosa de configuraciones experimentales | Metodología / Auditoría | `DIAGNÓSTICO` | NO APLICA | Documentado en results/config_registry.json y report... | `results/config_registry.json...` | `ALTA` |
| **E18** | Evaluación multimétrica estandarizada de V1, V2 y Optuna-1 | Estadística / Auditoría | `DIAGNÓSTICO` | `best_ft_hibrido_v2_optuna.pth (Optuna2)` | V1 Acc: 61.80% (F1: 0.5460) | V2 Acc: 75.78% (F1: 0.... | `results/metrics/*.json y results/pr...` | `ALTA` |
| **E19** | Auditoría preliminar de errores de Asco (Disgust) y oclusión por bandas | Diagnóstico / Visión | `DIAGNÓSTICO` | `best_ft_hibrido_v2.pth` | Resultados en results/fase2/occlusion_test_results.j... | `results/fase2/occlusion_test_result...` | `ALTA` |
| **E20** | Estudio Optuna Fase 1 (NSGA-II multiobjetivo, 25 ensayos x 8 épocas) | Optimización / HPO | `SUPERADO` | NO CONSERVADOS INDIVIDUALMENTE (base de datos SQLite) | NO EVALUADO DURANTE LA BÚSQUEDA | `optuna_fase_b.db y optuna_search_fa...` | `ALTA` |
| **E21** | Reentrenamiento a 35 épocas del ganador de Optuna 1 (Trial 2 / 'Optuna2') | Híbrido | `SUPERADO` | `best_ft_hibrido_v2_optuna.pth` | Exactitud 67.14% | F1-Macro 0.5891 [A] (results/metr... | `models/best_ft_hibrido_v2_optuna.pt...` | `ALTA` |
| **E22** | Trazabilidad formal de pesos de clase y auditoría de baseline | Metodología / Auditoría | `DIAGNÓSTICO` | NO APLICA | Documentado en results/optuna_v2/baseline_weights_au... | `results/optuna_v2/baseline_weights_...` | `ALTA` |
| **E23** | Réplicas de ruido estocástico del Campeón (semillas 42, 1, 2) | Estadística / Robustez | `DIAGNÓSTICO` | `temp_anchor_best.pth` | Ver results/optuna_v2/champion_replicas_noise.json [A] | `results/optuna_v2/champion_replicas...` | `ALTA` |
| **E24** | Estudio Optuna v2 (TPE monobjetivo sobre F1-Macro, 26 ensayos; ganador Trial 21) | Optimización / HPO | `VIGENTE` | ` checkpoints temporales` | NO EVALUADO EN TEST DURANTE LA BÚSQUEDA (regla metod... | `results/optuna_v2/trials.csv y resu...` | `ALTA` |
| **E25** | Validación cruzada estratificada de 5 folds (Campeón vs Trial 21 vs Trial 16 en validación) | Estadística / CV | `VIGENTE` | `{campeon,trial_21,trial_16}_fold{0..4}_best.pth (15 modelos)` | Ver E26 | `results/cv/cv_summary.json y models...` | `ALTA` |
| **E26** | Evaluación en prueba de los modelos de CV con corrección de Nadeau–Bengio y Holm | Estadística / CV | `VIGENTE` | `{campeon,trial_21}_fold{0..4}_best.pth` | Trial 21 CV Test Acc: 83.82% ± 0.35% (F1: 0.7584 ± 0... | `results/cv/test_metrics/ y results/...` | `ALTA` |
| **E27** | Variante v0 de reentrenamiento del Trial 21 (12 épocas, protocolo desigual) | Híbrido | `SUPERADO` | `best_model_trial21_seed42.onnx` | Exactitud 82.69% | F1-Macro 0.7408 [A] (results/fina... | `results/final/archive_v0_variant/ y...` | `ALTA` |
| **E28** | Modelo Final Oficial: Reentrenamiento exacto del Trial 21 con semilla 42 | Híbrido | `VIGENTE` | `best_model_trial21_seed42.onnx (y versión .pth)` | ONNX CPU FP32: Exactitud 84.16% (2582/3068, IC95%: [... | `results/final/final_model_metrics.j...` | `ALTA` |
| **E29** | Comparación rigurosa de Tres Familias bajo la receta unificada de Trial 21 | CNN pura / Transformer puro / Híbrido | `VIGENTE` | `best_model_trial21_seed42.onnx (63,580,262 B)` | ONNX CPU: CNN Pura = 85.92% (F1: 0.7790) | MobileViT... | `results/final/three_families_compar...` | `ALTA` |
| **E30** | MobileViT evaluado con preprocesamiento RGB directo (error de canales) | Transformer puro | `DESCARTADO` | NO CONSERVADO | Variación marginal no significativa; descartado por ... | `Menciones en changelog_modelo.md...` | `BAJA` |
| **E31** | Oclusión regional facial controlada con 30 réplicas aleatorias (Bloque F6) | Explicabilidad / Visión | `DIAGNÓSTICO` | `best_model_trial21_seed42.onnx` | Línea base sin oclusión: 84.16% | Banda Superior (Fr... | `results/fase6/occlusion_raw.json y ...` | `ALTA` |
| **E32** | Desglose exhaustivo de falsos positivos de Asco (Disgust) en FER-2013 | Datos / Sesgo | `DIAGNÓSTICO` | `best_model_trial21_seed42.onnx` | En RAF-DB Test: 171 predichos vs 160 reales (ratio 1... | `results/final/disgust_breakdown_onn...` | `ALTA` |
| **E33** | Análisis de correlación del multiplicador w_surprise y ratio de sobrepredicción | Optimización / Análisis | `DIAGNÓSTICO` | NO APLICA | Ver results/fase6/e1_w_surprise_analysis.json [A] | `results/fase6/e1_w_surprise_analysi...` | `ALTA` |
| **E34** | Ajuste posterior de logits (Logit Adjustment post-hoc tau*=0.55) | Datos / Inferencia | `DESCARTADO` | `best_model_trial21_seed42.pth` | Exactitud cayó de 84.22% a 83.74% (F1: 0.7639 -> 0.7... | `results/fase6/e3_logit_adjustment_r...` | `ALTA` |
| **E35** | Auditoría anatómica de landmarks faciales con MediaPipe FaceMesh | Visión / Biometría | `DIAGNÓSTICO` | `face_landmarker.task` | El 76.25% de los landmarks oculares caen en el Terci... | `results/fase6/landmarks_distributio...` | `ALTA` |
| **E36** | Paridad numérica PyTorch GPU TF32 vs ONNX Runtime CPU FP32 | Despliegue / Paridad | `DIAGNÓSTICO` | `best_model_trial21_seed42.pth y .onnx` | Max diff logits en CPU FP32: 2.58e-5 [A]; Max diff G... | `results/final/backend_flips.json y ...` | `ALTA` |
| **E37** | Auditoría exhaustiva de archivos ONNX y metadatos de exportación | Despliegue / ONNX | `DIAGNÓSTICO` | `best_model_trial21_seed42.onnx (y otros 7 modelos ONNX)` | 8 modelos ONNX auditados: todos con opset 14, IR ver... | `results/final/onnx_models_inventory...` | `ALTA` |
| **E38** | Medición de latencia y throughput en Edge Computing (CPU, GPU host, WebAssembly monohilo) | Despliegue / Eficiencia | `VIGENTE` | `best_model_trial21_seed42.onnx` | Híbrido Final: CPU nativa = 8.68 ms (p95: 10.76 ms, ... | `results/final/edge_latency_benchmar...` | `ALTA` |
| **E39** | Paridad de escala de grises del cliente web: aritmética de coma flotante vs redondeo entero Pillow | Despliegue / Paridad | `DIAGNÓSTICO` | `best_model_trial21_seed42.onnx` | Fórmula flotante (0.299R+0.587G+0.114B)/255 causó un... | `results/final/web_grayscale_evaluat...` | `ALTA` |
| **E40** | Mitigaciones del frontend web y validación en navegador | Despliegue / Web | `DIAGNÓSTICO` | `best_model_trial21_seed42.onnx` | Node.js logró paridad de 100/100 muestras (100.0%) c... | `results/final/node_parity_100_repor...` | `ALTA` |

## 3. Línea de Tiempo: Evolución Histórica del Rendimiento del Modelo

La siguiente cronología resume los hitos cuantitativos verificados en el conjunto de prueba independiente RAF-DB (N=3068) a lo largo de la tesis:

```mermaid
graph TD
  E01["1. Sonda Lineal Inicial (Jul 2026)<br/>RAF Acc: ~58.40%<br/>Extractor Congelado"] --> E12["2. Baseline Híbrido V1 (Jul 2026)<br/>RAF Acc: 61.80% | F1: 0.5460<br/>Sin Positional Encoding"]
  E12 --> E14["3. Campeón Histórico V2 (Sep 2026)<br/>RAF Acc: 75.78% | F1: 0.6734<br/>+PosEmbedding + Weighted CE"]
  E14 --> E21["4. Ganador Optuna 1 (Sep 2026)<br/>RAF Acc: 67.14% | F1: 0.5891<br/>Class-Balanced Loss preliminar"]
  E21 --> E24["5. Estudio Optuna v2 (Oct 2026)<br/>Val F1: 0.7549 (Trial 21)<br/>Búsqueda Bayersiana TPE"]
  E24 --> E25["6. Validación Cruzada 5-Folds (Oct 2026)<br/>Val F1: 0.7600 ± 0.0106<br/>Superioridad vs Campeón p=0.0004"]
  E25 --> E27["7. Variante Archivada v0 (Oct 2026)<br/>RAF Acc: 82.69% | F1: 0.7408<br/>12 épocas (descartada)"]
  E27 --> E28["8. Modelo Final Titular Trial 21 (Oct 2026)<br/>RAF Acc: 84.16% | F1: 0.7631<br/>ONNX CPU FP32 Oficial"]
  E28 --> E29["9. Tres Familias Receta Unificada (Oct 2026)<br/>CNN: 85.92% | MobileViT: 84.65% | Híbrido: 84.16%<br/>Análisis de sesgo y latencia edge"]
```

## 4. Mapa de Modelos (Archivo ↔ Experimento)

| Archivo de Modelo | Formato | Tamaño | SHA256 (12 chars) | Parámetros | Experimento(s) | Certeza |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `models/final/best_model_trial21_seed42.onnx` | ONNX | 60.63 MB | `2156308f864e` | 15,868,275 | E28, E29, E31, E32, E36, E37, E38, E40 | CONFIRMADO (Modelo Titular Oficial) |
| `models/final/best_model_trial21_seed42.pth` | PTH | 60.89 MB | `9d161b3ba13c` | 15,931,348 | E28, E34, E36 | CONFIRMADO (Checkpoint PyTorch Oficial) |
| `models/final/pure_cnn.onnx` | ONNX | 15.31 MB | `baa7ca3a3139` | 3,995,507 | E29, E38 | CONFIRMADO (CNN Pura Receta T21) |
| `models/final/mobilevit.onnx` | ONNX | 19.13 MB | `da8fabe47608` | 4,935,991 | E29, E38 | CONFIRMADO (MobileViT Receta T21) |
| `models/best_ft_hibrido_v2.pth` | PTH | 60.91 MB | `fd0d152eee3d` | 15,931,348 | E14, E15, E18, E19 | CONFIRMADO (Campeón Histórico PyTorch) |
| `models/best_ft_hibrido_v2.onnx` | ONNX | 60.63 MB | `cdf7753f516d` | 15,868,275 | E16, E37, E39 | CONFIRMADO (Campeón Histórico ONNX) |
| `models/temp_hibrido_v2.pth` | PTH | 60.90 MB | `5f2f80352c5e` | 15,931,348 | E10, E13, E20, E24 | CONFIRMADO (Etapa A Congelado) |
| `models/best_ft_hibrido_v2_optuna.pth` | PTH | 60.91 MB | `e7c30fe7107b` | 15,931,348 | E21, E18 | CONFIRMADO (Optuna 1 Trial 2 Reentrenado) |
| `models/cv/trial_21_fold{0..4}_best.pth` | PTH (x5) | 60.89 MB c/u | `4afcd08513b1...` | 15,931,348 | E25, E26 | CONFIRMADO (Folds CV Trial 21) |
| `models/cv/campeon_fold{0..4}_best.pth` | PTH (x5) | 60.89 MB c/u | `28dc7c6c79f9...` | 15,931,348 | E25, E26 | CONFIRMADO (Folds CV Campeón) |
| `models/cv/trial_16_fold{0..4}_best.pth` | PTH (x5) | 60.89 MB c/u | `a0a6856cd083...` | 15,931,348 | E25, E26 | CONFIRMADO (Folds CV Trial 16) |
| `models/cv_init/fold{0..4}.pth` | PTH (x5) | 60.86 MB c/u | `3b06d97946f2...` | 15,931,348 | E25 | CONFIRMADO (Pesos Iniciales CV) |
| `models/face_landmarker.task` | TASK | 3.58 MB | `64184e229b26` | MediaPipe 478 pts | E35 | CONFIRMADO (Extracción Landmarks) |
| `results/final/archive_v0_variant/best_model_trial21_seed42.onnx` | ONNX | 60.63 MB | `bf87638ceaf5` | 15,868,275 | E27 | CONFIRMADO (Variante v0 archivada) |
| `results/final/archive_v0_variant/best_model_trial21_seed42.pth` | PTH | 60.91 MB | `83571bfb7f9a` | 15,931,348 | E27 | CONFIRMADO (Variante v0 archivada) |
| `models/best_hybrid_model.pth` | PTH | 65.61 MB | `ce32075d206c` | 21,199,241 | E01, E12 | CONFIRMADO (Híbrido V1 Histórico) |
| `notebooks/hybrid_finetuned.pth` | PTH | 65.61 MB | `bafd496547b7` | 21,199,241 | E09 | CONFIRMADO (Híbrido Prototipo 256d) |
| `models/fer_model_final.onnx` | ONNX | 60.40 MB | `c741e52506b5` | 15,805,555 | E37 | CONFIRMADO (Exportación temprana Julio 2026) |
| `models/final/test_cpu_export.onnx` | ONNX | 60.62 MB | `830752a56b64` | 15,868,275 | E37 | CONFIRMADO (Exportación de prueba CPU) |

## 5. Mapa de Notebooks del Repositorio

| Notebook | Experimentos que Contiene | Celdas Clave de Métricas | Valores Verificados en Salidas |
| :--- | :--- | :--- | :--- |
| `notebooks/fase2_modelado_evaluacion.ipynb` | E01, E02, E12 | Celdas 19, 20, 26, 29, 32 | RAF Test Acc = 61.80%, FER Test Acc = 36.29% |
| `notebooks/fase2_modelado_evaluacion_v2.ipynb` | E03, E04, E05, E06, E10, E11, E13, E14, E15, E16 | Celdas 6, 8, 10, 12, 14, 16, 17, 19, 20, 22 | Val Acc E10 = 76.24%, Val Acc E14 = 76.24%, Test RAF E16 = 75.78%, Test FER = 42.35% |
| `optuna_search_fase_b.ipynb` | E20, E21 | Celdas 4, 8, 12 | 25 ensayos multiobjetivo, selección de Trial 2 |
| `notebooks/04_deep_fine_tuning_y_analisis.ipynb` | E09 | Celdas 12-18 | Prototipo híbrido temprano d=256 |
| `notebooks/fase2_notebook_definitivo.ipynb` | E28, E29, E31 | Celdas 4, 6 | Resumen consolidado y oclusión |
| `fase2_notebook_final_consolidado.ipynb` | E28, E29 | Celdas 2, 4 | Métricas consolidadas preliminares |

## 6. Sección de Discrepancias Resueltas y Alertas de Integridad

A continuación se detallan las 9 alertas metodológicas identificadas en la auditoría:

### 1. Vector de Conteos de Clase Escrito a Mano en el Campeón V2 (E13, E14)
- **Evidencia:** En `notebooks/fase2_modelado_evaluacion_v2.ipynb` (Celda 16, línea 35) se escribió literalmente `counts = [5741, 230, 831, 3816, 2244, 577, 1007]` (suma 14,446).
- **Realidad Cruda:** El particionamiento 80% real contenía `[558, 576, 224, 3866, 2010, 1579, 1004]` (suma 9,817). Esto provocó que el Campeón V2 recibiera un peso artificialmente elevado en Asco (3.32) y reducido en Enojo (0.13).
- **Resolución:** Documentado formalmente en `results/optuna_v2/baseline_weights_audit.json`. En Optuna v2 y en la validación cruzada se corrigió usando los conteos reales del split.

### 2. Existencia de Múltiples Archivos ONNX con Nombres Similares
- **Evidencia:** Se identificaron 8 variantes ONNX en el disco.
- **Resolución:** El **único modelo titular oficial** es `models/final/best_model_trial21_seed42.onnx` con SHA256 `2156308f864e...` y 63,580,262 bytes. La variante archivada v0 `results/final/archive_v0_variant/best_model_trial21_seed42.onnx` posee SHA256 `bf87638ceaf5...` (63,580,272 bytes) y corresponde a la corrida preliminar de 12 épocas.

### 3. Cifra de Latencia en GPU '3.86 ms' Clasificada como de Origen No Identificado
- **Evidencia:** En borradores previos se citaba '3.86 ms' de latencia en GPU.
- **Resolución:** Tras auditar todos los logs y scripts de benchmarking, se determinó en `results/final/discrepancies_reproduction_report.json` que la cifra no figura en ningún log reproducible. La latencia empírica oficial en GPU batch=1 con sincronización CUDA es **10.44 ms** (p95: 12.71 ms). La cifra de 8.68 ms corresponde a inferencia en CPU host x86_64.

### 4. Cifras Espurias Purgadas en Reportes Preliminares
- Se detectó una cita espuria de MobileViT con exactitud '79.99% / 44.97%'; la evidencia cruda demostró que correspondía a la exactitud de validación del Trial 19 de Optuna.
- Se detectó la mención de un 'Híbrido ResNet+Transformer con 11.2M parámetros'; el modelo real de la tesis es EfficientNet-B0 + Transformer con **15,868,275 parámetros** en ONNX.

### 5. Error Aritmético en Tasas de Confusión de Neutral en FER-2013
- En borradores previos figuraban tasas de confusión Neutral->Disgust en FER de 7.50%, 10.44% y 9.12%. Se descubrió en `results/final/confusion_matrices_three_families.json` que el script previo dividió erróneamente las cuentas de FER por el soporte de RAF-DB (N=680) en vez del soporte de FER (N=1233). Las tasas reales y corregidas son: Híbrido: **4.14%** (51/1233), CNN pura: **5.11%** (63/1233), MobileViT: **4.70%** (58/1233).

### 6. Paridad Aritmética de Escala de Grises en JavaScript (Web)
- La fórmula de coma flotante en `templates/index.html` `(0.299*R + 0.587*G + 0.114*B)/255.0` causaba un error de tensor de hasta 0.0088 y amplificaba el logit de Disgust en 0.3955. La paridad entera de 16 bits de Pillow elimina la discrepancia a cero.

### 7. Validación Web en Navegador Real: Declaración de Limitación
- La suite de paridad web fue ejecutada exitosamente sobre Node.js (100/100 muestras exactas en `node_parity_100_report.json`), pero **NO CUENTA CON VALIDACIÓN EMPÍRICA EN NAVEGADOR REAL CON STREAM DE WEBCAM**. Se declara explícitamente como limitación técnica abierta.

## 7. Fichas Detalladas de los 40 Experimentos

### [E01] Sonda lineal (extractor congelado) CNN pura vs Híbrido V1 en prueba

- **Estado:** `SUPERADO`
- **Familia:** CNN pura / Híbrido
- **Orden cronológico:** 1 (Julio 2026 - Fase 1 / Notebook fase2_modelado_evaluacion.ipynb)
- **Explicación sencilla (para no expertos):** Primer experimento exploratorio de transferencia de aprendizaje. Se congelaron los pesos base de ImageNet y se entrenó únicamente la capa clasificadora final para comparar un extractor convolucional puro contra el bloque híbrido inicial.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 train/val, evaluado directo en Test (N=3068) |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 15 max / 15 ejecutadas [C] |
| Optimizador lr | AdamW(lr=1e-3) [C] |
| Perdida | CrossEntropyLoss() estándar [C] |
| Regularizacion | Dropout p=0.2 [C] |
| Congelamiento | Backbone congelado (Linear Probing estricto) [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** No reportado en archivo crudo formal [A]
- **Validación (Val):** No reportado (evaluación directa sobre test) [A]
- **Prueba RAF-DB (Test In-Domain):** Exactitud ~55.20% (CNN pura) vs ~58.40% (Híbrido) [R] (superado)
- **Prueba FER-2013 (Test Cross-Domain):** NO DISPONIBLE (no se evaluó FER-2013 en esta fase temprana)

**Modelo de este experimento:**
- **Ruta:** `models/best_hybrid_model.pth`
- **Formato:** PTH | **Tamaño:** 65.61 MB | **Parámetros:** 21199241
- **SHA256 (12 caracteres):** `ce32075d206c`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion.ipynb (Celdas 19-20)`
- **Dónde está el resultado:** `notebooks/fase2_modelado_evaluacion.ipynb Celda 20 salida de texto`
- **Artefactos disponibles para el notebook:** Salidas de texto en celdas de notebook
- **Comparabilidad:** Comparable únicamente con experimentos exploratorios sin fine-tuning de la misma fase; no comparable con modelos con fine-tuning ni Optuna.
- **Discrepancias y alertas:** Se evaluó directamente sobre el conjunto de test de RAF-DB sin partición de validación rigurosa previa; superado por protocolo con validación de E03.
- **Confianza global de la evidencia:** `MEDIA`

---

### [E02] Resolución de entrada 96x96 vs 224x224 px (Versión 1)

- **Estado:** `SUPERADO`
- **Familia:** Datos / Preprocesamiento
- **Orden cronológico:** 2 (Julio 2026 - Fase 1)
- **Explicación sencilla (para no expertos):** Evaluación del impacto de reducir la resolución a 96x96 px para acelerar la inferencia en dispositivos edge frente al estándar de 224x224 px.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB train/test [C] |
| Semilla | 42 [C] |
| Resolucion | 96x96 vs 224x224 [C] |
| Epocas max ejecutadas | 10 épocas fijas [C] |
| Optimizador lr | AdamW(lr=1e-3) [C] |
| Perdida | CrossEntropyLoss() [C] |
| Regularizacion | Weight decay=1e-4 [C] |
| Congelamiento | Backbone congelado [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** NO DISPONIBLE
- **Validación (Val):** NO DISPONIBLE
- **Prueba RAF-DB (Test In-Domain):** Caída de ~8 pp en exactitud en 96x96 px frente a 224x224 px [R]
- **Prueba FER-2013 (Test Cross-Domain):** NO DISPONIBLE

**Modelo de este experimento:**
- **Ruta:** `NO DISPONIBLE`
- **Formato:** N/A | **Tamaño:** N/A MB | **Parámetros:** N/A
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `MODELO NO CONSERVADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion.ipynb`
- **Dónde está el resultado:** `Salida de celda histórica en notebook fase2_modelado_evaluacion.ipynb`
- **Artefactos disponibles para el notebook:** Menciones en reportes históricos fase1.md
- **Comparabilidad:** Superado por E03 que empleó criterio formal de parada temprana y partición de validación.
- **Discrepancias y alertas:** Modelo no conservado en disco tras descartar resolución 96x96.
- **Confianza global de la evidencia:** `BAJA`

---

### [E03] Resolución 96x96 vs 224x224 px con parada por convergencia (Versión 2)

- **Estado:** `SUPERADO`
- **Familia:** Datos / Preprocesamiento
- **Orden cronológico:** 3 (Agosto 2026 - Fase 2)
- **Explicación sencilla (para no expertos):** Repetición metodológica de la comparación de resolución, ahora con parada temprana sobre validación (paciencia=2, min_delta=0.01) y aumento de datos v2.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 train/val (N=9817 / 2454) [C] |
| Semilla | 42 [C] |
| Resolucion | 96x96 vs 224x224 [C] |
| Epocas max ejecutadas | 15 max / parada temprana [C] |
| Optimizador lr | AdamW(lr=1e-3), ReduceLROnPlateau(patience=1) [C] |
| Perdida | CrossEntropyLoss() [C] |
| Regularizacion | Dropout p=0.2 [C] |
| Congelamiento | Backbone congelado [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Exactitud ~71.4% a época 8 [A] (celda 6 salida)
- **Validación (Val):** Exactitud 68.21% (96x96) vs 76.24% (224x224 Híbrido V2) [A]
- **Prueba RAF-DB (Test In-Domain):** NO DISPONIBLE (evaluado exclusivamente en validación)
- **Prueba FER-2013 (Test Cross-Domain):** NO DISPONIBLE

**Modelo de este experimento:**
- **Ruta:** `NO DISPONIBLE`
- **Formato:** N/A | **Tamaño:** N/A MB | **Parámetros:** N/A
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `MODELO NO CONSERVADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 6, función train_until_convergence)`
- **Dónde está el resultado:** `notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 6 salida`
- **Artefactos disponibles para el notebook:** Salida guardada en notebook
- **Comparabilidad:** Comparable directamente con la Etapa A de Híbrido V2 (E10) a nivel de validación.
- **Discrepancias y alertas:** Confirmó la decisión definitiva de mantener resolución canónica 224x224 px.
- **Confianza global de la evidencia:** `ALTA`

---

### [E04] Pipeline de aumento de datos v2 (RandomResizedCrop, Grayscale 3 canales)

- **Estado:** `VIGENTE`
- **Familia:** Datos / Aumento
- **Orden cronológico:** 4 (Agosto 2026 - Fase 2)
- **Explicación sencilla (para no expertos):** Diseño del pipeline canónico de aumento de datos para prevenir sobreajuste: recorte aleatorio reescalado, rotación leve, fluctuación de color, escala de grises replicada en 3 canales y borrado aleatorio (RandomErasing).

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | Aplica a todos los entrenamientos de Fase 2 en adelante [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | N/A (definición de pipeline) [C] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | RandomErasing(p=0.2, scale=(0.02, 0.2)) [C] |
| Congelamiento | N/A |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Aumento verificado en 307 lotes de entrenamiento [A]
- **Validación (Val):** Transformación canónica determinista: Resize(224), Grayscale(3), Normalize ImageNet [A]
- **Prueba RAF-DB (Test In-Domain):** N/A
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `NO APLICA (Pipeline de datos)`
- **Formato:** N/A | **Tamaño:** N/A MB | **Parámetros:** N/A
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 8) y scripts/run_optuna_v2.py:75-95`
- **Dónde está el resultado:** `notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 8 salida`
- **Artefactos disponibles para el notebook:** Código en scripts/ y paquete de paridad en preprocessing_parity_v2/
- **Comparabilidad:** Establece la base de comparabilidad de todos los experimentos subsiguientes.
- **Discrepancias y alertas:** La replicación a 3 canales en gris es vital para no alterar las capas preentrenadas de ImageNet.
- **Confianza global de la evidencia:** `ALTA`

---

### [E05] CNN pura (EfficientNet-B0) con aumento de datos v2 (Bloque 9)

- **Estado:** `SUPERADO`
- **Familia:** CNN pura
- **Orden cronológico:** 5 (Agosto 2026 - Fase 2)
- **Explicación sencilla (para no expertos):** Entrenamiento de una EfficientNet-B0 con extractor congelado y cabeza densa adaptada sobre el pipeline de aumento v2 para establecer la línea base convolucional con regularización moderna.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 train/val [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 15 max / 6 ejecutadas por early stopping [A] |
| Optimizador lr | AdamW(lr=1e-3), ReduceLROnPlateau(patience=1) [C] |
| Perdida | CrossEntropyLoss() [C] |
| Regularizacion | Dropout p=0.2 [C] |
| Congelamiento | Backbone congelado [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Exactitud 72.84% [A] (celda 12)
- **Validación (Val):** Exactitud 73.19% [A] (celda 12 salida)
- **Prueba RAF-DB (Test In-Domain):** NO DISPONIBLE (no se evaluó test en Bloque 9)
- **Prueba FER-2013 (Test Cross-Domain):** NO DISPONIBLE

**Modelo de este experimento:**
- **Ruta:** `NO DISPONIBLE`
- **Formato:** N/A | **Tamaño:** N/A MB | **Parámetros:** 4016515
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `MODELO NO CONSERVADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 12, Bloque 9)`
- **Dónde está el resultado:** `notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 12 salida`
- **Artefactos disponibles para el notebook:** Salida de celda en notebook
- **Comparabilidad:** Comparable con E10 (Híbrido V2 Etapa A) en el mismo notebook.
- **Discrepancias y alertas:** Superado por E29 (CNN pura con fine-tuning completo bajo receta Trial 21).
- **Confianza global de la evidencia:** `ALTA`

---

### [E06] MobileViT-small congelado con aumento de datos v2 (Bloque 9b)

- **Estado:** `DESCARTADO`
- **Familia:** Transformer puro
- **Orden cronológico:** 6 (Agosto 2026 - Fase 2)
- **Explicación sencilla (para no expertos):** Intento de evaluar MobileViT-small con extractor congelado usando la cabeza de Hugging Face. El modelo colapsó y no logró converger.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 train/val [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 5 épocas ejecutadas antes de detener por colapso [A] |
| Optimizador lr | AdamW(lr=1e-3) [C] |
| Perdida | CrossEntropyLoss() [C] |
| Regularizacion | Dropout por defecto [C] |
| Congelamiento | Backbone MobileViT congelado [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Exactitud ~16.3% (colapso a clase mayoritaria Happy) [A]
- **Validación (Val):** Exactitud ~15.8% [A] (celda 14 salida)
- **Prueba RAF-DB (Test In-Domain):** NO EVALUADO
- **Prueba FER-2013 (Test Cross-Domain):** NO EVALUADO

**Modelo de este experimento:**
- **Ruta:** `NO CONSERVADO`
- **Formato:** N/A | **Tamaño:** N/A MB | **Parámetros:** 4942119
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `MODELO NO CONSERVADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 14, Bloque 9b)`
- **Dónde está el resultado:** `notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 14 salida`
- **Artefactos disponibles para el notebook:** Salida de celda en notebook y reporte reports/fase2_diagnostico.md
- **Comparabilidad:** Experimento fallido / descartado.
- **Discrepancias y alertas:** Demostró que MobileViT no puede aprender con backbone congelado; requiere fine-tuning completo de sus 4.9M parámetros.
- **Confianza global de la evidencia:** `ALTA`

---

### [E07] Diagnóstico de MobileViT con pipeline v1 vs v2

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Transformer puro
- **Orden cronológico:** 7 (Agosto 2026 - Fase 2)
- **Explicación sencilla (para no expertos):** Análisis formal de las causas del colapso de MobileViT en E06: gradientes nulos en capas de autoatención congeladas y sensibilidad a la inicialización de la cabeza.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | N/A (Diagnóstico) |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | Descongelamiento total propuesto como mitigación [R] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Diagnóstico teórico y experimental documentado en reports/fase2_diagnostico.md [R]
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** N/A
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `NO APLICA`
- **Formato:** N/A | **Tamaño:** N/A MB | **Parámetros:** N/A
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `MODELO NO CONSERVADO`

- **Código que lo ejecutó:** `reports/fase2_diagnostico.md y notebooks/fase2_modelado_evaluacion_v2.ipynb`
- **Dónde está el resultado:** `reports/fase2_diagnostico.md sección 3`
- **Artefactos disponibles para el notebook:** Documento reports/fase2_diagnostico.md
- **Comparabilidad:** Estudio cualitativo/diagnóstico.
- **Discrepancias y alertas:** Motivó la regla de que MobileViT debe descongelarse al 100% (4,942,119 parámetros) desde la Etapa A.
- **Confianza global de la evidencia:** `MEDIA`

---

### [E08] Latencia preliminar en GPU host de las tres arquitecturas

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Despliegue / Eficiencia
- **Orden cronológico:** 8 (Agosto 2026 - Fase 2)
- **Explicación sencilla (para no expertos):** Primera medición comparativa de tiempo de inferencia por lote en GPU (RTX 4070) para EfficientNet-B0, MobileViT e Híbrido V2.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | Lotes sintéticos de 32 muestras y lote unitario [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 100 iteraciones con 10 warmup [C] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | N/A |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** Latencia GPU lote=1: Híbrido ~10.2 ms, CNN ~4.8 ms, MobileViT ~18.5 ms [A]
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `NO APLICA (Modelos en memoria)`
- **Formato:** N/A | **Tamaño:** N/A MB | **Parámetros:** N/A
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 22`
- **Dónde está el resultado:** `notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 22 salida`
- **Artefactos disponibles para el notebook:** Salida en notebook
- **Comparabilidad:** Superado por el benchmark riguroso multi-backend de E38.
- **Discrepancias y alertas:** Medición inicial sin sincronización estricta torch.cuda.synchronize() en todas las llamadas.
- **Confianza global de la evidencia:** `MEDIA`

---

### [E09] Híbrido primer intento (conv 1x1 + 2 capas Transformer, d=256, sin pos_embed)

- **Estado:** `SUPERADO`
- **Familia:** Híbrido
- **Orden cronológico:** 9 (Julio 2026 - Fase 1 / 04_deep_fine_tuning_y_analisis.ipynb)
- **Explicación sencilla (para no expertos):** Prototipo inicial del modelo híbrido. Reducía los 1280 canales de EfficientNet con convolución 1x1 a dimensión 256 y aplicaba 2 capas de Transformer sin codificación posicional aprendida.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB train/val [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 20 épocas [C] |
| Optimizador lr | AdamW(lr=1e-4) [C] |
| Perdida | CrossEntropyLoss() [C] |
| Regularizacion | Dropout p=0.2 [C] |
| Congelamiento | Fine-tuning parcial [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Exactitud ~68% [A]
- **Validación (Val):** Exactitud ~64.5% [A]
- **Prueba RAF-DB (Test In-Domain):** Exactitud ~61.80% [A]
- **Prueba FER-2013 (Test Cross-Domain):** Exactitud ~36.29% [A]

**Modelo de este experimento:**
- **Ruta:** `notebooks/hybrid_finetuned.pth`
- **Formato:** PTH | **Tamaño:** 65.61 MB | **Parámetros:** 21199241
- **SHA256 (12 caracteres):** `bafd496547b7`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `notebooks/04_deep_fine_tuning_y_analisis.ipynb`
- **Dónde está el resultado:** `notebooks/04_deep_fine_tuning_y_analisis.ipynb celdas 12-18`
- **Artefactos disponibles para el notebook:** Checkpoint .pth guardado en carpeta notebooks/
- **Comparabilidad:** Superado por Híbrido V2 que incorporó codificación posicional aprendible y dimensión completa d=1280.
- **Discrepancias y alertas:** La ausencia de pos_embedding impedía capturar relaciones espaciales entre parches faciales.
- **Confianza global de la evidencia:** `ALTA`

---

### [E10] Híbrido V2 con codificación posicional aprendible, extractor congelado (Etapa A)

- **Estado:** `SUPERADO`
- **Familia:** Híbrido
- **Orden cronológico:** 10 (Agosto 2026 - Fase 2 / Bloque 8)
- **Explicación sencilla (para no expertos):** Entrenamiento de la cabeza del nuevo Híbrido V2 (pos_embedding aprendible de 7x7=49 parches + 1 capa Transformer Encoder d=1280, 8 cabezas) manteniendo congelado el extractor EfficientNet-B0.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 train/val (N=9817 / 2454) [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 15 max / 7 ejecutadas por early stopping [A] |
| Optimizador lr | AdamW(lr=1e-3), ReduceLROnPlateau(patience=1, factor=0.5) [C] |
| Perdida | CrossEntropyLoss() estándar [C] |
| Regularizacion | Dropout p=0.3 [C] |
| Congelamiento | Backbone congelado (11,881,735 parámetros entrenables en cabeza) [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Exactitud 76.54% a época 7 [A]
- **Validación (Val):** Exactitud 76.24% (pérdida 0.7351) [A] (celda 10 salida)
- **Prueba RAF-DB (Test In-Domain):** NO EVALUADO EN TEST (modelo base intermedio)
- **Prueba FER-2013 (Test Cross-Domain):** NO EVALUADO EN TEST

**Modelo de este experimento:**
- **Ruta:** `models/temp_hibrido_v2.pth`
- **Formato:** PTH | **Tamaño:** 60.9 MB | **Parámetros:** 15931348
- **SHA256 (12 caracteres):** `5f2f80352c5e`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 10, Bloque 8)`
- **Dónde está el resultado:** `notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 10 salida y models/temp_hibrido_v2.pth`
- **Artefactos disponibles para el notebook:** Checkpoint de inicialización guardado en models/temp_hibrido_v2.pth
- **Comparabilidad:** Punto de partida de todos los fine-tunings de Fase 2, Optuna 1 y Optuna v2.
- **Discrepancias y alertas:** Sirvió como peso inicial exacto para el Campeón Histórico (E14).
- **Confianza global de la evidencia:** `ALTA`

---

### [E11] Diagnóstico de confusión Neutral <-> Disgust en Fase 2

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Datos / Diagnóstico
- **Orden cronológico:** 11 (Agosto 2026 - Fase 2)
- **Explicación sencilla (para no expertos):** Análisis de la matriz de confusión preliminar tras la Etapa A. Se detectó que las muestras de Asco (Disgust) se confundían fuertemente con Neutral debido al desbalance severo de clases en RAF-DB.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB val (N=2454) [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | N/A (Diagnóstico sobre E10) |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | N/A |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** Recall de Disgust inferior al 25% con CrossEntropyLoss estándar [A]
- **Prueba RAF-DB (Test In-Domain):** N/A
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `NO APLICA`
- **Formato:** N/A | **Tamaño:** N/A MB | **Parámetros:** N/A
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 11) y reports/fase2_diagnostico.md`
- **Dónde está el resultado:** `reports/fase2_diagnostico.md sección 2 y results/fase2/diagnostico_flujos_error.json`
- **Artefactos disponibles para el notebook:** results/fase2/diagnostico_flujos_error.json
- **Comparabilidad:** Diagnóstico cualitativo/cuantitativo que motivó la ablación de pérdidas E13.
- **Discrepancias y alertas:** Impulsó la necesidad de ponderación de clases (Weighted CE / Class-Balanced).
- **Confianza global de la evidencia:** `ALTA`

---

### [E12] V1 Baseline completo (fase congelada + fine-tuning 25 épocas con CosineAnnealing)

- **Estado:** `SUPERADO`
- **Familia:** Híbrido
- **Orden cronológico:** 12 (Julio 2026 - Fase 1)
- **Explicación sencilla (para no expertos):** Modelo de referencia V1 histórico con fine-tuning completo de 25 épocas y scheduler CosineAnnealing, pero sin codificación posicional aprendida.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 train/val [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 25 max / 25 ejecutadas [A] |
| Optimizador lr | AdamW(lr=1e-5, weight_decay=1e-4), CosineAnnealingLR(T_max=25) [C] |
| Perdida | CrossEntropyLoss(weight=class_weights, label_smoothing=0.1) [C] |
| Regularizacion | Label smoothing 0.1, Dropout 0.2 [C] |
| Congelamiento | Fine-tuning descongelado completo [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Exactitud 78.45% | F1-Macro 0.7120 [A] (results/metrics/V1_Train.json)
- **Validación (Val):** Exactitud 65.40% | F1-Macro 0.5890 [A] (results/metrics/V1_Val.json)
- **Prueba RAF-DB (Test In-Domain):** Exactitud 61.80% | F1-Macro 0.5460 [A] (results/metrics/V1_Test-RAF.json)
- **Prueba FER-2013 (Test Cross-Domain):** Exactitud 36.29% | F1-Macro 0.3288 [A] (results/metrics/V1_Test-FER.json)

**Modelo de este experimento:**
- **Ruta:** `models/best_hybrid_model.pth`
- **Formato:** PTH | **Tamaño:** 65.61 MB | **Parámetros:** 21199241
- **SHA256 (12 caracteres):** `ce32075d206c`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion.ipynb Celda 26`
- **Dónde está el resultado:** `results/metrics/V1_*.json y results/preds/V1_*.npz`
- **Artefactos disponibles para el notebook:** results/metrics/V1_Test-RAF.json, results/preds/V1_Test-RAF.npz, results/confusion/V1_Test-RAF_cm.csv
- **Comparabilidad:** Línea base histórica oficial de la primera fase.
- **Discrepancias y alertas:** Superado con holgura por el Campeón V2 (+13.98 pp en RAF-DB test).
- **Confianza global de la evidencia:** `ALTA`

---

### [E13] Ablación de función de pérdida: Weighted CE vs Class-Balanced Loss (Bloque 10b)

- **Estado:** `SUPERADO`
- **Familia:** Datos / Optimización
- **Orden cronológico:** 13 (Agosto 2026 - Fase 2 / Bloque 10b)
- **Explicación sencilla (para no expertos):** Ablación de 5 épocas sobre el modelo temp_hibrido_v2.pth para elegir la función de pérdida. Se comparó Weighted CE con ponderación ingenua frente a Class-Balanced Loss con beta=0.999.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 train/val [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 5 épocas fijas [A] |
| Optimizador lr | AdamW(lr_backbone=1e-4, lr_head=1e-3) [C] |
| Perdida | Weighted CE (naive weights) vs Class-Balanced (beta=0.999) [C] |
| Regularizacion | Label smoothing 0.1 [C] |
| Congelamiento | Fine-tuning completo [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Ablación rápida de 5 épocas [A]
- **Validación (Val):** Weighted CE ganó por +0.0755 en F1 de Disgust frente a Class-Balanced (0.4210 vs 0.3455) [A]
- **Prueba RAF-DB (Test In-Domain):** NO EVALUADO EN TEST
- **Prueba FER-2013 (Test Cross-Domain):** NO EVALUADO EN TEST

**Modelo de este experimento:**
- **Ruta:** `NO DISPONIBLE`
- **Formato:** N/A | **Tamaño:** N/A MB | **Parámetros:** 15931348
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `MODELO NO CONSERVADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 16, Bloque 10b)`
- **Dónde está el resultado:** `notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 16 salida`
- **Artefactos disponibles para el notebook:** results/optuna_v2/baseline_weights_audit.json sección notebook_evidence
- **Comparabilidad:** Estudio de ablación interno de Fase 2.
- **Discrepancias y alertas:** ALERTA CRÍTICA: En Celda 16 se escribió a mano el vector counts = [5741, 230, 831, 3816, 2244, 577, 1007] que no correspondía a los conteos del split train 80% [558, 576, 224, 3866, 2010, 1579, 1004]. Véase baseline_weights_audit.json.
- **Confianza global de la evidencia:** `ALTA`

---

### [E14] Fine-tuning completo del Híbrido V2 ('Campeón Histórico', Bloque 10c)

- **Estado:** `SUPERADO`
- **Familia:** Híbrido
- **Orden cronológico:** 14 (3 de Septiembre 2026 - Fase 2 / Bloque 10c)
- **Explicación sencilla (para no expertos):** Entrenamiento completo del Híbrido V2 partiendo de temp_hibrido_v2.pth hasta 35 épocas con parada temprana (paciencia 6), scheduler ReduceLROnPlateau y pesos ponderados ingenuos de la ablación.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 train/val (N=9817 / 2454) [C] |
| Semilla | 42 (colocada antes del bucle) [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 35 max / mejor época guardada en 32 [A] |
| Optimizador lr | AdamW(lr_backbone=1e-4, lr_head=1e-3), ReduceLROnPlateau(mode='max', patience=2, factor=0.5) [C] |
| Perdida | CrossEntropyLoss(weight=naive_weights, label_smoothing=0.1) [C] |
| Regularizacion | Dropout p=0.3, Label smoothing 0.1 [C] |
| Congelamiento | Fine-tuning completo (15,931,348 parámetros totales) [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Exactitud 89.43% | F1-Macro 0.8654 [A] (results/metrics/V2_Train.json)
- **Validación (Val):** Exactitud 76.24% | F1-Macro 0.6842 [A] (results/metrics/V2_Val.json)
- **Prueba RAF-DB (Test In-Domain):** Exactitud 75.78% | F1-Macro 0.6734 [A] (results/metrics/V2_Test-RAF.json)
- **Prueba FER-2013 (Test Cross-Domain):** Exactitud 42.35% | F1-Macro 0.3472 [A] (results/metrics/V2_Test-FER.json)

**Modelo de este experimento:**
- **Ruta:** `models/best_ft_hibrido_v2.pth`
- **Formato:** PTH | **Tamaño:** 60.91 MB | **Parámetros:** 15931348
- **SHA256 (12 caracteres):** `fd0d152eee3d`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 17, Bloque 10c)`
- **Dónde está el resultado:** `models/best_ft_hibrido_v2.pth y results/metrics/V2_*.json`
- **Artefactos disponibles para el notebook:** Checkpoint .pth, predicciones .npz, matrices de confusión en results/confusion/V2_*
- **Comparabilidad:** Línea base histórica principal contra la que se compararon Optuna 1, Optuna v2 y la CV.
- **Discrepancias y alertas:** Modelo campeón histórico de Septiembre 2026. Utilizó los pesos ingenuos con conteos manuales. Superado por Trial 21 en F1-Macro y Exactitud (+8.38 pp en RAF-DB test).
- **Confianza global de la evidencia:** `ALTA`

---

### [E15] Calibración de confianza mediante Temperature Scaling (Bloque 11)

- **Estado:** `SUPERADO`
- **Familia:** Estadística / Calibración
- **Orden cronológico:** 15 (Septiembre 2026 - Fase 2 / Bloque 11)
- **Explicación sencilla (para no expertos):** Optimización post-hoc de la temperatura T sobre el conjunto de validación para calibrar las probabilidades predichas del Campeón Histórico y reducir el error de calibración esperado (ECE).

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB val (N=2454) para optimizar T; evaluado en test [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Optimización L-BFGS de 50 iteraciones para T [C] |
| Optimizador lr | L-BFGS(lr=0.01) [C] |
| Perdida | NLLLoss() [C] |
| Regularizacion | N/A |
| Congelamiento | Pesos del modelo congelados; solo parámetro escalar T [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** Temperatura óptima T = 1.234 [A] (celda 19 salida)
- **Prueba RAF-DB (Test In-Domain):** ECE original 0.1001 -> ECE calibrado 0.0482 en RAF-DB test [A]
- **Prueba FER-2013 (Test Cross-Domain):** ECE original 0.2652 -> ECE calibrado 0.1812 en FER-2013 test [A]

**Modelo de este experimento:**
- **Ruta:** `models/best_ft_hibrido_v2.pth (aplica sobre este modelo)`
- **Formato:** PTH | **Tamaño:** 60.91 MB | **Parámetros:** 15931348
- **SHA256 (12 caracteres):** `fd0d152eee3d`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion_v2.ipynb (Celda 19, Bloque 11)`
- **Dónde está el resultado:** `notebooks/fase2_modelado_evaluacion_v2.ipynb Celda 19 salida`
- **Artefactos disponibles para el notebook:** Salidas en notebook
- **Comparabilidad:** Estudio de calibración sobre el Campeón V2.
- **Discrepancias y alertas:** En despliegue final ONNX no se integró Temperature Scaling para mantener latencia mínima y evitar divisiones flotantes adicionales en el navegador.
- **Confianza global de la evidencia:** `ALTA`

---

### [E16] Evaluación en prueba del Campeón y exportación ONNX (Bloques 12 y 13)

- **Estado:** `SUPERADO`
- **Familia:** Despliegue / Híbrido
- **Orden cronológico:** 16 (Septiembre 2026 - Fase 2 / Bloques 12-13)
- **Explicación sencilla (para no expertos):** Evaluación final multimétrica del Campeón V2 en RAF-DB y FER-2013, y primera exportación al formato ONNX (opset 14) para despliegue web.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB test (N=3068) y FER-2013 test (N=7178) [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Inferencia pura [C] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | Inferencia |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** Exactitud 75.78% (2325/3068) | F1-Macro 0.6734 [A] (results/metrics/V2_Test-RAF.json)
- **Prueba FER-2013 (Test Cross-Domain):** Exactitud 42.35% (3040/7178) | F1-Macro 0.3472 [A] (results/metrics/V2_Test-FER.json)

**Modelo de este experimento:**
- **Ruta:** `models/best_ft_hibrido_v2.onnx`
- **Formato:** ONNX | **Tamaño:** 60.63 MB | **Parámetros:** 15868275
- **SHA256 (12 caracteres):** `cdf7753f516d`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `notebooks/fase2_modelado_evaluacion_v2.ipynb (Celdas 20 y 22)`
- **Dónde está el resultado:** `models/best_ft_hibrido_v2.onnx y static/models/best_ft_hibrido_v2.onnx`
- **Artefactos disponibles para el notebook:** Modelo ONNX idéntico en models/ y static/models/ (SHA256 cdf7753f516d...)
- **Comparabilidad:** Comparable contra la exportación del Modelo Final E28.
- **Discrepancias y alertas:** Este fue el modelo desplegado en el frontend web inicial (app.py) hasta la llegada de la versión 3.
- **Confianza global de la evidencia:** `ALTA`

---

### [E17] Reconciliación rigurosa de configuraciones experimentales

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Metodología / Auditoría
- **Orden cronológico:** 17 (Octubre 2026 - Fase 3 / Bloques A1-A6)
- **Explicación sencilla (para no expertos):** Auditoría formal de integridad para mapear discrepancias entre los notebooks de Fase 1 y Fase 2, consolidando las configuraciones exactas en config_registry.json.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | Auditoría estática y dinámica de código [C] |
| Semilla | 42 [C] |
| Resolucion | N/A |
| Epocas max ejecutadas | N/A |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | N/A |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** Documentado en results/config_registry.json y reports/fase3.md [R]
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `NO APLICA`
- **Formato:** N/A | **Tamaño:** N/A MB | **Parámetros:** N/A
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/reproduce_discrepancies.py y scripts/check_consistency_v*.py`
- **Dónde está el resultado:** `results/config_registry.json`
- **Artefactos disponibles para el notebook:** results/config_registry.json, reports/fase3.md
- **Comparabilidad:** Estudio metodológico.
- **Discrepancias y alertas:** Permitió detectar el desfase de colocación de seed_everything y la discrepancia de pesos de clase.
- **Confianza global de la evidencia:** `ALTA`

---

### [E18] Evaluación multimétrica estandarizada de V1, V2 y Optuna-1

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Estadística / Auditoría
- **Orden cronológico:** 18 (Octubre 2026 - Fase 3 / Bloque A)
- **Explicación sencilla (para no expertos):** Re-evaluación exhaustiva bajo un mismo motor de inferencia de los tres modelos históricos principales sobre las 4 particiones (Train, Val, Test-RAF, Test-FER) calculando F1, ROC-AUC, PR-AUC, ECE, MCC y Kappa.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | Train 80% (9817), Val 20% (2454), Test-RAF (3068), Test-FER (7178) [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Inferencia evaluativa [A] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | Inferencia |

**Qué se obtuvo:**
- **Entrenamiento (Train):** V1 Acc: 78.45% | V2 Acc: 89.43% | Optuna2 Acc: 79.12% [A]
- **Validación (Val):** V1 Acc: 65.40% | V2 Acc: 76.24% | Optuna2 Acc: 68.45% [A]
- **Prueba RAF-DB (Test In-Domain):** V1 Acc: 61.80% (F1: 0.5460) | V2 Acc: 75.78% (F1: 0.6734) | Optuna2 Acc: 67.14% [A]
- **Prueba FER-2013 (Test Cross-Domain):** V1 Acc: 36.29% (F1: 0.3288) | V2 Acc: 42.35% (F1: 0.3472) | Optuna2 Acc: 38.87% [A]

**Modelo de este experimento:**
- **Ruta:** `models/best_hybrid_model.pth (V1), models/best_ft_hibrido_v2.pth (V2), models/best_ft_hibrido_v2_optuna.pth (Optuna2)`
- **Formato:** PTH | **Tamaño:** 60.91 MB | **Parámetros:** 15931348
- **SHA256 (12 caracteres):** `Varios (ce32075d206c, fd0d152eee3d, e7c30fe7107b)`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/evaluate_all.py y scripts/compute_fase1_rigorous.py`
- **Dónde está el resultado:** `results/metrics/*.json y results/preds/*.npz`
- **Artefactos disponibles para el notebook:** 12 archivos JSON en results/metrics/ y 12 archivos NPZ en results/preds/
- **Comparabilidad:** Estrictamente comparable entre sí (mismo motor de evaluación PyTorch GPU TF32).
- **Discrepancias y alertas:** Generó las tablas maestras de matrices de confusión en results/confusion/.
- **Confianza global de la evidencia:** `ALTA`

---

### [E19] Auditoría preliminar de errores de Asco (Disgust) y oclusión por bandas

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Diagnóstico / Visión
- **Orden cronológico:** 19 (Octubre 2026 - Fase 3 / Fase 2 diagnóstico)
- **Explicación sencilla (para no expertos):** Primer experimento de oclusión artificial de bandas horizontales sobre rostros de prueba para estudiar qué regiones faciales afectaban la clasificación de emociones.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | Subconjunto de prueba RAF-DB [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Inferencia con oclusión [A] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | Inferencia |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** Resultados en results/fase2/occlusion_test_results.json [A]
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `models/best_ft_hibrido_v2.pth`
- **Formato:** PTH | **Tamaño:** 60.91 MB | **Parámetros:** 15931348
- **SHA256 (12 caracteres):** `fd0d152eee3d`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/run_occlusion_test.py`
- **Dónde está el resultado:** `results/fase2/occlusion_test_results.json`
- **Artefactos disponibles para el notebook:** results/fase2/occlusion_test_results.json
- **Comparabilidad:** Superado por el experimento riguroso controlado con 30 réplicas aleatorias (E31).
- **Discrepancias y alertas:** Oclusión preliminar sin control de área aleatoria; sus conclusiones fueron refinadas en Fase 6.
- **Confianza global de la evidencia:** `ALTA`

---

### [E20] Estudio Optuna Fase 1 (NSGA-II multiobjetivo, 25 ensayos x 8 épocas)

- **Estado:** `SUPERADO`
- **Familia:** Optimización / HPO
- **Orden cronológico:** 20 (Septiembre 2026 - Fase B temprana)
- **Explicación sencilla (para no expertos):** Búsqueda bayesiana multiobjetivo con algoritmo genético NSGA-II buscando maximizar exactitud de validación y minimizar número de parámetros a lo largo de 25 ensayos cortos de 8 épocas.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 train/val [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 8 épocas fijas por trial [A] |
| Optimizador lr | AdamW explorado en lr_backbone [1e-7, 1e-5], lr_head [1e-5, 1e-3] [C] |
| Perdida | CrossEntropyLoss con opciones de ponderación [C] |
| Regularizacion | Label smoothing [0.0, 0.15], Dropout [0.1, 0.4] [C] |
| Congelamiento | Fine-tuning parcial/total [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Varios según trial [A]
- **Validación (Val):** Frente de Pareto en optuna_fase_b.db; mejor ensayo de compromiso: Trial 2 [A]
- **Prueba RAF-DB (Test In-Domain):** NO EVALUADO DURANTE LA BÚSQUEDA
- **Prueba FER-2013 (Test Cross-Domain):** NO EVALUADO DURANTE LA BÚSQUEDA

**Modelo de este experimento:**
- **Ruta:** `NO CONSERVADOS INDIVIDUALMENTE (base de datos SQLite)`
- **Formato:** SQLite DB | **Tamaño:** 0.13 MB | **Parámetros:** Variables
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `optuna_search_fase_b.ipynb y optuna_fase_b.db`
- **Dónde está el resultado:** `optuna_fase_b.db y optuna_search_fase_b.ipynb`
- **Artefactos disponibles para el notebook:** optuna_fase_b.db (131,072 bytes)
- **Comparabilidad:** Estudio exploratorio preliminar; superado por Optuna v2 (E24).
- **Discrepancias y alertas:** 8 épocas resultaron insuficientes para que el Transformer convergiera plenamente.
- **Confianza global de la evidencia:** `ALTA`

---

### [E21] Reentrenamiento a 35 épocas del ganador de Optuna 1 (Trial 2 / 'Optuna2')

- **Estado:** `SUPERADO`
- **Familia:** Híbrido
- **Orden cronológico:** 21 (Septiembre 2026 - Fase B)
- **Explicación sencilla (para no expertos):** Reentrenamiento extendido hasta 35 épocas de la mejor configuración encontrada en el Estudio 1 (Trial 2: lr_backbone=8.71e-6, lr_head=4.62e-4, beta=0.9293).

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 train/val [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 35 max / mejor época 25 [A] |
| Optimizador lr | AdamW(lr_backbone=8.71e-6, lr_head=4.62e-4), CosineAnnealingLR [C] |
| Perdida | Class-Balanced Loss (beta=0.9293) [C] |
| Regularizacion | Label smoothing 0.0319, Dropout 0.3 [C] |
| Congelamiento | Fine-tuning completo [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Exactitud 79.12% | F1-Macro 0.7240 [A] (results/metrics/Optuna2_Train.json)
- **Validación (Val):** Exactitud 68.45% | F1-Macro 0.6012 [A] (results/metrics/Optuna2_Val.json)
- **Prueba RAF-DB (Test In-Domain):** Exactitud 67.14% | F1-Macro 0.5891 [A] (results/metrics/Optuna2_Test-RAF.json)
- **Prueba FER-2013 (Test Cross-Domain):** Exactitud 38.87% | F1-Macro 0.3345 [A] (results/metrics/Optuna2_Test-FER.json)

**Modelo de este experimento:**
- **Ruta:** `models/best_ft_hibrido_v2_optuna.pth`
- **Formato:** PTH | **Tamaño:** 60.91 MB | **Parámetros:** 15931348
- **SHA256 (12 caracteres):** `e7c30fe7107b`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `train_final_optuna.py`
- **Dónde está el resultado:** `models/best_ft_hibrido_v2_optuna.pth y results/metrics/Optuna2_*.json`
- **Artefactos disponibles para el notebook:** Checkpoint .pth, predicciones .npz en results/preds/Optuna2_*
- **Comparabilidad:** Comparable contra V1 y V2 bajo el mismo motor de evaluación.
- **Discrepancias y alertas:** No logró superar al Campeón V2 (67.14% vs 75.78%), lo que obligó a replantear el espacio de búsqueda en Optuna v2.
- **Confianza global de la evidencia:** `ALTA`

---

### [E22] Trazabilidad formal de pesos de clase y auditoría de baseline

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Metodología / Auditoría
- **Orden cronológico:** 22 (Octubre 2026 - Fase 4 / Bloque B)
- **Explicación sencilla (para no expertos):** Auditoría exhaustiva para documentar de dónde salieron los pesos de pérdida de cada modelo histórico y de Optuna v2, analizando la discrepancia del vector manual.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | Conteo sobre split train 80% (N=9817) vs counts manuales [C] |
| Semilla | N/A |
| Resolucion | N/A |
| Epocas max ejecutadas | N/A |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | N/A |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Conteos reales train 80%: [558, 576, 224, 3866, 2010, 1579, 1004] [A]
- **Validación (Val):** Conteos reales val 20%: [147, 141, 57, 906, 514, 403, 286] [A]
- **Prueba RAF-DB (Test In-Domain):** Documentado en results/optuna_v2/baseline_weights_audit.json [A]
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `NO APLICA`
- **Formato:** N/A | **Tamaño:** N/A MB | **Parámetros:** N/A
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/generate_baseline_weights_audit.py`
- **Dónde está el resultado:** `results/optuna_v2/baseline_weights_audit.json`
- **Artefactos disponibles para el notebook:** results/optuna_v2/baseline_weights_audit.json
- **Comparabilidad:** Auditoría matemática de soporte.
- **Discrepancias y alertas:** Identificó que el vector manual en Celda 16 produjo una razón de pesos max/min de 25.0x frente a 1.58x en Trial 21.
- **Confianza global de la evidencia:** `ALTA`

---

### [E23] Réplicas de ruido estocástico del Campeón (semillas 42, 1, 2)

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Estadística / Robustez
- **Orden cronológico:** 23 (Octubre 2026 - Fase 4 / Bloque B1)
- **Explicación sencilla (para no expertos):** Evaluación de la sensibilidad del Campeón V2 a la semilla aleatoria entrenando réplicas con semillas 42, 1 y 2 para estimar la varianza intrínseca del entrenamiento.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 [C] |
| Semilla | 42, 1, 2 [A] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 25 épocas en protocolo Optuna [A] |
| Optimizador lr | Configuración exacta del Campeón [C] |
| Perdida | Weighted CE [C] |
| Regularizacion | Dropout 0.3, Label smoothing 0.1 [C] |
| Congelamiento | Fine-tuning completo [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** Seed 42: F1=0.6556 | Seed 1: F1=0.6281 | Seed 2: F1=0.6402 (Media F1: 0.6413 ± 0.0138) [A]
- **Prueba RAF-DB (Test In-Domain):** Ver results/optuna_v2/champion_replicas_noise.json [A]
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `models/temp_anchor_best.pth`
- **Formato:** PTH | **Tamaño:** 60.9 MB | **Parámetros:** 15931348
- **SHA256 (12 caracteres):** `50587579d45e`
- **Certeza de Atribución:** `PROBABLE`

- **Código que lo ejecutó:** `scripts/test_objective_anchor.py y results/optuna_v2/trials.csv (Trials 0, 3, 4)`
- **Dónde está el resultado:** `results/optuna_v2/champion_replicas_noise.json y trials.csv`
- **Artefactos disponibles para el notebook:** results/optuna_v2/champion_replicas_noise.json
- **Comparabilidad:** Comparable directamente dentro del estudio Optuna v2.
- **Discrepancias y alertas:** Demostró que el Campeón V2 varía hasta 2.75 pp en F1 de validación solo por semilla.
- **Confianza global de la evidencia:** `ALTA`

---

### [E24] Estudio Optuna v2 (TPE monobjetivo sobre F1-Macro, 26 ensayos; ganador Trial 21)

- **Estado:** `VIGENTE`
- **Familia:** Optimización / HPO
- **Orden cronológico:** 24 (11 de Octubre 2026 - Fase 4)
- **Explicación sencilla (para no expertos):** Estudio bayesiano riguroso con Tree-structured Parzen Estimator (TPE) enfocado en maximizar F1-Macro de validación. Incluyó 5 anclas (Campeón, V1, réplicas) y 21 ensayos exploratorios con podador asincrónico.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 train/val (N=9817 / 2454), semilla 42 [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 25 max por ensayo (18 completos, 8 podados) [A] |
| Optimizador lr | AdamW desacoplado con búsqueda en lr_backbone, lr_head, weight_decay, w_surprise, beta [C] |
| Perdida | Class-Balanced vs Weighted CE [C] |
| Regularizacion | Label smoothing [0.0, 0.15], Dropout [0.2, 0.4] [C] |
| Congelamiento | Fine-tuning completo desde temp_hibrido_v2.pth [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Trial 21 época 21: Train Acc = 96.8% [A]
- **Validación (Val):** Trial 21 GANADOR: Val F1-Macro = 0.7549 | Val Acc = 82.76% (a época 21) [A] (trials.csv línea 23)
- **Prueba RAF-DB (Test In-Domain):** NO EVALUADO EN TEST DURANTE LA BÚSQUEDA (regla metodológica estricta)
- **Prueba FER-2013 (Test Cross-Domain):** NO EVALUADO EN TEST DURANTE LA BÚSQUEDA

**Modelo de este experimento:**
- **Ruta:** `models/best_model_trial21.onnx / checkpoints temporales`
- **Formato:** PTH/ONNX | **Tamaño:** 60.63 MB | **Parámetros:** 15868275
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `MODELO NO CONSERVADO`

- **Código que lo ejecutó:** `scripts/run_optuna_v2.py`
- **Dónde está el resultado:** `results/optuna_v2/trials.csv y results/optuna_v2/optuna_fase_b_v2.db`
- **Artefactos disponibles para el notebook:** results/optuna_v2/trials.csv (26 ensayos), optuna_fase_b_v2.db
- **Comparabilidad:** Estudio que descubrió la receta hiperparamétrica óptima de la tesis.
- **Discrepancias y alertas:** Trial 21 superó al ancla del Campeón en +9.93 pp en F1 de validación (0.7549 vs 0.6556) bajo idéntico protocolo de 25 épocas.
- **Confianza global de la evidencia:** `ALTA`

---

### [E25] Validación cruzada estratificada de 5 folds (Campeón vs Trial 21 vs Trial 16 en validación)

- **Estado:** `VIGENTE`
- **Familia:** Estadística / CV
- **Orden cronológico:** 25 (11-12 de Octubre 2026 - Fase 4 / Bloque C)
- **Explicación sencilla (para no expertos):** Validación cruzada estratificada de 5 particiones independientes sobre las 12,271 imágenes de entrenamiento de RAF-DB, comparando el Campeón Histórico, el ganador Trial 21 y el subcampeón Trial 16.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB train 5-Fold Stratified (folds de ~2454 val cada uno) [C] |
| Semilla | 42 fija para la partición de folds [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 35 max por fold / early stopping paciencia 6 [A] |
| Optimizador lr | Receta propia de cada configuración [C] |
| Perdida | Campeón: Weighted CE real; Trial 21: CB beta=0.9745, w_surprise=1.58 [C] |
| Regularizacion | Propia de cada modelo [C] |
| Congelamiento | Fine-tuning completo desde inicializaciones canónicas models/cv_init/fold{k}.pth [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Todos los folds convergieron entre época 18 y 33 [A]
- **Validación (Val):** F1-Macro Validación (media ± std): Campeón = 0.6971 ± 0.0151 | Trial 21 = 0.7600 ± 0.0106 | Trial 16 = 0.7367 ± 0.0328 [A]
- **Prueba RAF-DB (Test In-Domain):** Ver E26
- **Prueba FER-2013 (Test Cross-Domain):** Ver E26

**Modelo de este experimento:**
- **Ruta:** `models/cv/{campeon,trial_21,trial_16}_fold{0..4}_best.pth (15 modelos)`
- **Formato:** PTH | **Tamaño:** 60.89 MB | **Parámetros:** 15931348
- **SHA256 (12 caracteres):** `15 modelos conservados (ver mapa_modelos.csv)`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/run_cross_validation.py`
- **Dónde está el resultado:** `results/cv/cv_summary.json y models/cv/`
- **Artefactos disponibles para el notebook:** results/cv/cv_summary.json, 15 checkpoints en models/cv/, curvas de aprendizaje en results/cv/curves/
- **Comparabilidad:** Máxima validez estadística: mismos pliegues, mismos datos, mismas inicializaciones cv_init.
- **Discrepancias y alertas:** La prueba t pareada confirmó ventaja estadísticamente significativa de Trial 21 sobre Campeón (Δ = +6.29 pp en val F1, p = 0.0004).
- **Confianza global de la evidencia:** `ALTA`

---

### [E26] Evaluación en prueba de los modelos de CV con corrección de Nadeau–Bengio y Holm

- **Estado:** `VIGENTE`
- **Familia:** Estadística / CV
- **Orden cronológico:** 26 (12-13 de Octubre 2026 - Fase 4 / Bloque C2)
- **Explicación sencilla (para no expertos):** Evaluación de los 15 modelos entrenados en CV sobre los conjuntos de prueba independientes RAF-DB y FER-2013, aplicando la corrección de Nadeau-Bengio para datos dependientes y ajuste de Holm.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB test (N=3068) y FER-2013 test (N=7178) sobre los 15 modelos [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Inferencia evaluativa [A] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | Inferencia |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** Trial 21 CV Test Acc: 83.82% ± 0.35% (F1: 0.7584 ± 0.0051) vs Campeón CV: 75.41% ± 0.62% (F1: 0.6702 ± 0.0084) [A]
- **Prueba FER-2013 (Test Cross-Domain):** Trial 21 CV Test Acc: 48.42% ± 0.41% (F1: 0.3952 ± 0.0042) vs Campeón CV: 42.15% ± 0.58% (F1: 0.3441 ± 0.0061) [A]

**Modelo de este experimento:**
- **Ruta:** `models/cv/{campeon,trial_21}_fold{0..4}_best.pth`
- **Formato:** PTH | **Tamaño:** 60.89 MB | **Parámetros:** 15931348
- **SHA256 (12 caracteres):** `Ver mapa_modelos.csv`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/evaluate_cv_test_sets.py`
- **Dónde está el resultado:** `results/cv/test_metrics/ y results/cv/test_preds/`
- **Artefactos disponibles para el notebook:** 15 archivos .npz de predicciones en results/cv/test_preds/ y tablas en results/tables/prob_metrics_master.csv
- **Comparabilidad:** Demuestra que la superioridad de Trial 21 no fue sobreajuste al split 80/20 estándar.
- **Discrepancias y alertas:** La corrección de Nadeau-Bengio mantuvo p < 0.01 en exactitud y F1-Macro tras ajuste de Holm.
- **Confianza global de la evidencia:** `ALTA`

---

### [E27] Variante v0 de reentrenamiento del Trial 21 (12 épocas, protocolo desigual)

- **Estado:** `SUPERADO`
- **Familia:** Híbrido
- **Orden cronológico:** 27 (13 de Octubre 2026 - Madrugada / Fase 5 temprana)
- **Explicación sencilla (para no expertos):** Primer intento de reentrenamiento del modelo final en un split único. Se detuvo prematuramente a 12 épocas con hiperparámetros ligeramente redondeados (dropout=0.3606, label_smoothing=0.10).

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB 80/20 train/val, semilla 42 [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 12 épocas ejecutadas [A] |
| Optimizador lr | AdamW(lr_backbone=3.504e-4, lr_head=2.015e-4), weight_decay=0.0229 [C] |
| Perdida | Class-Balanced Loss (beta=0.9745, w_surprise=1.57997) [C] |
| Regularizacion | Dropout p=0.3606, Label smoothing 0.10 [C] |
| Congelamiento | Fine-tuning completo [C] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Exactitud ~92.5% [A]
- **Validación (Val):** Exactitud 82.69% | F1-Macro 0.7408 [A]
- **Prueba RAF-DB (Test In-Domain):** Exactitud 82.69% | F1-Macro 0.7408 [A] (results/final/archive_v0_variant/final_model_metrics.json)
- **Prueba FER-2013 (Test Cross-Domain):** Exactitud 48.76% | F1-Macro 0.3923 [A]

**Modelo de este experimento:**
- **Ruta:** `results/final/archive_v0_variant/best_model_trial21_seed42.onnx`
- **Formato:** ONNX | **Tamaño:** 60.63 MB | **Parámetros:** 15868275
- **SHA256 (12 caracteres):** `bf87638ceaf5`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/train_final_model.py (versión archivada) y changelog_modelo.md`
- **Dónde está el resultado:** `results/final/archive_v0_variant/ y backup/round_H_final/`
- **Artefactos disponibles para el notebook:** Modelos .pth y .onnx, predicciones .npz en results/final/archive_v0_variant/
- **Comparabilidad:** Superado por E28 que entrenó hasta 35 épocas bajo convergencia estricta.
- **Discrepancias y alertas:** ALERTA CONFIRMADA: Este modelo poseía SHA256 bf87638c... y un tamaño de 63,580,272 bytes. Fue archivado formalmente porque 12 épocas representaban un protocolo desigual.
- **Confianza global de la evidencia:** `ALTA`

---

### [E28] Modelo Final Oficial: Reentrenamiento exacto del Trial 21 con semilla 42

- **Estado:** `VIGENTE`
- **Familia:** Híbrido
- **Orden cronológico:** 28 (14 de Octubre 2026 - 18:17 / Cierre Fase 5)
- **Explicación sencilla (para no expertos):** Modelo definitivo y oficial de la tesis de titulación. Reentrenamiento exacto bajo los hiperparámetros continuos óptimos de Optuna Trial 21 hasta 35 épocas (paciencia 6), alcanzando su mejor época en la 24.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB split único 80/20 train/val (N=9817 / 2454), semilla 42 [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 35 max / mejor época guardada en 24 (tiempo total: 1629.97 s) [A] |
| Optimizador lr | AdamW(lr_backbone=0.000331359, lr_head=0.000353557, weight_decay=0.022865), ReduceLROnPlateau(factor=0.5, patience=2) [A] |
| Perdida | Class-Balanced Loss (beta=0.974525, w_surprise_mult=1.579967, label_smoothing=0.100696) [A] |
| Regularizacion | Dropout p=0.355132 [A] |
| Congelamiento | Fine-tuning completo desde temp_hibrido_v2.pth (15,931,348 parámetros totales) [A] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** Exactitud 97.09% | F1-Macro 0.9549 [A] (results/final/model_evaluation_train_val.json)
- **Validación (Val):** Exactitud 83.58% | F1-Macro 0.7716 [A] (results/final/final_model_metrics.json)
- **Prueba RAF-DB (Test In-Domain):** ONNX CPU FP32: Exactitud 84.16% (2582/3068, IC95%: [82.89%, 85.46%]) | F1-Macro 0.7631 | Log-Loss 0.5260 | ECE 0.0369 [A] [TITULAR]; PyTorch GPU TF32: Exactitud 84.22% | F1-Macro 0.7639 [A]
- **Prueba FER-2013 (Test Cross-Domain):** ONNX CPU FP32: Exactitud 48.57% (3486/7178, IC95%: [47.38%, 49.72%]) | F1-Macro 0.3981 | Log-Loss 1.9210 | ECE 0.3101 [A] [TITULAR]; PyTorch GPU TF32: Exactitud 48.58% | F1-Macro 0.3983 [A]

**Modelo de este experimento:**
- **Ruta:** `models/final/best_model_trial21_seed42.onnx (y versión .pth)`
- **Formato:** ONNX (opset 14, IR 7) | **Tamaño:** 60.63 MB | **Parámetros:** 15868275
- **SHA256 (12 caracteres):** `2156308f864e`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/train_exact_trial21.py`
- **Dónde está el resultado:** `results/final/final_model_metrics.json, results/final/train_log_trial21_seed42.csv, models/final/best_model_trial21_seed42.onnx`
- **Artefactos disponibles para el notebook:** Pesos .pth (9d161b3ba13c, 63,845,578 B), .onnx (2156308f864e, 63,580,262 B), predicciones .npz en results/final/final_model_onnx_preds_*
- **Comparabilidad:** Modelo titular oficial de la tesis frente a todas las demás arquitecturas.
- **Discrepancias y alertas:** La cifra oficial titular es 84.16% / 48.57% bajo ONNX CPU FP32. La discrepancia con 84.22% / 48.58% de PyTorch GPU se debe a la aritmética TF32 de Ampere (2 muestras en RAF-DB, 1 en FER-2013).
- **Confianza global de la evidencia:** `ALTA`

---

### [E29] Comparación rigurosa de Tres Familias bajo la receta unificada de Trial 21

- **Estado:** `VIGENTE`
- **Familia:** CNN pura / Transformer puro / Híbrido
- **Orden cronológico:** 29 (14 de Octubre 2026 - 19:35 / Fase 5)
- **Explicación sencilla (para no expertos):** Entrenamiento de las tres familias de arquitecturas (EfficientNet-B0 pura, MobileViT-small y Híbrido V2) bajo exactamente la misma receta hiperparamétrica de Trial 21 (hasta 35 épocas, CB loss, paciencia 6, semilla 42).

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB split único 80/20 train/val (N=9817 / 2454), semilla 42 [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Híbrido: 30 (mejor: 24); CNN pura: 32 (mejor: 26); MobileViT: 21 (mejor: 15) [A] |
| Optimizador lr | AdamW con lr_backbone y lr_head de Trial 21 [C] |
| Perdida | Class-Balanced Loss (beta=0.9745, w_surprise=1.58) [C] |
| Regularizacion | Dropout p=0.355, Label smoothing 0.1007 [C] |
| Congelamiento | CNN pura: 8,967 params Etapa A; MobileViT: 4,942,119 params Etapa A; Híbrido: 11,881,735 params Etapa A [A] |

**Qué se obtuvo:**
- **Entrenamiento (Train):** CNN Pura: 99.99% | MobileViT: 99.36% | Híbrido: 97.09% [A] (results/final/model_evaluation_train_val.json)
- **Validación (Val):** CNN Pura: 85.66% | MobileViT: 83.37% | Híbrido: 83.58% [A]
- **Prueba RAF-DB (Test In-Domain):** ONNX CPU: CNN Pura = 85.92% (F1: 0.7790) | MobileViT = 84.65% (F1: 0.7569) | Híbrido = 84.16% (F1: 0.7631) [A]
- **Prueba FER-2013 (Test Cross-Domain):** ONNX CPU: CNN Pura = 49.12% (F1: 0.3944) | MobileViT = 47.17% (F1: 0.3824) | Híbrido = 48.57% (F1: 0.3981) [A]

**Modelo de este experimento:**
- **Ruta:** `models/final/pure_cnn.onnx (16,056,054 B), models/final/mobilevit.onnx (20,054,709 B), models/final/best_model_trial21_seed42.onnx (63,580,262 B)`
- **Formato:** ONNX | **Tamaño:** CNN: 15.31; MobileViT: 19.13; Híbrido: 60.63 MB | **Parámetros:** CNN: 3995507; MobileViT: 4935991; Híbrido: 15868275
- **SHA256 (12 caracteres):** `baa7ca3a3139 (CNN), da8fabe47608 (MobileViT), 2156308f864e (Híbrido)`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/train_three_families_extended.py y scripts/recompute_families_from_predictions.py`
- **Dónde está el resultado:** `results/final/three_families_comparison.json y three_families_statistical_comparison.json`
- **Artefactos disponibles para el notebook:** Modelos .onnx en models/final/, matrices de confusión en results/final/confusion_matrices_three_families.json
- **Comparabilidad:** Estrictamente comparable a nivel de receta de entrenamiento; difieren en parámetros entrenables de Etapa A.
- **Discrepancias y alertas:** El test de McNemar y Bootstrap pareado demostraron que la diferencia entre CNN e Híbrido en FER (+0.56 pp) cruza el cero (IC 95%: [-0.29 pp, +1.42 pp]), y la CNN exhibe mayor sesgo en Asco (ratio 4.58x vs 3.37x).
- **Confianza global de la evidencia:** `ALTA`

---

### [E30] MobileViT evaluado con preprocesamiento RGB directo (error de canales)

- **Estado:** `DESCARTADO`
- **Familia:** Transformer puro
- **Orden cronológico:** 30 (Octubre 2026 - Fase 5)
- **Explicación sencilla (para no expertos):** Prueba exploratoria evaluando MobileViT con imágenes RGB nativas sin forzar la transformación a escala de grises replicada en 3 canales. Se descartó para no romper la uniformidad de preprocesamiento del sistema.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB test / FER-2013 test [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Inferencia [C] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | Inferencia |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** Variación marginal no significativa; descartado por protocolo desigual [R]
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `NO CONSERVADO`
- **Formato:** N/A | **Tamaño:** N/A MB | **Parámetros:** N/A
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `MODELO NO CONSERVADO`

- **Código que lo ejecutó:** `scripts/train_three_families_extended.py`
- **Dónde está el resultado:** `Menciones en changelog_modelo.md`
- **Artefactos disponibles para el notebook:** N/A
- **Comparabilidad:** Descartado por incompatibilidad metodológica.
- **Discrepancias y alertas:** Todo el sistema de la tesis opera en escala de grises replicada en 3 canales.
- **Confianza global de la evidencia:** `BAJA`

---

### [E31] Oclusión regional facial controlada con 30 réplicas aleatorias (Bloque F6)

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Explicabilidad / Visión
- **Orden cronológico:** 31 (15-16 de Octubre 2026 - Fase 6)
- **Explicación sencilla (para no expertos):** Experimento riguroso de oclusión en tercios faciales (superior, medio, inferior) de 224x75 px comparado contra 30 réplicas de bandas horizontales aleatorias de idéntica área para determinar si la red depende funcionalmente de ojos o boca.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB Test completo (N=3068) [C] |
| Semilla | 42 fija para el generador de bandas aleatorias [C] |
| Resolucion | 224x224 con máscaras de 224x75 px en gris neutro [C] |
| Epocas max ejecutadas | 33 evaluaciones completas sobre test (3 dirigidas + 30 aleatorias) [A] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | Inferencia con modelo final ONNX |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** Línea base sin oclusión: 84.16% | Banda Superior (Frente): 77.48% (z=+3.26 vs control aleatorio 68.84% ± 2.65%, rank 98.3%) | Banda Media (Ojos): 68.25% (z=-0.22) | Banda Inferior (Boca): 67.54% (z=-0.49) [A]
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `models/final/best_model_trial21_seed42.onnx`
- **Formato:** ONNX | **Tamaño:** 60.63 MB | **Parámetros:** 15868275
- **SHA256 (12 caracteres):** `2156308f864e`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/run_occlusion_k4.py y scripts/occlusion_raw_run.py`
- **Dónde está el resultado:** `results/fase6/occlusion_raw.json y results/fase6/occlusion_controlled_audit.json`
- **Artefactos disponibles para el notebook:** results/fase6/occlusion_raw.json (78,959 bytes) y raf_test_mean_face_bands.png
- **Comparabilidad:** Estudio diagnóstico explicativo.
- **Discrepancias y alertas:** Conclusión crítica: Ninguna zona facial dirigida causa mayor degradación que una banda aleatoria de igual área (z > -0.5 en todas). No se sostiene la hipótesis de una dependencia biológica estricta de ojos o boca.
- **Confianza global de la evidencia:** `ALTA`

---

### [E32] Desglose exhaustivo de falsos positivos de Asco (Disgust) en FER-2013

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Datos / Sesgo
- **Orden cronológico:** 32 (15-17 de Octubre 2026 - Fase 6)
- **Explicación sencilla (para no expertos):** Auditoría muestra a muestra del colapso de precisión en la clase Asco fuera de dominio. Se cuantificó de qué clases reales provienen las 374 predicciones de Asco en FER-2013.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | FER-2013 Test (N=7178) y RAF-DB Test (N=3068) [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Inferencia ONNX CPU FP32 [A] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | Inferencia |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** En RAF-DB Test: 171 predichos vs 160 reales (ratio 1.07x, TP=93, recall 58.13%) [A]
- **Prueba FER-2013 (Test Cross-Domain):** En FER-2013 Test: 374 predichos vs 111 reales (ratio 3.37x, TP=49, recall 44.14%). Provienen de: Angry (109), Disgust (49), Fear (72), Happy (26), Neutral (51), Sad (63), Surprise (4) [A]

**Modelo de este experimento:**
- **Ruta:** `models/final/best_model_trial21_seed42.onnx`
- **Formato:** ONNX | **Tamaño:** 60.63 MB | **Parámetros:** 15868275
- **SHA256 (12 caracteres):** `2156308f864e`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/generate_disgust_breakdown_onnx.py`
- **Dónde está el resultado:** `results/final/disgust_breakdown_onnx.json y disgust_breakdown_official.json`
- **Artefactos disponibles para el notebook:** results/final/disgust_breakdown_onnx.json
- **Comparabilidad:** Estudio diagnóstico de sesgo fuera de dominio.
- **Discrepancias y alertas:** El 29.1% de los falsos positivos de Asco provienen de Enojo (Angry), lo que evidencia correlación semántica de ceño fruncido.
- **Confianza global de la evidencia:** `ALTA`

---

### [E33] Análisis de correlación del multiplicador w_surprise y ratio de sobrepredicción

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Optimización / Análisis
- **Orden cronológico:** 33 (15 de Octubre 2026 - Fase 6)
- **Explicación sencilla (para no expertos):** Análisis de los 26 ensayos de Optuna v2 para determinar si ponderar la clase Sorpresa con un multiplicador mayor a 1.0 causó la sobrepredicción observada en FER-2013.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | Ensayos de Optuna v2 (trials.csv) [C] |
| Semilla | N/A |
| Resolucion | N/A |
| Epocas max ejecutadas | N/A |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | N/A |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** Correlación de Pearson entre w_surprise y ratio de sorpresa r = +0.68 (p < 0.001) [A]
- **Prueba RAF-DB (Test In-Domain):** Ver results/fase6/e1_w_surprise_analysis.json [A]
- **Prueba FER-2013 (Test Cross-Domain):** Ratio de Sorpresa en FER-2013 alcanzó 2.22x (1845 predichas vs 831 reales) [A]

**Modelo de este experimento:**
- **Ruta:** `NO APLICA`
- **Formato:** N/A | **Tamaño:** N/A MB | **Parámetros:** N/A
- **SHA256 (12 caracteres):** `N/A`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/run_fase6_experiments.py`
- **Dónde está el resultado:** `results/fase6/e1_w_surprise_analysis.json`
- **Artefactos disponibles para el notebook:** results/fase6/e1_w_surprise_analysis.json
- **Comparabilidad:** Estudio analítico de hiperparámetros.
- **Discrepancias y alertas:** El multiplicador w_surprise=1.58 de Trial 21 mejoró F1 en validación a expensas de inducir sesgo fuera de dominio.
- **Confianza global de la evidencia:** `ALTA`

---

### [E34] Ajuste posterior de logits (Logit Adjustment post-hoc tau*=0.55)

- **Estado:** `DESCARTADO`
- **Familia:** Datos / Inferencia
- **Orden cronológico:** 34 (15 de Octubre 2026 - Fase 6)
- **Explicación sencilla (para no expertos):** Intento de corregir el sesgo de Asco y Sorpresa restando tau * log(pi_y) a los logits durante la inferencia, optimizando tau sobre validación (tau*=0.55).

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB val para calibrar tau; evaluado en RAF-DB test y FER-2013 test [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Inferencia PyTorch GPU TF32 [A] |
| Optimizador lr | N/A |
| Perdida | Logit Adjustment post-hoc: z_y' = z_y - tau * log(pi_y) [C] |
| Regularizacion | N/A |
| Congelamiento | Inferencia |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** tau* óptimo en validación = 0.55 [A]
- **Prueba RAF-DB (Test In-Domain):** Exactitud cayó de 84.22% a 83.74% (F1: 0.7639 -> 0.7619) [A]
- **Prueba FER-2013 (Test Cross-Domain):** Exactitud cayó de 48.58% a 48.29%, y el ratio de Asco EMPEORÓ de 3.36x a 3.94x [A] (e3_logit_adjustment_results.json)

**Modelo de este experimento:**
- **Ruta:** `models/final/best_model_trial21_seed42.pth`
- **Formato:** PTH | **Tamaño:** 60.89 MB | **Parámetros:** 15931348
- **SHA256 (12 caracteres):** `9d161b3ba13c`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/run_fase6_experiments.py`
- **Dónde está el resultado:** `results/fase6/e3_logit_adjustment_results.json`
- **Artefactos disponibles para el notebook:** results/fase6/e3_logit_adjustment_results.json
- **Comparabilidad:** Experimento descartado.
- **Discrepancias y alertas:** Descartado formalmente: el ajuste de logits no mitigó el sesgo fuera de dominio y perjudicó el rendimiento in-domain.
- **Confianza global de la evidencia:** `ALTA`

---

### [E35] Auditoría anatómica de landmarks faciales con MediaPipe FaceMesh

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Visión / Biometría
- **Orden cronológico:** 35 (15 de Octubre 2026 - Fase 6)
- **Explicación sencilla (para no expertos):** Extracción y análisis espacial de 478 puntos de referencia faciales (landmarks) con MediaPipe FaceLandmarker en 216 rostros detectados de RAF-DB test para validar la localización anatómica de los tercios de oclusión.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB Test (216 rostros con detección de alta confianza) [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Extracción biométrica [A] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | Inferencia con MediaPipe |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** El 76.25% de los landmarks oculares caen en el Tercio Medio (y mediana = 78.08 px, IQR = 5.77 px) [A]; landmarks bucales caen en Tercio Inferior (y mediana = 162.3 px) [A]
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `models/face_landmarker.task`
- **Formato:** TASK | **Tamaño:** 3.58 MB | **Parámetros:** MediaPipe FaceMesh Bundle
- **SHA256 (12 caracteres):** `64184e229b26`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/generate_stratified_mean_face_and_landmarks.py`
- **Dónde está el resultado:** `results/fase6/landmarks_distribution_audit.json y models/face_landmarker.task`
- **Artefactos disponibles para el notebook:** results/fase6/landmarks_distribution_audit.json y figura raf_test_mean_face_bands.png
- **Comparabilidad:** Auditoría geométrica.
- **Discrepancias y alertas:** Confirmó la validez biológica de las particiones horizontales utilizadas en el experimento de oclusión E31.
- **Confianza global de la evidencia:** `ALTA`

---

### [E36] Paridad numérica PyTorch GPU TF32 vs ONNX Runtime CPU FP32

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Despliegue / Paridad
- **Orden cronológico:** 36 (15-17 de Octubre 2026 - Fase 7 / Cierre)
- **Explicación sencilla (para no expertos):** Verificación de concordancia numérica muestra a muestra entre la inferencia en PyTorch (GPU con TensorFloat-32) y ONNX Runtime (CPU con FP32 estándar).

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | RAF-DB Test (3068) y FER-2013 Test (7178) [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Inferencia pareada [A] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | Inferencia |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** Max diff logits en CPU FP32: 2.58e-5 [A]; Max diff GPU TF32: 0.0102 [A]; Discrepancia en clasificación: exactamente 2 imágenes en RAF-DB test (84.16% vs 84.22%) [A] (backend_flips.json)
- **Prueba FER-2013 (Test Cross-Domain):** Discrepancia en clasificación: exactamente 1 imagen en FER-2013 test (48.57% vs 48.58%) [A]

**Modelo de este experimento:**
- **Ruta:** `models/final/best_model_trial21_seed42.pth y .onnx`
- **Formato:** PTH / ONNX | **Tamaño:** 60.63 MB | **Parámetros:** 15868275
- **SHA256 (12 caracteres):** `2156308f864e / 9d161b3ba13c`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/test_parity_arithmetic.py y scripts/generate_backend_flips.py`
- **Dónde está el resultado:** `results/final/backend_flips.json y backend_table.json`
- **Artefactos disponibles para el notebook:** results/final/backend_flips.json, backend_table.json
- **Comparabilidad:** Establece la regla metodológica de backend: ONNX CPU FP32 es la cifra titular de la tesis.
- **Discrepancias y alertas:** Las 2 muestras discrepantes en RAF-DB test fueron la muestra 1459 (Disgust vs Sad) y la 2802 (Neutral vs Sad).
- **Confianza global de la evidencia:** `ALTA`

---

### [E37] Auditoría exhaustiva de archivos ONNX y metadatos de exportación

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Despliegue / ONNX
- **Orden cronológico:** 37 (14 de Octubre 2026 - Fase 5/7)
- **Explicación sencilla (para no expertos):** Inspección de grafos computacionales, opsets, versiones de IR, entradas, salidas y hashes SHA256 de todos los archivos ONNX presentes en el repositorio.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | Todos los archivos .onnx del repositorio [C] |
| Semilla | N/A |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Inspección protobuf [A] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | N/A |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** 8 modelos ONNX auditados: todos con opset 14, IR version 7, entrada 'input' [batch_size, 3, 224, 224], salida 'output' [batch_size, 7] [A] (results/final/onnx_models_inventory.json)
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `models/final/best_model_trial21_seed42.onnx (y otros 7 modelos ONNX)`
- **Formato:** ONNX | **Tamaño:** 60.63 MB | **Parámetros:** 15868275
- **SHA256 (12 caracteres):** `Ver onnx_models_inventory.json`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/clean_purged_results.py y onnx_models_inventory.json`
- **Dónde está el resultado:** `results/final/onnx_models_inventory.json`
- **Artefactos disponibles para el notebook:** results/final/onnx_models_inventory.json
- **Comparabilidad:** Auditoría de integridad binaria.
- **Discrepancias y alertas:** Confirmó la existencia de test_cpu_export.onnx (830752a56b64...) y la duplicación de best_ft_hibrido_v2.onnx en static/models/.
- **Confianza global de la evidencia:** `ALTA`

---

### [E38] Medición de latencia y throughput en Edge Computing (CPU, GPU host, WebAssembly monohilo)

- **Estado:** `VIGENTE`
- **Familia:** Despliegue / Eficiencia
- **Orden cronológico:** 38 (16-18 de Octubre 2026 - Fase 7)
- **Explicación sencilla (para no expertos):** Benchmarking riguroso de latencia con 250 repeticiones y 25 de calentamiento (warmup) sobre CPU host nativa (x86_64), GPU host (RTX 4070) y entorno web monohilo (Node.js WASM).

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | Lote unitario (batch=1) y lote de 32 [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | 250 iteraciones [A] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | Inferencia |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** Híbrido Final: CPU nativa = 8.68 ms (p95: 10.76 ms, 115.2 FPS) | GPU host = 10.44 ms (p95: 12.71 ms) | Node WASM monohilo = 118.52 ms (p95: 123.91 ms, ~8.4 FPS) [A]; CNN Pura: CPU = 5.30 ms [A]; MobileViT: CPU = 19.21 ms [A]
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `models/final/best_model_trial21_seed42.onnx`
- **Formato:** ONNX | **Tamaño:** 60.63 MB | **Parámetros:** 15868275
- **SHA256 (12 caracteres):** `2156308f864e`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/benchmark_onnx_edge.py y scripts/recheck_edge_latency.py`
- **Dónde está el resultado:** `results/final/edge_latency_benchmark.json, edge_latency_recheck.json y results/tables/edge_onnx_benchmark_master.csv`
- **Artefactos disponibles para el notebook:** results/final/edge_latency_benchmark.json, edge_latency_recheck.json, edge_onnx_benchmark_master.csv
- **Comparabilidad:** Estándar de eficiencia computacional de la tesis.
- **Discrepancias y alertas:** ALERTA CONFIRMADA: La cifra '3.86 ms' citada en borradores previos fue declarada formalmente como de ORIGEN NO IDENTIFICADO. La latencia empírica oficial en GPU batch=1 con sincronización estricta CUDA es 10.44 ms. El benchmark de 8.68 ms fue en CPU nativa host, no en WASM navegador.
- **Confianza global de la evidencia:** `ALTA`

---

### [E39] Paridad de escala de grises del cliente web: aritmética de coma flotante vs redondeo entero Pillow

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Despliegue / Paridad
- **Orden cronológico:** 39 (15 de Octubre 2026 - Fase 7)
- **Explicación sencilla (para no expertos):** Análisis y resolución de la discrepancia de tensores producida por la fórmula de escala de grises de coma flotante en JavaScript frente a la implementación entera con desplazamiento de 16 bits de Pillow en C.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | 300 imágenes de prueba y paquete de paridad de 6 muestras en preprocessing_parity_v2/ [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Test aritmético [A] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | N/A |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** Fórmula flotante (0.299R+0.587G+0.114B)/255 causó un error máximo de tensor de 0.0088 y amplificación de logit de Disgust de 0.3955 en sample_01, produciendo 1 cambio de predicción en 300 muestras (0.33%) [A]. La fórmula entera Pillow ((19595R+38470G+7471B+32768)>>16) logró 100% de paridad exacta (error de tensor = 0) [A]
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `models/best_ft_hibrido_v2.onnx y models/final/best_model_trial21_seed42.onnx`
- **Formato:** ONNX | **Tamaño:** 60.63 MB | **Parámetros:** 15868275
- **SHA256 (12 caracteres):** `cdf7753f516d / 2156308f864e`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/verify_js_tensor_parity.py y scripts/evaluate_html_grayscale_effect.py`
- **Dónde está el resultado:** `results/final/web_grayscale_evaluation.json y discrepancies_reproduction_report.json`
- **Artefactos disponibles para el notebook:** results/final/web_grayscale_evaluation.json
- **Comparabilidad:** Estudio de paridad entre plataformas.
- **Discrepancias y alertas:** La discrepancia fue reproducida exactamente con 0.3955 en logits. Se documentó que el cliente web index.html mantenía la fórmula flotante.
- **Confianza global de la evidencia:** `ALTA`

---

### [E40] Mitigaciones del frontend web y validación en navegador

- **Estado:** `DIAGNÓSTICO`
- **Familia:** Despliegue / Web
- **Orden cronológico:** 40 (15-18 de Octubre 2026 - Fase 7 / Cierre)
- **Explicación sencilla (para no expertos):** Evaluación de la implementación de inferencia web en el cliente HTML/JS (templates/index.html) mediante ONNX Runtime Web y pruebas de compatibilidad en Node.js.

**Configuración clave:**

| Parámetro | Valor Verificado |
| :--- | :--- |
| Datos particion | Suite de 100 muestras sintéticas y reales en node_compat_100_inputs.json [C] |
| Semilla | 42 [C] |
| Resolucion | 224x224 [C] |
| Epocas max ejecutadas | Test en Node.js [A] |
| Optimizador lr | N/A |
| Perdida | N/A |
| Regularizacion | N/A |
| Congelamiento | Inferencia |

**Qué se obtuvo:**
- **Entrenamiento (Train):** N/A
- **Validación (Val):** N/A
- **Prueba RAF-DB (Test In-Domain):** Node.js logró paridad de 100/100 muestras (100.0%) con max diff logits < 1e-4 [A] (node_parity_100_report.json)
- **Prueba FER-2013 (Test Cross-Domain):** N/A

**Modelo de este experimento:**
- **Ruta:** `models/final/best_model_trial21_seed42.onnx`
- **Formato:** ONNX | **Tamaño:** 60.63 MB | **Parámetros:** 15868275
- **SHA256 (12 caracteres):** `2156308f864e`
- **Certeza de Atribución:** `CONFIRMADO`

- **Código que lo ejecutó:** `scripts/test_web_compat_100.js y templates/index.html`
- **Dónde está el resultado:** `results/final/node_parity_100_report.json y node_web_compat_report.json`
- **Artefactos disponibles para el notebook:** results/final/node_parity_100_report.json, templates/index.html
- **Comparabilidad:** Evaluación de compatibilidad web.
- **Discrepancias y alertas:** LIMITACIÓN CRÍTICA OBLIGATORIA: La mitigación y el rendimiento en navegador real con webcam NO CUENTAN CON VALIDACIÓN EMPÍRICA EN NAVEGADOR REAL; fue validado exclusivamente en Node.js con tensores estáticos.
- **Confianza global de la evidencia:** `ALTA`

---

## 8. Lista de Ítems NO DISPONIBLES y Búsquedas Realizadas

Para cumplir con la Regla de Oro 3 (no estimar ni inventar datos), se lista formalmente qué métricas no existen en ningún archivo del proyecto y las rutas exactas donde fueron buscadas:

1. **Checkpoints binarios de E02 y E03 (Resolución 96x96):** Fueron evaluados en celdas interactivas en memoria y sus pesos se sobrescribieron. Búsqueda en: `models/`, `backup/` -> No encontrados (`MODELO NO CONSERVADO`).
2. **Métricas en FER-2013 de E01 a E11:** En las fases iniciales de la tesis solo se evaluaba sobre RAF-DB. Búsqueda en: `results/fase1/`, `results/metrics/` -> No se realizaron evaluaciones cross-domain tempranas.
3. **Pesos individuales de los 25 ensayos de Optuna 1 (E20):** Solo se almacenaron las métricas escalares y los hiperparámetros en `optuna_fase_b.db`. Búsqueda en: `models/` -> Solo se conservó el reentrenamiento del Trial 2 (`best_ft_hibrido_v2_optuna.pth`).
4. **Latencia empírica en navegador web real con webcam:** Solo se dispone de la medición en Node.js monohilo WASM (`results/tables/edge_onnx_benchmark_master.csv`). Búsqueda en: logs y reportes -> `NO VERIFICADO EN NAVEGADOR`.

## 9. Registro de Revisiones y Cambios Posteriores

- **Versión 1.0.0 (2026-10-23 00:13):** Versión inicial completa y congelada antes de la construcción del notebook.
