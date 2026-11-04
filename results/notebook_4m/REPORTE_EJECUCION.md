# Reporte de ejecución · notebooks/Tesis_4_modelos_consolidado.ipynb

- Fecha: 2026-11-03 23:22  
- Commit: `b3cc977c50cc47eb57ab8ef0d13f79d176f495f2`  
- Equipo: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel, 20 núcleos lógicos, 15.6 GB RAM, GPU: NVIDIA GeForce RTX 4070 Laptop GPU  
- Versiones: python 3.12.10, torch 2.5.1+cu121, torchvision 0.20.1+cu121, transformers 5.12.0, onnxruntime 1.27.0, scikit-learn 1.9.0, optuna 5.0.0, fvcore 0.1.5.post20221221  
- RETRAIN = False; celdas de código: 73; contador de ejecución del kernel al final: 74; tiempo total: 30.3 min  
- Pico de RAM registrado (RSS): 2041 MB  

## Verificación

OK = 45 · FALLA = 1 · INFO = 7

| modelo | verificación | recalculado | referencia | diferencia | tolerancia | estado | fuente |
|---|---|---|---|---|---|---|---|
| M1 | Exactitud RAF-DB test | 85.9192 % (2636/3068) | 85.9192 % (2636/3068) | +0 img (+0.0000 pp) | ≤ 1 imagen | OK | results/final/three_families_statistical_comparison.json |
| M1 | F1-macro RAF-DB test | 0.779012 | 0.779000 | +0.000012 | ≤ 0.001 | OK | results/final/three_families_statistical_comparison.json |
| M1 | Exactitud FER-2013 test | 49.1223 % (3526/7178) | 49.1223 % (3526/7178) | +0 img (+0.0000 pp) | ≤ 1 imagen | OK | results/final/three_families_statistical_comparison.json |
| M1 | Exactitud val [0.8, 0.2] (N=2454) | 85.6561 % (2102/2454) | 85.6561 % (2102/2454) | +0 img (+0.0000 pp) | ≤ 1 imagen | OK | results/final/model_evaluation_train_val.json |
| M1 | Logits ONNX RAF-DB test vs registrados | max\|Δlogit\| = 0.00e+00 | results/final/logits/purecnn_raf_logits.npy | 0 predicciones distintas | ≤ 1 imagen | OK | results/final/logits/purecnn_raf_logits.npy |
| M1 | Logits ONNX FER-2013 test vs registrados | max\|Δlogit\| = 0.00e+00 | results/final/logits/purecnn_fer_logits.npy | 0 predicciones distintas | ≤ 1 imagen | OK | results/final/logits/purecnn_fer_logits.npy |
| M2 | Exactitud RAF-DB test | 84.6480 % (2597/3068) | 84.6480 % (2597/3068) | +0 img (+0.0000 pp) | ≤ 1 imagen | OK | results/final/three_families_statistical_comparison.json |
| M2 | F1-macro RAF-DB test | 0.756896 | 0.756900 | -0.000004 | ≤ 0.001 | OK | results/final/three_families_statistical_comparison.json |
| M2 | Exactitud FER-2013 test | 47.1719 % (3386/7178) | 47.1719 % (3386/7178) | +0 img (+0.0000 pp) | ≤ 1 imagen | OK | results/final/three_families_statistical_comparison.json |
| M2 | Exactitud val [0.8, 0.2] (N=2454) | 83.3741 % (2046/2454) | 83.3741 % (2046/2454) | +0 img (+0.0000 pp) | ≤ 1 imagen | OK | results/final/model_evaluation_train_val.json |
| M2 | Logits ONNX RAF-DB test vs registrados | max\|Δlogit\| = 0.00e+00 | results/final/logits/mobilevit_raf_logits.npy | 0 predicciones distintas | ≤ 1 imagen | OK | results/final/logits/mobilevit_raf_logits.npy |
| M2 | Logits ONNX FER-2013 test vs registrados | max\|Δlogit\| = 0.00e+00 | results/final/logits/mobilevit_fer_logits.npy | 0 predicciones distintas | ≤ 1 imagen | OK | results/final/logits/mobilevit_fer_logits.npy |
| M2 | Exactitud RAF test registrada por el script de entrenamiento | 84.65 % (2597) | 84.68 % (2598) | -1 img | — | INFO | results/final/three_families_comparison.json |
| M3 | Exactitud RAF-DB test | 75.7823 % (2325/3068) | 75.7823 % (2325/3068) | +0 img (+0.0000 pp) | ≤ 1 imagen | OK | results/metrics/V2_Test-RAF.json |
| M3 | F1-macro RAF-DB test | 0.673355 | 0.673409 | -0.000054 | ≤ 0.001 | OK | results/metrics/V2_Test-RAF.json |
| M3 | ROC-AUC macro RAF-DB test | 0.904494 | 0.904496 | -0.000002 | ≤ 0.001 | OK | results/metrics/V2_Test-RAF.json |
| M3 | Exactitud FER-2013 test | 42.3516 % (3040/7178) | 42.3516 % (3040/7178) | +0 img (+0.0000 pp) | ≤ 1 imagen | OK | results/metrics/V2_Test-FER.json |
| M3 | Exactitud RAF-DB val (partición de M3) | 76.2021 % (1870/2454) | 76.2429 % (1871/2454) | -1 img (-0.0407 pp) | ≤ 1 imagen | OK | results/metrics/V2_Val.json |
| M3 | Bloque 11: ECE original en val | 0.091482 | 0.091500 | -0.000018 | ≤ 0.001 | OK | salida de la celda 19 del cuaderno de Fase 2 |
| M3 | Bloque 11: temperatura óptima (LBFGS) | 1.118173 | 1.118200 | -0.000027 | ≤ 0.005 | OK | salida de la celda 19 del cuaderno de Fase 2 |
| M3 | Origen de 75,78 % frente a 75,75 % (RAF test) | ONNX CPU: 2325/3068 (75.78 %); PyTorch GPU (V2_Test-RAF.npz): 2325/3068 | cv_test_summary.json (PyTorch GPU, evaluate_cv_test_sets.py): 2324/3068 (75.75 %) | ONNX − cv_summary = +1 img; ONNX − V2 = +0 img | — | INFO | results/metrics/V2_Test-RAF.json; results/cv/test_metrics/cv_test_summary.json |
| M4 | Exactitud RAF-DB test | 84.1591 % (2582/3068) | 84.1591 % (2582/3068) | +0 img (+0.0000 pp) | ≤ 1 imagen | OK | results/final/final_model_onnx_preds_raf.npz |
| M4 | F1-macro RAF-DB test | 0.763079 | 0.763079 | +0.000000 | ≤ 0.001 | OK | results/final/final_model_onnx_preds_raf.npz |
| M4 | Exactitud balanceada RAF-DB test | 0.764039 | 0.764039 | +0.000000 | ≤ 0.001 | OK | results/final/final_model_onnx_preds_raf.npz |
| M4 | ROC-AUC macro RAF-DB test | 0.955950 | 0.955950 | +0.000000 | ≤ 0.001 | OK | results/final/final_model_onnx_preds_raf.npz |
| M4 | Exactitud FER-2013 test | 48.5651 % (3486/7178) | 48.5651 % (3486/7178) | +0 img (+0.0000 pp) | ≤ 1 imagen | OK | results/final/final_model_onnx_preds_fer.npz |
| M4 | Exactitud RAF-DB test vs three_families_statistical_comparison | 84.1591 % (2582/3068) | 84.1591 % (2582/3068) | +0 img (+0.0000 pp) | ≤ 1 imagen | OK | results/final/three_families_statistical_comparison.json |
| M4 | Exactitud val [0.8, 0.2] (N=2454) | 83.5778 % (2051/2454) | 83.5778 % (2051/2454) | +0 img (+0.0000 pp) | ≤ 1 imagen | OK | results/final/model_evaluation_train_val.json |
| M4 | Exactitud RAF-DB val canónica (época del checkpoint) | 83.5438 % (2051/2455) | 83.5845 % (2052/2455) | -1 img (-0.0407 pp) | ≤ 1 imagen | OK | results/final/train_log_trial21_seed42.csv |
| M4 | F1-macro RAF-DB val canónica (época del checkpoint) | 0.770428 | 0.771551 | -0.001124 | ≤ 0.001 | FALLA | results/final/train_log_trial21_seed42.csv |
| M4 | Logits ONNX RAF-DB test vs registrados | max\|Δlogit\| = 0.00e+00 | results/final/logits/hibrido_raf_logits.npy | 0 predicciones distintas | ≤ 1 imagen | OK | results/final/logits/hibrido_raf_logits.npy |
| M4 | Logits ONNX FER-2013 test vs registrados | max\|Δlogit\| = 0.00e+00 | results/final/logits/hibrido_fer_logits.npy | 0 predicciones distintas | ≤ 1 imagen | OK | results/final/logits/hibrido_fer_logits.npy |
| M4 | Exactitud RAF test PyTorch GPU (final_model_metrics.json) | ONNX CPU 84.16 % (2582) | PyTorch GPU 84.22 % (2584); npz registrado 2584 | -2 img | — | INFO | results/final/final_model_metrics.json |
| M3 | CV media 5 folds exactitud RAF-DB test (receta M3) | 78.4941 % | 78.4941 % | +0.0000 pp | ≤ 1 imagen (media) | OK | results/cv/test_metrics/cv_test_statistical_report.json |
| M3 | CV media 5 folds exactitud FER-2013 test (receta M3) | 45.7760 % | 45.7760 % | +0.0000 pp | ≤ 1 imagen (media) | OK | results/cv/test_metrics/cv_test_statistical_report.json |
| M4 | CV media 5 folds exactitud RAF-DB test (receta M4) | 83.7744 % | 83.7744 % | +0.0000 pp | ≤ 1 imagen (media) | OK | results/cv/test_metrics/cv_test_statistical_report.json |
| M4 | CV media 5 folds exactitud FER-2013 test (receta M4) | 48.5065 % | 48.5065 % | +0.0000 pp | ≤ 1 imagen (media) | OK | results/cv/test_metrics/cv_test_statistical_report.json |
| M3/M4 | p-valores Nadeau-Bengio recalculados (32 contrastes) | max \|Δp\| = 0.00e+00 | cv_test_statistical_report.json | 0.00e+00 | ≤ 0.001 | OK | results/cv/test_metrics/cv_test_statistical_report.json |
| M1/M4 | McNemar + bootstrap M1 vs M4 (RAF-DB test) | b=199, c=145, p=0.004269, IC=[+0.62 pp, +3.00 pp] | b=199, c=145, p=0.004269, IC=[+0.62 pp, +3.00 pp] |  | b, c e IC exactos; \|Δp\| ≤ 1e-4 | OK | results/final/three_families_statistical_comparison.json |
| M1/M4 | McNemar + bootstrap M1 vs M4 (FER-2013 test) | b=547, c=507, p=0.229643, IC=[-0.29 pp, +1.42 pp] | b=547, c=507, p=0.229643, IC=[-0.29 pp, +1.42 pp] |  | b, c e IC exactos; \|Δp\| ≤ 1e-4 | OK | results/final/three_families_statistical_comparison.json |
| M1/M2 | McNemar + bootstrap M1 vs M2 (RAF-DB test) | b=207, c=168, p=0.049726, IC=[+0.00 pp, +2.51 pp] | b=207, c=168, p=0.049726, IC=[+0.00 pp, +2.51 pp] |  | b, c e IC exactos; \|Δp\| ≤ 1e-4 | OK | results/final/three_families_statistical_comparison.json |
| M1/M2 | McNemar + bootstrap M1 vs M2 (FER-2013 test) | b=631, c=491, p=0.000033, IC=[+1.10 pp, +2.87 pp] | b=631, c=491, p=0.000033, IC=[+1.10 pp, +2.87 pp] |  | b, c e IC exactos; \|Δp\| ≤ 1e-4 | OK | results/final/three_families_statistical_comparison.json |
| M1 | Latencia ONNX CPU canónica leída | 5.300000 | 5.300000 | +0.000000 | ≤ 0.005 | OK | results/final/three_families_statistical_comparison.json |
| M1 | Latencia ONNX CPU medida en este equipo | 7.46 ms | 5.30 ms (canónica) | +2.16 ms | — | INFO | Sección 8.1 |
| M2 | Latencia ONNX CPU canónica leída | 19.210000 | 19.210000 | +0.000000 | ≤ 0.005 | OK | results/final/three_families_statistical_comparison.json |
| M2 | Latencia ONNX CPU medida en este equipo | 20.36 ms | 19.21 ms (canónica) | +1.15 ms | — | INFO | Sección 8.1 |
| M4 | Latencia ONNX CPU canónica leída | 8.680000 | 8.680000 | +0.000000 | ≤ 0.005 | OK | results/tables/edge_onnx_benchmark_master.csv |
| M4 | Latencia ONNX CPU medida en este equipo | 10.56 ms | 8.68 ms (canónica) | +1.88 ms | — | INFO | Sección 8.1 |
| M3 | Latencia ONNX CPU medida en este equipo | 10.44 ms | n.d. (sin registro canónico) | — | — | INFO | Sección 8.1 |
| M3 | Paridad PyTorch CPU ↔ ONNX CPU (RAF-DB test) | 0 predicciones distintas; max\|Δlogit\|=2.66e-04 | 0 predicciones distintas | 0 | ≤ 1 imagen | OK | Sección 8.2 |
| M3 | Paridad PyTorch CPU ↔ ONNX CPU (FER-2013 test) | 0 predicciones distintas; max\|Δlogit\|=3.89e-04 | 0 predicciones distintas | 0 | ≤ 1 imagen | OK | Sección 8.2 |
| M4 | Paridad PyTorch CPU ↔ ONNX CPU (RAF-DB test) | 0 predicciones distintas; max\|Δlogit\|=2.68e-04 | 0 predicciones distintas | 0 | ≤ 1 imagen | OK | Sección 8.2 |
| M4 | Paridad PyTorch CPU ↔ ONNX CPU (FER-2013 test) | 0 predicciones distintas; max\|Δlogit\|=9.72e-05 | 0 predicciones distintas | 0 | ≤ 1 imagen | OK | Sección 8.2 |

## Artefactos ausentes y consecuencias

| rol | modelo | ruta | consecuencia |
|---|---|---|---|
| pesos PyTorch | M1 | models/final/pure_cnn.pth | Sin columna PyTorch, sin paridad PyTorch-ONNX y sin Grad-CAM para M1 (el script solo exportó ONNX) |
| pesos PyTorch | M2 | models/final/mobilevit.pth | Sin columna PyTorch y sin paridad PyTorch-ONNX para M2 (el script solo exportó ONNX) |
| curvas | M1 | results/final/train_log_pure_cnn*.csv | Curvas de M1 n.d. (train_family_model solo imprime en consola) |
| curvas | M2 | results/final/train_log_mobilevit*.csv | Curvas de M2 n.d. (train_family_model solo imprime en consola) |

## Auditoría de copia literal (R1)

68 bloques; todos coinciden con su origen: **True**.

## Integridad del repositorio (R3)

Archivos rastreados modificados: ninguno. Archivos nuevos fuera de las rutas permitidas: ['entregables/Tesis_4_modelos_consolidado.ipynb', 'entregables/experimentos/00_inventario_directorio.csv', 'entregables/experimentos/00_inventario_directorio.md', 'entregables/experimentos/DECISIONES.md', 'entregables/experimentos/EXPERIMENTOS.md', 'entregables/experimentos/EXPERIMENTOS_v1_congelado.md', 'entregables/experimentos/Experimentos_FER_consolidado.ipynb', 'entregables/experimentos/PREGUNTAS_PENDIENTES.md', 'entregables/experimentos/PROGRESO.md', 'entregables/experimentos/construir_notebook.py', 'entregables/experimentos/fase0_inventario.py', 'entregables/experimentos/figuras/comparacion_familias_tradeoff.png', 'entregables/experimentos/figuras/e12_v1_raf_dual_cm.png', 'entregables/experimentos/figuras/e12_v1_raf_f1_bars.png', 'entregables/experimentos/figuras/e14_campeon_raf_dual_cm.png', 'entregables/experimentos/figuras/e14_campeon_raf_f1_bars.png', 'entregables/experimentos/figuras/e24_optuna_v2_overview.png', 'entregables/experimentos/figuras/e25_cv_boxplots.png', 'entregables/experimentos/figuras/e28_final_titular_fer_dual_cm.png', 'entregables/experimentos/figuras/e28_final_titular_raf_dual_cm.png', 'entregables/experimentos/figuras/e28_final_titular_raf_f1_bars.png', 'entregables/experimentos/figuras/e28_learning_curves.png', 'entregables/experimentos/figuras/e31_occlusion_summary.png', 'entregables/experimentos/generar_registro_fase1.py', 'entregables/experimentos/mapa_modelos.csv', 'entregables/experimentos/registro_experimentos.json', 'entregables/experimentos/tablas/01_indice_maestro_experimentos.csv', 'entregables/experimentos/tablas/02_comparacion_tres_familias_maestra.csv', 'entregables/experimentos/tablas/03_verificaciones_check_audit.csv']. Cumple R3: **False**.

## Figuras generadas

| n | archivo | pie |
|---|---|---|
| 1 | figures/notebook_4m/fig01_distribucion_clases.png | Distribución de clases en RAF-DB (train, val canónica, test) y FER-2013 test. Happy domina RAF-DB; Fear y Disgust son minoritarias; FER-2013 tiene una distribución distinta (Disgust muy escasa), lo que condiciona la evaluación cruzada. |
| 2 | figures/notebook_4m/fig02_preprocesamiento_por_pipeline.png | Fila 1: imagen original alineada de RAF-DB (100×100). Fila 2: tensor de entrada de M1, M3 y M4 (224×224, escala de grises replicada y normalización ImageNet; se muestra el canal 0, rango indicado). Fila 3: tensor de M2 (256×256, escala de grises replicada en [0, 1], sin normalización). |
| 3 | figures/notebook_4m/fig03_cm_M1_raf_test.png | Matriz de confusión de M1 · EfficientNet-B0 (CNN pura) en RAF-DB test (N=3068). Izquierda: conteos; derecha: normalizada por fila (la diagonal es el recall de cada clase). Exactitud = 85.92 %. |
| 4 | figures/notebook_4m/fig04_roc_pr_M1_raf_test.png | Curvas ROC uno-contra-resto por clase con la media macro (izquierda) y curvas Precisión-Recall por clase (derecha) de M1 · EfficientNet-B0 (CNN pura) en RAF-DB test. ROC-AUC macro = 0.9554; PR-AUC macro = 0.8205. |
| 5 | figures/notebook_4m/fig05_confiabilidad_M1_raf_test.png | Diagrama de confiabilidad con 15 bins uniformes y su histograma de confianza separado en aciertos y errores, M1 · EfficientNet-B0 (CNN pura) en RAF-DB test. Barras por debajo de la diagonal indican sobreconfianza. ECE-15 = 0.0557 (compute_prob_metrics). |
| 6 | figures/notebook_4m/fig06_f1_clase_M1_raf_test.png | F1 por clase de M1 · EfficientNet-B0 (CNN pura) en RAF-DB test; la línea discontinua es el F1-macro. |
| 7 | figures/notebook_4m/fig07_errores_M1_raf_test.png | Hasta 4 imágenes de RAF-DB test por clase real (filas) mal clasificadas por M1 · EfficientNet-B0 (CNN pura) con la mayor confianza. R = clase real, P = clase predicha (probabilidad). |
| 8 | figures/notebook_4m/fig08_cm_M1_fer_test.png | Matriz de confusión de M1 · EfficientNet-B0 (CNN pura) en FER-2013 test (N=7178). Izquierda: conteos; derecha: normalizada por fila (la diagonal es el recall de cada clase). Exactitud = 49.12 %. |
| 9 | figures/notebook_4m/fig09_roc_pr_M1_fer_test.png | Curvas ROC uno-contra-resto por clase con la media macro (izquierda) y curvas Precisión-Recall por clase (derecha) de M1 · EfficientNet-B0 (CNN pura) en FER-2013 test. ROC-AUC macro = 0.7726; PR-AUC macro = 0.4048. |
| 10 | figures/notebook_4m/fig10_confiabilidad_M1_fer_test.png | Diagrama de confiabilidad con 15 bins uniformes y su histograma de confianza separado en aciertos y errores, M1 · EfficientNet-B0 (CNN pura) en FER-2013 test. Barras por debajo de la diagonal indican sobreconfianza. ECE-15 = 0.2860 (compute_prob_metrics). |
| 11 | figures/notebook_4m/fig11_f1_clase_M1_fer_test.png | F1 por clase de M1 · EfficientNet-B0 (CNN pura) en FER-2013 test; la línea discontinua es el F1-macro. |
| 12 | figures/notebook_4m/fig12_cm_M2_raf_test.png | Matriz de confusión de M2 · MobileViT-S en RAF-DB test (N=3068). Izquierda: conteos; derecha: normalizada por fila (la diagonal es el recall de cada clase). Exactitud = 84.65 %. |
| 13 | figures/notebook_4m/fig13_roc_pr_M2_raf_test.png | Curvas ROC uno-contra-resto por clase con la media macro (izquierda) y curvas Precisión-Recall por clase (derecha) de M2 · MobileViT-S en RAF-DB test. ROC-AUC macro = 0.9466; PR-AUC macro = 0.7863. |
| 14 | figures/notebook_4m/fig14_confiabilidad_M2_raf_test.png | Diagrama de confiabilidad con 15 bins uniformes y su histograma de confianza separado en aciertos y errores, M2 · MobileViT-S en RAF-DB test. Barras por debajo de la diagonal indican sobreconfianza. ECE-15 = 0.0413 (compute_prob_metrics). |
| 15 | figures/notebook_4m/fig15_f1_clase_M2_raf_test.png | F1 por clase de M2 · MobileViT-S en RAF-DB test; la línea discontinua es el F1-macro. |
| 16 | figures/notebook_4m/fig16_errores_M2_raf_test.png | Hasta 4 imágenes de RAF-DB test por clase real (filas) mal clasificadas por M2 · MobileViT-S con la mayor confianza. R = clase real, P = clase predicha (probabilidad). |
| 17 | figures/notebook_4m/fig17_cm_M2_fer_test.png | Matriz de confusión de M2 · MobileViT-S en FER-2013 test (N=7178). Izquierda: conteos; derecha: normalizada por fila (la diagonal es el recall de cada clase). Exactitud = 47.17 %. |
| 18 | figures/notebook_4m/fig18_roc_pr_M2_fer_test.png | Curvas ROC uno-contra-resto por clase con la media macro (izquierda) y curvas Precisión-Recall por clase (derecha) de M2 · MobileViT-S en FER-2013 test. ROC-AUC macro = 0.7573; PR-AUC macro = 0.3653. |
| 19 | figures/notebook_4m/fig19_confiabilidad_M2_fer_test.png | Diagrama de confiabilidad con 15 bins uniformes y su histograma de confianza separado en aciertos y errores, M2 · MobileViT-S en FER-2013 test. Barras por debajo de la diagonal indican sobreconfianza. ECE-15 = 0.3354 (compute_prob_metrics). |
| 20 | figures/notebook_4m/fig20_f1_clase_M2_fer_test.png | F1 por clase de M2 · MobileViT-S en FER-2013 test; la línea discontinua es el F1-macro. |
| 21 | figures/notebook_4m/fig21_curvas_M3.png | Curvas de entrenamiento de M3 reconstruidas desde las salidas guardadas del cuaderno de Fase 2: Etapa A (23 épocas, backbone congelado) y Etapa B (35 épocas). El checkpoint se eligió por la mejor exactitud de validación (época 32, 0.7624). La pérdida y el F1-macro de validación por época no se registraron (n.d.). |
| 22 | figures/notebook_4m/fig22_cm_M3_raf_test.png | Matriz de confusión de M3 · Híbrido V2 campeón en RAF-DB test (N=3068). Izquierda: conteos; derecha: normalizada por fila (la diagonal es el recall de cada clase). Exactitud = 75.78 %. |
| 23 | figures/notebook_4m/fig23_roc_pr_M3_raf_test.png | Curvas ROC uno-contra-resto por clase con la media macro (izquierda) y curvas Precisión-Recall por clase (derecha) de M3 · Híbrido V2 campeón en RAF-DB test. ROC-AUC macro = 0.9045; PR-AUC macro = 0.7056. |
| 24 | figures/notebook_4m/fig24_confiabilidad_M3_raf_test.png | Diagrama de confiabilidad con 15 bins uniformes y su histograma de confianza separado en aciertos y errores, M3 · Híbrido V2 campeón en RAF-DB test. Barras por debajo de la diagonal indican sobreconfianza. ECE-15 = 0.0999 (compute_prob_metrics). |
| 25 | figures/notebook_4m/fig25_f1_clase_M3_raf_test.png | F1 por clase de M3 · Híbrido V2 campeón en RAF-DB test; la línea discontinua es el F1-macro. |
| 26 | figures/notebook_4m/fig26_errores_M3_raf_test.png | Hasta 4 imágenes de RAF-DB test por clase real (filas) mal clasificadas por M3 · Híbrido V2 campeón con la mayor confianza. R = clase real, P = clase predicha (probabilidad). |
| 27 | figures/notebook_4m/fig27_cm_M3_fer_test.png | Matriz de confusión de M3 · Híbrido V2 campeón en FER-2013 test (N=7178). Izquierda: conteos; derecha: normalizada por fila (la diagonal es el recall de cada clase). Exactitud = 42.35 %. |
| 28 | figures/notebook_4m/fig28_roc_pr_M3_fer_test.png | Curvas ROC uno-contra-resto por clase con la media macro (izquierda) y curvas Precisión-Recall por clase (derecha) de M3 · Híbrido V2 campeón en FER-2013 test. ROC-AUC macro = 0.7363; PR-AUC macro = 0.3890. |
| 29 | figures/notebook_4m/fig29_confiabilidad_M3_fer_test.png | Diagrama de confiabilidad con 15 bins uniformes y su histograma de confianza separado en aciertos y errores, M3 · Híbrido V2 campeón en FER-2013 test. Barras por debajo de la diagonal indican sobreconfianza. ECE-15 = 0.2652 (compute_prob_metrics). |
| 30 | figures/notebook_4m/fig30_f1_clase_M3_fer_test.png | F1 por clase de M3 · Híbrido V2 campeón en FER-2013 test; la línea discontinua es el F1-macro. |
| 31 | figures/notebook_4m/fig31_curvas_M4.png | Curvas de entrenamiento de M4 (Etapa B) desde el registro por época: pérdida de entrenamiento y validación, exactitud y F1-macro de validación y tasa de aprendizaje del backbone. Parada temprana en la época 30 tras paciencia 6 sin mejora; checkpoint en la época 24 (línea discontinua). |
| 32 | figures/notebook_4m/fig32_cm_M4_raf_test.png | Matriz de confusión de M4 · Híbrido V2 Trial 21 en RAF-DB test (N=3068). Izquierda: conteos; derecha: normalizada por fila (la diagonal es el recall de cada clase). Exactitud = 84.16 %. |
| 33 | figures/notebook_4m/fig33_roc_pr_M4_raf_test.png | Curvas ROC uno-contra-resto por clase con la media macro (izquierda) y curvas Precisión-Recall por clase (derecha) de M4 · Híbrido V2 Trial 21 en RAF-DB test. ROC-AUC macro = 0.9559; PR-AUC macro = 0.8074. |
| 34 | figures/notebook_4m/fig34_confiabilidad_M4_raf_test.png | Diagrama de confiabilidad con 15 bins uniformes y su histograma de confianza separado en aciertos y errores, M4 · Híbrido V2 Trial 21 en RAF-DB test. Barras por debajo de la diagonal indican sobreconfianza. ECE-15 = 0.0369 (compute_prob_metrics). |
| 35 | figures/notebook_4m/fig35_f1_clase_M4_raf_test.png | F1 por clase de M4 · Híbrido V2 Trial 21 en RAF-DB test; la línea discontinua es el F1-macro. |
| 36 | figures/notebook_4m/fig36_errores_M4_raf_test.png | Hasta 4 imágenes de RAF-DB test por clase real (filas) mal clasificadas por M4 · Híbrido V2 Trial 21 con la mayor confianza. R = clase real, P = clase predicha (probabilidad). |
| 37 | figures/notebook_4m/fig37_cm_M4_fer_test.png | Matriz de confusión de M4 · Híbrido V2 Trial 21 en FER-2013 test (N=7178). Izquierda: conteos; derecha: normalizada por fila (la diagonal es el recall de cada clase). Exactitud = 48.57 %. |
| 38 | figures/notebook_4m/fig38_roc_pr_M4_fer_test.png | Curvas ROC uno-contra-resto por clase con la media macro (izquierda) y curvas Precisión-Recall por clase (derecha) de M4 · Híbrido V2 Trial 21 en FER-2013 test. ROC-AUC macro = 0.7859; PR-AUC macro = 0.4206. |
| 39 | figures/notebook_4m/fig39_confiabilidad_M4_fer_test.png | Diagrama de confiabilidad con 15 bins uniformes y su histograma de confianza separado en aciertos y errores, M4 · Híbrido V2 Trial 21 en FER-2013 test. Barras por debajo de la diagonal indican sobreconfianza. ECE-15 = 0.3101 (compute_prob_metrics). |
| 40 | figures/notebook_4m/fig40_f1_clase_M4_fer_test.png | F1 por clase de M4 · Híbrido V2 Trial 21 en FER-2013 test; la línea discontinua es el F1-macro. |
| 41 | figures/notebook_4m/fig41_optuna_historial.png | Historial del estudio Optuna v2: valor objetivo de cada trial (F1-macro máximo acumulado en validación) y mejor valor acumulado. A0–A4 son las anclas encoladas; T21 es el trial elegido para M4. Incluye trials podados con su último valor. |
| 42 | figures/notebook_4m/fig42_optuna_importancia.png | Importancia de hiperparámetros estimada con fANOVA (semilla 42) sobre los trials completos del estudio reconstruido. `beta` no aparece porque es condicional (solo existe con pérdida class_balanced) y fANOVA usa el espacio común a todos los trials. Con 18 trials completos la estimación es orientativa. |
| 43 | figures/notebook_4m/fig43_optuna_coordenadas_paralelas.png | Coordenadas paralelas de los hiperparámetros del estudio Optuna v2 (sin beta, que es condicional). Los trials con mayor F1 se concentran en pérdida class_balanced, scheduler plateau y lr_backbone del orden de 1e-4 a 4e-4. |
| 44 | figures/notebook_4m/fig44_optuna_slice.png | Gráficos de corte (slice) del estudio Optuna v2: valor objetivo frente a cada hiperparámetro; el color codifica el orden del trial. |
| 45 | figures/notebook_4m/fig45_cv_boxplot.png | Distribución por fold (puntos) de la validación cruzada de 5 folds para las recetas de M3 (campeon) y M4 (trial_21). Rombos: modelos individuales M3 y M4 (ONNX CPU) en test, como referencia. La receta de M4 tiene mayor media y menor dispersión en RAF-DB test. |
| 46 | figures/notebook_4m/fig46_cv_curvas.png | Curvas de F1-macro de validación por época de cada fold (results/cv/curves). Cada curva termina en su parada temprana (paciencia 6). |
| 47 | figures/notebook_4m/fig47_comparativa_f1_por_clase.png | F1 por clase de los cuatro modelos en RAF-DB test (izquierda) y FER-2013 test (derecha), ONNX CPU. Las clases minoritarias (Disgust, Fear) concentran las mayores diferencias entre modelos. |
| 48 | figures/notebook_4m/fig48_comparativa_exactitud_ic95.png | Exactitud de los cuatro modelos con intervalo de confianza del 95 % por bootstrap (B = 1000, semilla 42; percentiles 2,5 y 97,5). El eje vertical no empieza en cero. |
| 49 | figures/notebook_4m/fig49_comparativa_mcnemar_holm.png | p-valores de McNemar con corrección de continuidad, ajustados por Holm sobre los 12 contrastes (6 pares × 2 conjuntos). Verde: diferencia significativa (p < 0,05); la escala de color se trunca en 0,1. |
| 50 | figures/notebook_4m/fig50_comparativa_diferencia_matrices.png | Diferencia de matrices de confusión normalizadas por fila. Fila superior: M4 − M3 (efecto de la optimización); fila inferior: M1 − M4 (efecto de la arquitectura con la misma receta). En la diagonal, azul indica más recall del primer modelo; fuera de la diagonal, azul indica más confusiones del primer modelo. |
| 51 | figures/notebook_4m/fig51_gradcam_M3_M4.png | Grad-CAM de M3 (fila 2) y M4 (fila 3) sobre una imagen por clase de RAF-DB test (fila 1), respecto de la clase predicha (título en rojo si es errónea). M1 queda n.d. porque solo existe su ONNX. |
| 52 | figures/notebook_4m/fig52_pareto_exactitud_latencia.png | Exactitud en RAF-DB test frente a latencia ONNX CPU (batch 1); el área del punto es proporcional al tamaño del ONNX en MiB. Izquierda: latencias canónicas registradas (M3 sin registro). Derecha: latencias medidas en este equipo para los cuatro modelos. Modelos en el frente de Pareto: {'Latencia canónica registrada': ['M1'], 'Latencia medida en este equipo (mismas condiciones)': ['M1']}. |
| 53 | figures/notebook_4m/fig53_radar_metricas.png | Radar de exactitud, exactitud balanceada, F1-macro, MCC, 1 − ECE y velocidad normalizada (latencia mínima / latencia del modelo, medida en este equipo) para RAF-DB test y FER-2013 test. |

## Desviaciones respecto del enunciado y motivo

- M1 y M2 no tienen pesos PyTorch (.pth): columna PyTorch, paridad PyTorch-ONNX y Grad-CAM quedan n.d. para ellos (el enunciado lo prevé "donde haya .pth").
- M1 y M2 no tienen curvas por época: train_family_model no las persistió. Las curvas de M3 se reconstruyen desde las salidas guardadas del cuaderno de Fase 2 (sin pérdida ni F1 de validación por época).
- No existe results/optuna_v2/optuna_fase_b_v2.db: el estudio se reconstruye desde trials.csv (previsto en el enunciado). Los trials podados conservan su último valor y no tienen valores intermedios.
- La única FALLA (M4, F1-macro de validación canónica frente a train_log_trial21_seed42.csv) no se corrige: el registro de entrenamiento se calculó con PyTorch en GPU y aquí se recalcula con ONNX CPU. La exactitud difiere en 1 imagen (2051 frente a 2052, dentro de tolerancia) y esa imagen basta para mover el F1-macro 0,0011 porque el F1-macro pondera igual las clases minoritarias. Las métricas de test de M4 coinciden exactamente.
- La latencia canónica de M1 y M2 no está en edge_onnx_benchmark_master.csv (solo contiene M4); se lee de three_families_statistical_comparison.json. M3 no tiene latencia canónica registrada: se informa solo la medida en este equipo.
- Además de "RAF-DB val" (la validación de cada modelo), se evalúa M1, M2 y M4 en la partición [0.8, 0.2] (val_0802), la que usa model_evaluation_train_val.json, para verificar contra el mismo conjunto y calcular la brecha train-val con su train registrado.
- Los Bloques 12 y 13 de M3 se copian protegidos con RETRAIN porque el 13 escribe archivos (ONNX y paquete de paridad); la evaluación PyTorch equivalente al Bloque 12 se hace en la Sección 8.2. El Bloque 11 sí se ejecuta (no entrena la red).
- La medición de latencia copia el bloque de benchmark_onnx_edge.py dentro de una función y sustituye la clave literal 'input' por el nombre de entrada de cada sesión (M2 usa 'pixel_values').
- MobileViT: si no hay acceso a Hugging Face, la instancia para contar parámetros/FLOPs se crea con MobileViTConfig() por defecto (mobilevit-small); el número de parámetros se comprueba contra el registrado. La evaluación de M2 usa siempre su ONNX.
- Los FLOPs se cuentan con fvcore (GMAC; una multiplicación-suma = 1). fvcore no figura en requirements.txt: es el único paquete añadido (permitido por R8).
- Origen de la instancia de M2 en esta ejecución: build_mobilevit(): from_pretrained('apple/mobilevit-small'). Caché ImageNet oficial: True.
