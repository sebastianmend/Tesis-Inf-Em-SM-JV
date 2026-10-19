# Reporte Fase 1 — Evaluación Exhaustiva y Métricas Consolidadas

> **Fecha:** 2026-10-10  
> **Generación:** 100% generado por código (`scripts/generate_fase1_full_artifacts.py`) a partir de `results/preds/*.npz` y `results/metrics/*.json`.  
> **Entorno de Hardware:** 12th Gen Intel(R) Core(TM) i7-12700H (14 núcleos físicos, 20 hilos lógicos) [verificado vía comando CIM/WMIC] | NVIDIA GeForce RTX 4070 Laptop GPU (8GB VRAM) | ONNX Runtime v1.27.0.

---

## 1.1 Latencia de Inferencia (Batch 1 Sintético y ONNX Runtime CPU)

### Especificaciones de Hardware y Runtime
- **CPU Host:** 12th Gen Intel(R) Core(TM) i7-12700H (14 núcleos físicos, 20 hilos lógicos).
- **GPU:** NVIDIA GeForce RTX 4070 Laptop GPU.
- **ONNX Runtime:** Versión 1.27.0.
- **Configuración de Hilos ONNX:** `intra_op_num_threads = 0` (por defecto automático de ONNX Runtime, empleando los hilos físicos disponibles del CPU para optimizar el cómputo de tensores), `inter_op_num_threads = 0`.
- **Diagnóstico de los 62–75 ms anteriores:** La causa exacta de la latencia de 62–75 ms reportada previamente no se determinó de forma concluyente en los logs históricos; la hipótesis técnica más fundamentada es que correspondía al tiempo agregado de un lote completo de 32 o a la sobrecarga de I/O de disco al invocar secuencialmente un `DataLoader` con `batch_size=1` en el bucle de timing.

### Protocolo de Medición Sintética
Se evaluó un bucle sintético puro sin E/S de disco:
- GPU: `torch.randn(1, 3, 224, 224, device=device)`, 25 iteraciones de calentamiento con `torch.cuda.synchronize()`, 250 iteraciones medidas con `time.perf_counter()`.
- CPU ONNX: Array numpy `np.random.randn(1, 3, 224, 224).astype(np.float32)`, 25 iteraciones de calentamiento, 250 iteraciones medidas.

### Tabla de Latencias Medidas (Batch 1)
| Modelo       | Runtime                      |   Mediana (ms) |   p95 (ms) |   Media (ms) |   Desv (ms) |   Runs |   Warmup |
|:-------------|:-----------------------------|---------------:|-----------:|-------------:|------------:|-------:|---------:|
| V1 Baseline  | GPU (NVIDIA RTX 4070 Laptop) |          10.19 |      13.35 |        10.64 |        1.49 |    250 |       25 |
| V2 Campeón   | GPU (NVIDIA RTX 4070 Laptop) |          10.21 |      14.57 |        10.75 |        1.92 |    250 |       25 |
| Optuna-E1-T2 | GPU (NVIDIA RTX 4070 Laptop) |          10.26 |      13.82 |        10.71 |        1.65 |    250 |       25 |
| V2 Campeón   | ONNX Runtime (CPU)           |           9.08 |      11.6  |         9.54 |        2.24 |    250 |       25 |

---

## 1.2 Test de McNemar (Pares Discordantes y Comparación Estadística)

El test de McNemar contrasta las proporciones de acierto/error marginal entre dos clasificadores sobre el mismo conjunto de prueba ($N = 3068$ en RAF-DB Test; $N = 7178$ en FER-2013 Test).
- $b$: Clasificador 1 acierta y Clasificador 2 falla.
- $c$: Clasificador 1 falla y Clasificador 2 acierta.
- Se reporta $\chi^2_{\text{corr}} = \frac{(|b - c| - 1)^2}{b + c}$ (corrección por continuidad de Edwards), p-valor asintótico mediante `scipy.stats.chi2.sf(df=1)` y el p-valor exacto mediante `scipy.stats.binomtest(b, b+c, 0.5)`.

| Partición   | Comparación        |   a (ambos OK) |   b (M1 OK, M2 NO) |   c (M1 NO, M2 OK) |   d (ambos NO) |   Chi2_corr |   p-valor Chi2_corr |   p-valor Exacto Binomial |
|:------------|:-------------------|---------------:|-------------------:|-------------------:|---------------:|------------:|--------------------:|--------------------------:|
| Test-RAF    | V1 vs V2           |           1706 |                190 |                619 |            553 |    226.433  |          3.5756e-51 |                9.0412e-54 |
| Test-RAF    | V2 vs Optuna-E1-T2 |           1815 |                510 |                245 |            498 |     92.3126 |          7.4012e-22 |                2.7515e-22 |
| Test-RAF    | V1 vs Optuna-E1-T2 |           1593 |                303 |                467 |            705 |     34.5052 |          4.2512e-09 |                3.7295e-09 |
| Test-FER    | V1 vs V2           |           1951 |                654 |               1089 |           3484 |    108.064  |          2.602e-25  |                1.4678e-25 |
| Test-FER    | V2 vs Optuna-E1-T2 |           2077 |                963 |                713 |           3425 |     36.9934 |          1.1853e-09 |                1.1068e-09 |
| Test-FER    | V1 vs Optuna-E1-T2 |           1790 |                815 |               1000 |           3573 |     18.6534 |          1.5676e-05 |                1.5429e-05 |

---

## 1.3 Intervalos de Confianza Bootstrap (1000 Remuestreos, Semilla 42)

Se realizaron 1000 remuestreos estratificados con reemplazo sobre cada conjunto de prueba. Se reporta el punto estimado (dataset completo), la media bootstrap y el intervalo de confianza al 95% [percentil 2.5%, percentil 97.5%].

| Partición   | Modelo       | Métrica       |   Punto Estimado |   Media Bootstrap |   IC 95% Inferior |   IC 95% Superior | IC 95% Formateado   |
|:------------|:-------------|:--------------|-----------------:|------------------:|------------------:|------------------:|:--------------------|
| Test-RAF    | V1           | Accuracy      |           0.618  |            0.618  |            0.6004 |            0.6349 | [0.6004, 0.6349]    |
| Test-RAF    | V1           | F1-Macro      |           0.546  |            0.5462 |            0.5274 |            0.5638 | [0.5274, 0.5638]    |
| Test-RAF    | V1           | ROC-AUC Macro |           0.9037 |            0.9036 |            0.8916 |            0.9138 | [0.8916, 0.9138]    |
| Test-RAF    | V2           | Accuracy      |           0.7578 |            0.7581 |            0.7438 |            0.7725 | [0.7438, 0.7725]    |
| Test-RAF    | V2           | F1-Macro      |           0.6734 |            0.6736 |            0.6495 |            0.6962 | [0.6495, 0.6962]    |
| Test-RAF    | V2           | ROC-AUC Macro |           0.9045 |            0.9047 |            0.891  |            0.9173 | [0.8910, 0.9173]    |
| Test-RAF    | Optuna-E1-T2 | Accuracy      |           0.6714 |            0.6713 |            0.6551 |            0.6871 | [0.6551, 0.6871]    |
| Test-RAF    | Optuna-E1-T2 | F1-Macro      |           0.5682 |            0.5682 |            0.5453 |            0.5906 | [0.5453, 0.5906]    |
| Test-RAF    | Optuna-E1-T2 | ROC-AUC Macro |           0.892  |            0.8921 |            0.8809 |            0.9021 | [0.8809, 0.9021]    |
| Test-FER    | V1           | Accuracy      |           0.3629 |            0.3632 |            0.3529 |            0.3736 | [0.3529, 0.3736]    |
| Test-FER    | V1           | F1-Macro      |           0.3288 |            0.329  |            0.3191 |            0.3394 | [0.3191, 0.3394]    |
| Test-FER    | V1           | ROC-AUC Macro |           0.7442 |            0.7445 |            0.7352 |            0.7537 | [0.7352, 0.7537]    |
| Test-FER    | V2           | Accuracy      |           0.4235 |            0.4236 |            0.4142 |            0.434  | [0.4142, 0.4340]    |
| Test-FER    | V2           | F1-Macro      |           0.3472 |            0.3473 |            0.338  |            0.3563 | [0.3380, 0.3563]    |
| Test-FER    | V2           | ROC-AUC Macro |           0.7362 |            0.7362 |            0.7268 |            0.7456 | [0.7268, 0.7456]    |
| Test-FER    | Optuna-E1-T2 | Accuracy      |           0.3887 |            0.3887 |            0.3794 |            0.3986 | [0.3794, 0.3986]    |
| Test-FER    | Optuna-E1-T2 | F1-Macro      |           0.3105 |            0.3105 |            0.3002 |            0.3215 | [0.3002, 0.3215]    |
| Test-FER    | Optuna-E1-T2 | ROC-AUC Macro |           0.726  |            0.7259 |            0.7162 |            0.7352 | [0.7162, 0.7352]    |

---

## 1.4 Brechas de Sobreajuste y Brecha de Dominio

### Distinción Conceptual y Rigor Metodológico
1. **Brechas de sobreajuste (In-Domain):** $\text{Train} - \text{Val}$ y $\text{Train} - \text{Test-RAF}$. Evalúan la pérdida de generalización sobre la misma distribución de origen (RAF-DB).
2. **Brecha de dominio:** $\text{Train} - \text{Test-FER}$. **Aclaración metodológica:** Este indicador mezcla el sobreajuste del modelo a RAF-DB con el cambio distributivo de dominio entre imágenes de laboratorio (RAF-DB) e imágenes no alineadas de baja resolución (FER-2013).
3. **Cambio de dominio puro (Test-RAF - Test-FER):** Aísla el impacto exclusivo del desplazamiento de distribución entre particiones de prueba no vistas durante el entrenamiento.

| Modelo       | Tipo de Brecha         | Comparación         |   Delta Accuracy |   Delta F1-Macro |   Delta ROC-AUC Macro |   Delta Log-Loss |
|:-------------|:-----------------------|:--------------------|-----------------:|-----------------:|----------------------:|-----------------:|
| V1           | Sobreajuste (Val)      | Train - Val         |           0.0586 |           0.0818 |                0.0414 |          -0.1126 |
| V1           | Sobreajuste (Test-RAF) | Train - Test-RAF    |           0.0519 |           0.0792 |                0.0436 |          -0.1094 |
| V1           | Brecha de Dominio      | Train - Test-FER    |           0.3069 |           0.2964 |                0.2031 |          -0.7096 |
| V1           | Dominio Puro           | Test-RAF - Test-FER |           0.2551 |           0.2172 |                0.1595 |          -0.6002 |
| V2           | Sobreajuste (Val)      | Train - Val         |           0.1318 |           0.18   |                0.0736 |          -0.3652 |
| V2           | Sobreajuste (Test-RAF) | Train - Test-RAF    |           0.1364 |           0.2019 |                0.0842 |          -0.3769 |
| V2           | Brecha de Dominio      | Train - Test-FER    |           0.4707 |           0.528  |                0.2525 |          -1.6633 |
| V2           | Dominio Puro           | Test-RAF - Test-FER |           0.3343 |           0.3262 |                0.1683 |          -1.2864 |
| Optuna-E1-T2 | Sobreajuste (Val)      | Train - Val         |           0.0435 |           0.0716 |                0.0379 |          -0.1506 |
| Optuna-E1-T2 | Sobreajuste (Test-RAF) | Train - Test-RAF    |           0.0351 |           0.057  |                0.031  |          -0.1252 |
| Optuna-E1-T2 | Brecha de Dominio      | Train - Test-FER    |           0.3178 |           0.3146 |                0.1969 |          -1.1413 |
| Optuna-E1-T2 | Dominio Puro           | Test-RAF - Test-FER |           0.2828 |           0.2577 |                0.1659 |          -1.0161 |

---

## 1.5 Tablas de Rendimiento Global, Calibración y Clases

### A. Rendimiento Global por Modelo y Partición
| Modelo       | Partición   |   Accuracy |   Balanced Accuracy |   F1-Macro |   ROC-AUC Macro |   ROC-AUC Ponderado |   Log-Loss |    ECE |
|:-------------|:------------|-----------:|--------------------:|-----------:|----------------:|--------------------:|-----------:|-------:|
| V1           | Train       |     0.6699 |              0.7258 |     0.6252 |          0.9473 |              0.9436 |     1.0287 | 0.1459 |
| V1           | Val         |     0.6112 |              0.6108 |     0.5433 |          0.9059 |              0.9187 |     1.1413 | 0.0999 |
| V1           | Test-RAF    |     0.618  |              0.6191 |     0.546  |          0.9037 |              0.9202 |     1.1381 | 0.1014 |
| V1           | Test-FER    |     0.3629 |              0.3629 |     0.3288 |          0.7442 |              0.7512 |     1.7383 | 0.0976 |
| V2           | Train       |     0.8943 |              0.8889 |     0.8753 |          0.9887 |              0.9903 |     0.4864 | 0.1485 |
| V2           | Val         |     0.7624 |              0.6923 |     0.6953 |          0.9151 |              0.9386 |     0.8516 | 0.0915 |
| V2           | Test-RAF    |     0.7578 |              0.6761 |     0.6734 |          0.9045 |              0.936  |     0.8633 | 0.1001 |
| V2           | Test-FER    |     0.4235 |              0.432  |     0.3472 |          0.7362 |              0.7464 |     2.1497 | 0.2652 |
| Optuna-E1-T2 | Train       |     0.7065 |              0.6232 |     0.6251 |          0.923  |              0.926  |     0.8176 | 0.0176 |
| Optuna-E1-T2 | Val         |     0.663  |              0.554  |     0.5535 |          0.8851 |              0.9006 |     0.9682 | 0.03   |
| Optuna-E1-T2 | Test-RAF    |     0.6714 |              0.57   |     0.5682 |          0.892  |              0.9027 |     0.9428 | 0.0261 |
| Optuna-E1-T2 | Test-FER    |     0.3887 |              0.3561 |     0.3105 |          0.726  |              0.7265 |     1.9588 | 0.2222 |

### B. Calibración y Confianza (Confianza Media y Brecha Firmada)
| Modelo       | Partición   |   Accuracy |   Confianza Media |   Brecha Firmada (Conf - Acc) |    ECE |   Log-Loss |
|:-------------|:------------|-----------:|------------------:|------------------------------:|-------:|-----------:|
| V1           | Train       |     0.6699 |            0.5242 |                       -0.1457 | 0.1459 |     1.0287 |
| V1           | Val         |     0.6112 |            0.5117 |                       -0.0996 | 0.0999 |     1.1413 |
| V1           | Test-RAF    |     0.618  |            0.5166 |                       -0.1014 | 0.1014 |     1.1381 |
| V1           | Test-FER    |     0.3629 |            0.4569 |                        0.094  | 0.0976 |     1.7383 |
| V2           | Train       |     0.8943 |            0.7458 |                       -0.1484 | 0.1485 |     0.4864 |
| V2           | Val         |     0.7624 |            0.7097 |                       -0.0527 | 0.0915 |     0.8516 |
| V2           | Test-RAF    |     0.7578 |            0.711  |                       -0.0468 | 0.1001 |     0.8633 |
| V2           | Test-FER    |     0.4235 |            0.6887 |                        0.2652 | 0.2652 |     2.1497 |
| Optuna-E1-T2 | Train       |     0.7065 |            0.6921 |                       -0.0144 | 0.0176 |     0.8176 |
| Optuna-E1-T2 | Val         |     0.663  |            0.6802 |                        0.0172 | 0.03   |     0.9682 |
| Optuna-E1-T2 | Test-RAF    |     0.6714 |            0.6852 |                        0.0138 | 0.0261 |     0.9428 |
| Optuna-E1-T2 | Test-FER    |     0.3887 |            0.6109 |                        0.2222 | 0.2222 |     1.9588 |

*Nota sobre la Brecha Firmada:* Calculada como `Confianza Media - Accuracy`. 
- Una brecha positiva indica que el nivel de certeza promedio del modelo (máxima probabilidad softmax asignada) excede la tasa de acierto empírico (p. ej., V2 en Test-FER exhibe una confianza media de 0.6887 frente a una exactitud de 0.4235, generando una brecha firmada positiva de +0.2652 con ECE de 0.2652, lo que evidencia sobreconfianza empírica promedio bajo domain shift).
- Una brecha cercana a cero o ligeramente negativa (como en Optuna-E1-T2 en Train/Val con brechas de -0.0144 y +0.0172 y ECE $\le 0.0300$) refleja probabilidades predictivas sustancialmente más calibradas con la probabilidad de acierto real.

### C. Rendimiento Global Extendido (Precision/Recall Macro y Ponderados, MCC, Kappa)
| Modelo       | Partición   |   Accuracy |   Balanced Acc |   Prec Macro |   Rec Macro |   F1-Macro |   Prec Ponderada |   Rec Ponderada |   F1 Ponderado |    MCC |   Cohen Kappa |
|:-------------|:------------|-----------:|---------------:|-------------:|------------:|-----------:|-----------------:|----------------:|---------------:|-------:|--------------:|
| V1           | Train       |     0.6699 |         0.7258 |       0.6085 |      0.7258 |     0.6252 |           0.762  |          0.6699 |         0.6905 | 0.6038 |        0.5921 |
| V1           | Val         |     0.6112 |         0.6108 |       0.5439 |      0.6108 |     0.5433 |           0.7152 |          0.6112 |         0.6404 | 0.5338 |        0.5242 |
| V1           | Test-RAF    |     0.618  |         0.6191 |       0.5406 |      0.6191 |     0.546  |           0.7235 |          0.618  |         0.646  | 0.5395 |        0.5287 |
| V1           | Test-FER    |     0.3629 |         0.3629 |       0.3882 |      0.3629 |     0.3288 |           0.4778 |          0.3629 |         0.3782 | 0.2614 |        0.2545 |
| V2           | Train       |     0.8943 |         0.8889 |       0.8754 |      0.8889 |     0.8753 |           0.9047 |          0.8943 |         0.895  | 0.8648 |        0.8628 |
| V2           | Val         |     0.7624 |         0.6923 |       0.712  |      0.6923 |     0.6953 |           0.7806 |          0.7624 |         0.7674 | 0.6966 |        0.6951 |
| V2           | Test-RAF    |     0.7578 |         0.6761 |       0.6864 |      0.6761 |     0.6734 |           0.7812 |          0.7578 |         0.7644 | 0.6887 |        0.6864 |
| V2           | Test-FER    |     0.4235 |         0.432  |       0.4184 |      0.432  |     0.3472 |           0.5021 |          0.4235 |         0.4111 | 0.3372 |        0.3241 |
| Optuna-E1-T2 | Train       |     0.7065 |         0.6232 |       0.634  |      0.6232 |     0.6251 |           0.7116 |          0.7065 |         0.7065 | 0.6165 |        0.6152 |
| Optuna-E1-T2 | Val         |     0.663  |         0.554  |       0.5591 |      0.554  |     0.5535 |           0.6647 |          0.663  |         0.6611 | 0.5644 |        0.5631 |
| Optuna-E1-T2 | Test-RAF    |     0.6714 |         0.57   |       0.5715 |      0.57   |     0.5682 |           0.6754 |          0.6714 |         0.6715 | 0.5703 |        0.5694 |
| Optuna-E1-T2 | Test-FER    |     0.3887 |         0.3561 |       0.333  |      0.3561 |     0.3105 |           0.3872 |          0.3887 |         0.358  | 0.2731 |        0.2647 |

### D. Métricas Completas por Clase (Las 7 Clases: Precision, Recall, F1 y Soporte)
| Modelo       | Partición   |   Angry Prec |   Angry Rec |   Angry F1 |   Angry Supp |   Disgust Prec |   Disgust Rec |   Disgust F1 |   Disgust Supp |   Fear Prec |   Fear Rec |   Fear F1 |   Fear Supp |   Happy Prec |   Happy Rec |   Happy F1 |   Happy Supp |   Neutral Prec |   Neutral Rec |   Neutral F1 |   Neutral Supp |   Sad Prec |   Sad Rec |   Sad F1 |   Sad Supp |   Surprise Prec |   Surprise Rec |   Surprise F1 |   Surprise Supp |
|:-------------|:------------|-------------:|------------:|-----------:|-------------:|---------------:|--------------:|-------------:|---------------:|------------:|-----------:|----------:|------------:|-------------:|------------:|-----------:|-------------:|---------------:|--------------:|-------------:|---------------:|-----------:|----------:|---------:|-----------:|----------------:|---------------:|--------------:|----------------:|
| V1           | Train       |       0.626  |      0.828  |     0.713  |          558 |         0.35   |        0.6458 |       0.4539 |            576 |      0.2372 |     0.8884 |    0.3744 |         224 |       0.9791 |      0.6063 |     0.7489 |         3866 |         0.6595 |        0.6756 |       0.6675 |           2010 |     0.614  |    0.6941 |   0.6516 |       1579 |          0.7934 |         0.742  |        0.7669 |            1004 |
| V1           | Val         |       0.5078 |      0.6667 |     0.5765 |          147 |         0.2432 |        0.4468 |       0.315  |            141 |      0.1674 |     0.6667 |    0.2676 |          57 |       0.9712 |      0.596  |     0.7387 |          906 |         0.6321 |        0.6518 |       0.6418 |            514 |     0.5484 |    0.5906 |   0.5687 |        403 |          0.7373 |         0.6573 |        0.695  |             286 |
| V1           | Test-RAF    |       0.4684 |      0.6852 |     0.5564 |          162 |         0.2462 |        0.5062 |       0.3313 |            160 |      0.1711 |     0.6081 |    0.2671 |          74 |       0.9652 |      0.5848 |     0.7283 |         1185 |         0.6392 |        0.6515 |       0.6453 |            680 |     0.5889 |    0.6444 |   0.6154 |        478 |          0.7049 |         0.6535 |        0.6782 |             329 |
| V1           | Test-FER    |       0.4801 |      0.1514 |     0.2302 |          958 |         0.0458 |        0.3243 |       0.0803 |            111 |      0.1759 |     0.2285 |    0.1988 |        1024 |       0.8598 |      0.3664 |     0.5138 |         1774 |         0.38   |        0.3698 |       0.3748 |           1233 |     0.3515 |    0.409  |   0.3781 |       1247 |          0.4242 |         0.6907 |        0.5256 |             831 |
| V2           | Train       |       0.9306 |      0.6971 |     0.7971 |          558 |         0.7113 |        0.9878 |       0.827  |            576 |      0.9023 |     0.8661 |    0.8838 |         224 |       0.9854 |      0.8725 |     0.9255 |         3866 |         0.8411 |        0.8796 |       0.8599 |           2010 |     0.8453 |    0.9721 |   0.9043 |       1579 |          0.9118 |         0.9472 |        0.9292 |            1004 |
| V2           | Val         |       0.819  |      0.585  |     0.6825 |          147 |         0.4439 |        0.617  |       0.5163 |            141 |      0.6383 |     0.5263 |    0.5769 |          57 |       0.9398 |      0.8444 |     0.8895 |          906 |         0.6767 |        0.7004 |       0.6883 |            514 |     0.6646 |    0.7965 |   0.7246 |        403 |          0.8014 |         0.7762 |        0.7886 |             286 |
| V2           | Test-RAF    |       0.7373 |      0.537  |     0.6214 |          162 |         0.376  |        0.5687 |       0.4527 |            160 |      0.6102 |     0.4865 |    0.5414 |          74 |       0.9491 |      0.8186 |     0.879  |         1185 |         0.7072 |        0.7353 |       0.721  |            680 |     0.6541 |    0.7992 |   0.7194 |        478 |          0.7708 |         0.7872 |        0.7789 |             329 |
| V2           | Test-FER    |       0.5144 |      0.1117 |     0.1835 |          958 |         0.0575 |        0.5495 |       0.1042 |            111 |      0.3459 |     0.0449 |    0.0795 |        1024 |       0.794  |      0.5541 |     0.6527 |         1774 |         0.4098 |        0.5028 |       0.4516 |           1233 |     0.3989 |    0.421  |   0.4097 |       1247 |          0.4082 |         0.84   |        0.5494 |             831 |
| Optuna-E1-T2 | Train       |       0.619  |      0.7133 |     0.6628 |          558 |         0.4739 |        0.3628 |       0.411  |            576 |      0.5549 |     0.4509 |    0.4975 |         224 |       0.8626 |      0.8055 |     0.8331 |         3866 |         0.5984 |        0.7279 |       0.6568 |           2010 |     0.6463 |    0.5972 |   0.6208 |       1579 |          0.6827 |         0.7052 |        0.6938 |            1004 |
| Optuna-E1-T2 | Val         |       0.5179 |      0.5918 |     0.5524 |          147 |         0.2812 |        0.1915 |       0.2278 |            141 |      0.4107 |     0.4035 |    0.4071 |          57 |       0.8383 |      0.8013 |     0.8194 |          906 |         0.5601 |        0.6984 |       0.6216 |            514 |     0.6088 |    0.5484 |   0.577  |        403 |          0.697  |         0.6434 |        0.6691 |             286 |
| Optuna-E1-T2 | Test-RAF    |       0.4876 |      0.6049 |     0.5399 |          162 |         0.2734 |        0.2188 |       0.2431 |            160 |      0.5397 |     0.4595 |    0.4964 |          74 |       0.8394 |      0.7848 |     0.8112 |         1185 |         0.5997 |        0.6985 |       0.6454 |            680 |     0.6199 |    0.5732 |   0.5957 |        478 |          0.6407 |         0.6505 |        0.6456 |             329 |
| Optuna-E1-T2 | Test-FER    |       0.416  |      0.1681 |     0.2394 |          958 |         0.1067 |        0.2162 |       0.1429 |            111 |      0.2162 |     0.0312 |    0.0546 |        1024 |       0.5931 |      0.5744 |     0.5836 |         1774 |         0.3062 |        0.485  |       0.3754 |           1233 |     0.3413 |    0.2646 |   0.2981 |       1247 |          0.3517 |         0.7533 |        0.4795 |             831 |

### E. ROC-AUC OvR por Clase
| Modelo       | Partición   |   Angry |   Disgust |   Fear |   Happy |   Neutral |    Sad |   Surprise |
|:-------------|:------------|--------:|----------:|-------:|--------:|----------:|-------:|-----------:|
| V1           | Train       |  0.9741 |    0.9196 | 0.9694 |  0.9556 |    0.9186 | 0.9239 |     0.9698 |
| V1           | Val         |  0.9093 |    0.8572 | 0.9039 |  0.9532 |    0.8981 | 0.8778 |     0.9419 |
| V1           | Test-RAF    |  0.9297 |    0.8582 | 0.8472 |  0.944  |    0.897  | 0.9076 |     0.9423 |
| V1           | Test-FER    |  0.7102 |    0.7444 | 0.5542 |  0.8525 |    0.7458 | 0.7168 |     0.8857 |
| V2           | Train       |  0.9752 |    0.9983 | 0.9819 |  0.9921 |    0.9836 | 0.9947 |     0.9951 |
| V2           | Val         |  0.9197 |    0.878  | 0.8439 |  0.9709 |    0.9231 | 0.9167 |     0.9535 |
| V2           | Test-RAF    |  0.9398 |    0.8324 | 0.8012 |  0.9673 |    0.9215 | 0.9334 |     0.9358 |
| V2           | Test-FER    |  0.6446 |    0.7492 | 0.4697 |  0.8775 |    0.775  | 0.7284 |     0.9094 |
| Optuna-E1-T2 | Train       |  0.948  |    0.8945 | 0.9173 |  0.9411 |    0.9064 | 0.9039 |     0.9497 |
| Optuna-E1-T2 | Val         |  0.9043 |    0.8096 | 0.8737 |  0.934  |    0.8818 | 0.8657 |     0.9265 |
| Optuna-E1-T2 | Test-RAF    |  0.9341 |    0.813  | 0.874  |  0.9222 |    0.8855 | 0.8815 |     0.9335 |
| Optuna-E1-T2 | Test-FER    |  0.6651 |    0.7577 | 0.5517 |  0.8069 |    0.7292 | 0.7026 |     0.8689 |

### F. Precision-Recall AP por Clase y AUC-PR Macro
| Modelo       | Partición   |   AUC-PR Macro |   Angry |   Disgust |   Fear |   Happy |   Neutral |    Sad |   Surprise |
|:-------------|:------------|---------------:|--------:|----------:|-------:|--------:|----------:|-------:|-----------:|
| V1           | Train       |         0.7643 |  0.8435 |    0.491  | 0.7205 |  0.9466 |    0.7328 | 0.7586 |     0.8572 |
| V1           | Val         |         0.6466 |  0.6804 |    0.3195 | 0.4711 |  0.9361 |    0.6861 | 0.6542 |     0.7791 |
| V1           | Test-RAF    |         0.6551 |  0.6784 |    0.3038 | 0.5383 |  0.9283 |    0.6809 | 0.6964 |     0.7598 |
| V1           | Test-FER    |         0.3711 |  0.3423 |    0.0578 | 0.1901 |  0.7217 |    0.3531 | 0.3342 |     0.5987 |
| V2           | Train       |         0.9556 |  0.9009 |    0.9766 | 0.9291 |  0.9898 |    0.9368 | 0.9777 |     0.9783 |
| V2           | Val         |         0.7395 |  0.7264 |    0.5337 | 0.5774 |  0.943  |    0.7589 | 0.7936 |     0.844  |
| V2           | Test-RAF    |         0.7056 |  0.7166 |    0.3959 | 0.4867 |  0.939  |    0.7781 | 0.8134 |     0.8094 |
| V2           | Test-FER    |         0.389  |  0.2957 |    0.0989 | 0.1558 |  0.7392 |    0.4227 | 0.3681 |     0.6423 |
| Optuna-E1-T2 | Train       |         0.6841 |  0.735  |    0.4177 | 0.5443 |  0.9274 |    0.6884 | 0.6945 |     0.7813 |
| Optuna-E1-T2 | Val         |         0.5874 |  0.5809 |    0.2236 | 0.4002 |  0.907  |    0.6442 | 0.62   |     0.7357 |
| Optuna-E1-T2 | Test-RAF    |         0.5948 |  0.5919 |    0.2    | 0.46   |  0.902  |    0.6413 | 0.6463 |     0.7225 |
| Optuna-E1-T2 | Test-FER    |         0.3374 |  0.2795 |    0.0796 | 0.1719 |  0.6355 |    0.3252 | 0.3078 |     0.562  |

---

## 1.6 Diagnóstico de la Excepción en `roc_auc_score`

### Diagnóstico Riguroso
En el código histórico del proyecto, la invocación de `roc_auc_score` sobre particiones con código previo provocaba fallos silenciados por bloques `try...except`. En la presente auditoría:

**No se pudo reproducir el fallo original; causa no determinada.**

### Ejemplo Sintético Ilustrativo
Como ilustración metodológica, cuando se evalúa un subconjunto o mini-lote donde al menos una de las 7 clases tiene 0 muestras en `y_true`, scikit-learn arroja la siguiente excepción de inconsistencia dimensional:

```text
ValueError: Number of classes in y_true not equal to the number of columns in 'y_score'
```

Asimismo, si se emplea `label_binarize` sobre un subconjunto con columnas idénticamente nulas, se emite una advertencia de indeterminación:
```text
UndefinedMetricWarning: Only one class is present in y_true. ROC AUC score is not defined in that case.
```
*Conclusión:* En la evaluación actual, al procesar las particiones completas con las 7 clases presentes y binarizadas, el cálculo se efectúa sin excepciones de forma determinista. Cualquier otro comportamiento anómalo histórico permanece formalmente clasificado como causa no determinada.

---

## 1.7 Matriz de Confusión de V2 Campeón en Test-FER (Conteos Crudos $7 \times 7$)

Matriz de confusión obtenida directamente de `results/preds/V2_Test-FER.npz` ($N = 7178$). Exportada a [results/confusion/V2_Test-FER_cm.csv](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/results/confusion/V2_Test-FER_cm.csv). Todas las sumas de fila y columna son generadas dinámicamente por código:

```text
               Pred_Angry  Pred_Disgust  Pred_Fear  Pred_Happy  Pred_Neutral  Pred_Sad  Pred_Surprise  Total Real
Real_Angry            107           257         23          36           174       174            187         958
Real_Disgust            2            61          2           7             7        24              8         111
Real_Fear              23           135         46          67           193       279            281        1024
Real_Happy             41           231         20         983           151        91            257        1774
Real_Neutral           13           169         12          66           620       189            164        1233
Real_Sad               17           189         18          50           333       525            115        1247
Real_Surprise           5            18         12          29            35        34            698         831
Total Pred            208          1060        133        1238          1513      1316           1710        7178
```
*(Nota de consistencia: La columna `Pred_Sad` suma exactamente 1316 muestras: 174 + 24 + 279 + 91 + 189 + 525 + 34 = 1316)*.

---

## 1.8 Curvas de Aprendizaje e Inventario de Figuras

### Curvas de Aprendizaje (Logs Históricos)
- **V2 Campeón (`verification_metrics.txt`):** 35 épocas completas. Mejor desempeño alcanzado en la época 32 (Val Acc: 0.7624).
- **Optuna-E1-T2 (Trial 2, Etapa 1) (`train_final_ascii.log`):** 14 épocas (detenido por patience=6). Mejor desempeño alcanzado en la época 8 (Val Acc: 0.6630).
- Gráfico consolidado generado en: `figures/learning_curves.png`.

### Inventario Completo de Figuras Generadas en `figures/`:
- `figures/learning_curves.png` (110,685 bytes)
- `figures/confusion_matrices/Optuna2_Test-FER_cm.png` (189,966 bytes)
- `figures/confusion_matrices/Optuna2_Test-RAF_cm.png` (166,879 bytes)
- `figures/confusion_matrices/Optuna2_Train_cm.png` (184,598 bytes)
- `figures/confusion_matrices/Optuna2_Val_cm.png` (164,192 bytes)
- `figures/confusion_matrices/V1_Test-FER_cm.png` (187,626 bytes)
- `figures/confusion_matrices/V1_Test-RAF_cm.png` (165,597 bytes)
- `figures/confusion_matrices/V1_Train_cm.png` (181,114 bytes)
- `figures/confusion_matrices/V1_Val_cm.png` (169,359 bytes)
- `figures/confusion_matrices/V2_Test-FER_cm.png` (186,779 bytes)
- `figures/confusion_matrices/V2_Test-RAF_cm.png` (168,496 bytes)
- `figures/confusion_matrices/V2_Train_cm.png` (163,100 bytes)
- `figures/confusion_matrices/V2_Val_cm.png` (168,090 bytes)
- `figures/roc_pr/Optuna2_Test-FER_roc_pr.png` (450,743 bytes)
- `figures/roc_pr/Optuna2_Test-RAF_roc_pr.png` (413,238 bytes)
- `figures/roc_pr/Optuna2_Train_roc_pr.png` (251,652 bytes)
- `figures/roc_pr/Optuna2_Val_roc_pr.png` (247,319 bytes)
- `figures/roc_pr/V1_Test-FER_roc_pr.png` (450,952 bytes)
- `figures/roc_pr/V1_Test-RAF_roc_pr.png` (379,085 bytes)
- `figures/roc_pr/V1_Train_roc_pr.png` (231,412 bytes)
- `figures/roc_pr/V1_Val_roc_pr.png` (236,942 bytes)
- `figures/roc_pr/V2_Test-FER_roc_pr.png` (453,610 bytes)
- `figures/roc_pr/V2_Test-RAF_roc_pr.png` (378,748 bytes)
- `figures/roc_pr/V2_Train_roc_pr.png` (151,401 bytes)
- `figures/roc_pr/V2_Val_roc_pr.png` (218,836 bytes)

---

## 1.9 Análisis Estadístico y Síntesis Rigurosa

1. **Prueba de McNemar e Hipótesis Evaluadas:**  
   La prueba de McNemar evalúa estrictamente diferencias en la tasa de error global (accuracy). La superioridad de V2 Campeón frente a V1 en RAF-DB Test ($c=619$ aciertos únicos de V2 vs $b=190$ de V1; $\chi^2_{	ext{corr}} = 226.4326$, $p = 9.04e-54$) y frente a Optuna-E1-T2 ($b=510$ vs $c=245$; $\chi^2_{	ext{corr}} = 92.3126$, $p = 2.75e-22$) confirma diferencias estadísticas significativas en la tasa de acierto. La diferencia en F1-Macro se sustenta de forma complementaria mediante los intervalos de confianza bootstrap estratificados, donde los intervalos de V2 ([0.6495, 0.6962]) no se solapan con los de V1 ([0.5274, 0.5638]) ni con los de Optuna-E1-T2 ([0.5453, 0.5906]).

2. **Estabilidad y Comportamiento del ROC-AUC:**  
   - El ROC-AUC macro de V2 Campeón en Test-RAF (0.9045, IC: [0.8910, 0.9173]) **no presenta una mejora estadísticamente distinguible** respecto a V1 (0.9037, IC: [0.8916, 0.9138]), exhibiendo intervalos de confianza con amplio solapamiento. De igual modo, en Test-FER los intervalos de ROC-AUC macro se solapan entre V1 ([0.7352, 0.7537]) y V2 ([0.7268, 0.7456]).
   - En el análisis por clase en Test-RAF, el ROC-AUC de V2 es inferior al de V1 en las clases Disgust (0.8324 vs 0.8582) y Fear (0.8012 vs 0.8472).
   - En el dominio externo (Test-FER), el ROC-AUC de Fear para V2 cae a 0.4697 (< 0.5), situándose por debajo del rendimiento de un clasificador aleatorio.
   - La brecha de ROC-AUC Macro entre Train y Test-RAF es de 0.0842 para V2, 0.0436 para V1 y 0.0310 para Optuna-E1-T2.

3. **Calibración y Desempeño Fuera de Dominio (Comportamiento In-Domain vs Out-of-Domain):**  
   - En particiones dentro de dominio (In-Domain), V2 exhibe consistentemente una **confianza media menor que su accuracy**: en Train (0.7458 vs 0.8943, brecha firmada -0.1484), en Val (0.7097 vs 0.7624, brecha firmada -0.0527) y en Test-RAF (0.7110 vs 0.7578, brecha firmada -0.0468).
   - Por el contrario, fuera de dominio (Out-of-Domain en Test-FER), la exactitud de V2 decae a 0.4235 mientras que la confianza media permanece en 0.6887, produciendo una brecha firmada de +0.2652 (mucho mayor) y un ECE de 0.2652 (frente a 0.0976 en V1 y 0.2222 en Optuna-E1-T2).
   - **Rótulo de Hipótesis Explicativas:**
     - [HIPÓTESIS 1]: La sub-confianza dentro de dominio en RAF-DB es inducida por la regularización de `label_smoothing=0.1`, que penaliza predicciones sobreconfiadas y comprime el techo de probabilidades máximas hacia $1 - lpha$.
     - [HIPÓTESIS 2]: La marcada sobreconfianza fuera de dominio en Test-FER (brecha de +0.2652) se origina porque las discrepancias visuales de dominio (baja resolución, condiciones no controladas de pose) degradan las características latentes sin activar incertidumbre en la capa softmax, manteniendo asignaciones de clase de alta certeza erróneas.
   - Optuna-E1-T2 logra la mejor calibración en Test-RAF (ECE = 0.0261, brecha firmada +0.0138) y la menor brecha de sobreajuste (0.0351 o 3.51% en accuracy), si bien a costa de un rendimiento absoluto inferior en prueba (67.14% vs 75.78%).
