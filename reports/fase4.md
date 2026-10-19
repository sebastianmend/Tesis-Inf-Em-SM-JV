# Fase 4: Validación Cruzada de 5 Folds y Pruebas Estadísticas Nadeau-Bengio

**Estado:** BORRADOR PARA REVISIÓN
**Regla R1:** Datos extraídos de `results/cv/test_metrics/cv_test_statistical_report.json`, `results/tables/prob_metrics_master.csv` y `results/final/final_model_statistical_tests.json`.

## 1. Validación Cruzada de 5 Folds (Protocolo Canónico)

- Se ejecutaron 5 folds estratificados con semilla determinista 42.
- **Nota Metodológica B2:** Las pruebas se evaluaron sobre conjuntos de test fijos y externos (RAF-DB Test N=3068 y FER-2013 Test N=7178). La corrección de Nadeau-Bengio ($1/K + n_{test}/n_{train}$) captura exclusivamente la variabilidad inducida por el reentrenamiento en los distintos folds de train.
- **Aclaración sobre Corrección por Multiplicidad (Holm) (Bloque E6):** La corrección de Holm se estructuró originalmente sobre **dos familias separadas de $m=16$ contrastes cada una** (una familia para RAF-DB y otra para FER-2013).
- **Nota de Rigor:** Si se consolidara una **única familia global combinada de $m=32$ contrastes**, la métrica FER ROC-AUC ($p_{\text{NB}} = 0.0025$) se evaluaría bajo un umbral corregido de $p_{\text{Holm}} \approx 0.075$, por lo que **no sobreviviría a la significancia estadística estricta de $\alpha = 0.05$**.

### 1.1 Tabla Completa de 16 Pruebas Estadísticas en RAF-DB Test (In-Domain) (Reentrenamiento 5-Folds PyTorch GPU e Inferencia PyTorch GPU TF32)
| Métrica | Media Campeón CV | Media Modelo Final CV | Diferencia | IC 95% NB | t Pareado | t_NB | p_NB | p_Holm (m=16) | Sobrevive? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Accuracy | 0.7849 | 0.8377 | +0.0528 | [+0.0222, +0.0834] | 7.176 | 4.784 | 0.0088 | 0.1225 | NO |
| Balanced Accuracy | 0.7177 | 0.7400 | +0.0222 | [-0.0176, +0.0621] | 2.324 | 1.549 | 0.1962 | 1.0000 | NO |
| F1-Macro | 0.7034 | 0.7493 | +0.0458 | [-0.0023, +0.0940] | 3.966 | 2.644 | 0.0573 | 0.4964 | NO |
| F1-Weighted | 0.7890 | 0.8362 | +0.0472 | [+0.0180, +0.0764] | 6.727 | 4.484 | 0.0110 | 0.1424 | NO |
| ROC-AUC Macro | 0.9022 | 0.9523 | +0.0501 | [+0.0323, +0.0679] | 11.698 | 7.798 | 0.0015 | 0.0219 | SÍ |
| Log-Loss | 0.8310 | 0.5353 | -0.2957 | [-0.3791, -0.2123] | -14.773 | -9.849 | 0.0006 | 0.0095 | SÍ |
| Disgust F1 | 0.4893 | 0.5300 | +0.0407 | [-0.0559, +0.1373] | 1.754 | 1.169 | 0.3073 | 1.0000 | NO |
| Disgust Precision | 0.4655 | 0.5686 | +0.1031 | [+0.0297, +0.1764] | 5.853 | 3.902 | 0.0175 | 0.2101 | NO |
| Disgust Recall | 0.5200 | 0.5025 | -0.0175 | [-0.1513, +0.1163] | -0.545 | -0.363 | 0.7350 | 1.0000 | NO |
| Disgust Pred/Real Ratio | 1.1250 | 0.8850 | -0.2400 | [-0.5214, +0.0414] | -3.552 | -2.368 | 0.0770 | 0.5388 | NO |
| Surprise F1 | 0.7812 | 0.8358 | +0.0546 | [+0.0130, +0.0962] | 5.463 | 3.642 | 0.0219 | 0.2412 | NO |
| Surprise Precision | 0.7544 | 0.8217 | +0.0673 | [-0.0024, +0.1370] | 4.022 | 2.681 | 0.0552 | 0.4964 | NO |
| Surprise Recall | 0.8122 | 0.8529 | +0.0407 | [+0.0024, +0.0790] | 4.427 | 2.952 | 0.0419 | 0.4190 | NO |
| Surprise Pred/Real Ratio | 1.0796 | 1.0413 | -0.0383 | [-0.1517, +0.0751] | -1.406 | -0.938 | 0.4015 | 1.0000 | NO |
| Tasa Neutral->Disgust | 0.0441 | 0.0285 | -0.0156 | [-0.0515, +0.0204] | -1.806 | -1.204 | 0.2950 | 1.0000 | NO |
| Tasa Neutral->Surprise | 0.0441 | 0.0321 | -0.0121 | [-0.0455, +0.0213] | -1.504 | -1.002 | 0.3729 | 1.0000 | NO |

### 1.1 Tabla Completa de 16 Pruebas Estadísticas en FER-2013 Test (Cross-Domain) (Reentrenamiento 5-Folds PyTorch GPU e Inferencia PyTorch GPU TF32)
| Métrica | Media Campeón CV | Media Modelo Final CV | Diferencia | IC 95% NB | t Pareado | t_NB | p_NB | p_Holm (m=16) | Sobrevive? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Accuracy | 0.4578 | 0.4851 | +0.0273 | [+0.0126, +0.0420] | 7.715 | 5.143 | 0.0068 | 0.1017 | NO |
| Balanced Accuracy | 0.4473 | 0.4616 | +0.0144 | [-0.0057, +0.0345] | 2.976 | 1.984 | 0.1183 | 0.9968 | NO |
| F1-Macro | 0.3834 | 0.3993 | +0.0159 | [+0.0025, +0.0293] | 4.956 | 3.304 | 0.0298 | 0.3877 | NO |
| F1-Weighted | 0.4441 | 0.4595 | +0.0154 | [-0.0008, +0.0315] | 3.957 | 2.638 | 0.0577 | 0.6681 | NO |
| ROC-AUC Macro | 0.7379 | 0.7830 | +0.0451 | [+0.0265, +0.0637] | 10.104 | 6.736 | 0.0025 | 0.0405 | SÍ |
| Log-Loss | 1.7893 | 1.8539 | +0.0646 | [-0.0844, +0.2135] | 1.805 | 1.204 | 0.2951 | 1.0000 | NO |
| Disgust F1 | 0.1470 | 0.1777 | +0.0306 | [-0.0110, +0.0723] | 3.062 | 2.041 | 0.1108 | 0.9968 | NO |
| Disgust Precision | 0.0875 | 0.1122 | +0.0247 | [-0.0067, +0.0560] | 3.279 | 2.186 | 0.0941 | 0.9411 | NO |
| Disgust Recall | 0.4667 | 0.4414 | -0.0252 | [-0.1336, +0.0831] | -0.970 | -0.646 | 0.5533 | 1.0000 | NO |
| Disgust Pred/Real Ratio | 5.4000 | 4.0342 | -1.3658 | [-2.7848, +0.0532] | -4.008 | -2.672 | 0.0557 | 0.6681 | NO |
| Surprise F1 | 0.5506 | 0.5565 | +0.0059 | [-0.0431, +0.0549] | 0.500 | 0.333 | 0.7558 | 1.0000 | NO |
| Surprise Precision | 0.4177 | 0.4203 | +0.0026 | [-0.0690, +0.0743] | 0.153 | 0.102 | 0.9235 | 1.0000 | NO |
| Surprise Recall | 0.8116 | 0.8253 | +0.0137 | [-0.0467, +0.0742] | 0.945 | 0.630 | 0.5628 | 1.0000 | NO |
| Surprise Pred/Real Ratio | 1.9526 | 1.9680 | +0.0154 | [-0.4244, +0.4552] | 0.146 | 0.097 | 0.9272 | 1.0000 | NO |
| Tasa Neutral->Disgust | 0.0774 | 0.0474 | -0.0300 | [-0.0526, -0.0074] | -5.534 | -3.689 | 0.0210 | 0.2944 | NO |
| Tasa Neutral->Surprise | 0.1382 | 0.1380 | -0.0002 | [-0.0538, +0.0535] | -0.013 | -0.008 | 0.9937 | 1.0000 | NO |

## 2. Comparación Inferencial del Modelo Final vs Campeón Histórico (Inferencia ONNX CPU FP32)

| Partición | Exactitud Oficial | Intervalo de Confianza Bootstrap 95% (B=1000) | Aciertos Solo Modelo Final (b) | Aciertos Solo Campeón Histórico (c) | McNemar Chi2 | p-valor McNemar |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RAF-DB Test (In-Domain)** | **84.16%** | **[82.89%, 85.46%]** | 401 | 144 | 120.25 | < 0.0001 |
| **FER-2013 Test (Cross-Domain)** | **48.57%** | **[47.38%, 49.72%]** | 1001 | 555 | 127.27 | < 0.0001 |

## 3. Métricas de Probabilidad y Calibración por Modelo
| Modelo / Partición | Backend | Log-Loss | ROC-AUC Macro | PR-AUC Macro | ECE-15 | Brier Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Campeón Histórico (V2 Baseline) (FER-2013 Test (Cross-Domain)) | PyTorch GPU TF32 | 2.1497 | 0.7362 | 0.3890 | 0.2652 | 0.8583 |
| Campeón Histórico (V2 Baseline) (RAF-DB Test (In-Domain)) | PyTorch GPU TF32 | 0.8633 | 0.9045 | 0.7056 | 0.1001 | 0.3856 |
| Campeón (5-Fold CV) (FER-2013 Test (Cross-Domain)) | PyTorch GPU TF32 | 1.7893 ± 0.0347 | 0.7379 ± 0.0064 | 0.3817 | 0.2095 | 0.7879 |
| Campeón (5-Fold CV) (RAF-DB Test (In-Domain)) | PyTorch GPU TF32 | 0.8310 ± 0.0385 | 0.9022 ± 0.0056 | 0.7369 | 0.1230 | 0.3644 |
| Trial 21 (5-Fold CV) (FER-2013 Test (Cross-Domain)) | PyTorch GPU TF32 | 1.8539 ± 0.0550 | 0.7830 ± 0.0053 | 0.4176 | 0.2995 | 0.7876 |
| Trial 21 (5-Fold CV) (RAF-DB Test (In-Domain)) | PyTorch GPU TF32 | 0.5353 ± 0.0091 | 0.9523 ± 0.0060 | 0.7979 | 0.0425 | 0.2445 |
| Modelo Final (PyTorch Seed 42) (FER-2013 Test (Cross-Domain)) | PyTorch GPU TF32 | 1.9209 | 0.7859 | 0.4206 | 0.3099 | 0.8010 |
| Modelo Final (PyTorch Seed 42) (RAF-DB Test (In-Domain)) | PyTorch GPU TF32 | 0.5260 | 0.9559 | 0.8074 | 0.0363 | 0.2405 |
| Modelo Final (ONNX CPU) (FER-2013 Test (Cross-Domain)) | ONNX CPU FP32 | 1.9210 | 0.7859 | 0.4206 | 0.3101 | 0.8010 |
| Modelo Final (ONNX CPU) (RAF-DB Test (In-Domain)) | ONNX CPU FP32 | 0.5260 | 0.9559 | 0.8074 | 0.0369 | 0.2405 |
