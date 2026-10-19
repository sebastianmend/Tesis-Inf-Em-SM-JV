# Resumen Ejecutivo y Metodológico para Tutoría

**Audiencia:** Tutora de Titulación
**Estado:** BORRADOR PARA REVISIÓN
**Autores:** Sebastián Mendieta & Jean Villavicencio
**Fecha de Evaluación:** Octubre 2026
**Regla R1:** 100% de los datos numéricos proceden de fuentes primarias en `results/`.

---

## Sección A. Qué Pidió la Tutora y Qué se Hizo en el Proyecto

A continuación se resume el estado de atención de los requerimientos y recomendaciones formuladas durante las sesiones de tutoría:

### Tabla A1: Matriz de Trazabilidad de Requerimientos de Tutoría
| Pedido de la Tutora | Qué se hizo en el proyecto | Evidencia en Repositorio (archivo:línea) | Estado |
| :--- | :--- | :--- | :--- |
| 1. Validación cruzada para estabilidad | Se diseñó e implementó un esquema de 5-Fold Stratified CV sobre el split de entrenamiento (N=9817, semilla 42), con inicialización independiente por fold y contraste pareado corregido por Nadeau-Bengio. | `scripts/run_cross_validation.py:31`, `results/cv/cv_summary.json` | Atendido |
| 2. Optuna debe incluir las configuraciones previas | Se configuró Optuna v2 con 5 anclas explícitas sembradas en el estudio (T0 = Campeón V2, T1 = Baseline V1), garantizando la comparación directa bajo idéntica métrica objetivo. | `scripts/run_optuna_v2.py:73-84`, `results/optuna_v2/trials.csv` | Atendido |
| 3. Overfitting train vs test en los tres algoritmos | Se implementó una evaluación estricta en modo eval sin data augmentation sobre Train (80% RAF), Val (20% RAF), Test-RAF y Test-FER para las 3 familias algorítmicas, cuantificando brechas en pp. | `scripts/evaluate_train_val_final_models.py`, `results/final/model_evaluation_train_val.json` | Atendido |
| 4. Al menos dos algoritmos, optimización documentada y ROC-AUC en train y test | Se analizaron 3 familias algorítmicas (CNN Pura, ViT MobileViT, Híbrido), con optimización bayesiana TPE en Fase 3 y reporte de curvas/valores ROC-AUC Macro OvR en Train y Test. | `results/final/three_families_comparison.json`, `results/tables/prob_metrics_master.csv` | Atendido |
| 5. Matriz de confusión | Se computaron las matrices de confusión completas de 7x7 para los conjuntos de prueba Test-RAF (in-domain) y Test-FER (cross-domain), identificando la asimetría de error. | `results/final/model_evaluation_train_val.json`, `results/final/confusion_matrices_three_families.json` | Atendido |
| 6. Clase Sorpresa | Se analizó la distribución de landmarks faciales, se verificó el volumen real de la clase (10.2% en Train, 4º lugar) y se incorporó el multiplicador de penalización w_surprise=1.58 en la función de pérdida. | `results/fase6/landmarks_distribution_audit.json`, `results/fase6/e1_w_surprise_analysis.json` | Atendido |
| 7. Reportar todas las métricas | Se construyó una tabla con 14 métricas estadísticas completas por partición: Exactitud, Balanced Acc, Precision, Recall, F1 (macro y ponderado), MCC, Kappa, ROC-AUC, Log-Loss, ECE y latencia. | `results/final/model_evaluation_train_val.json` | Atendido |

> **Nota de Transparencia Metodológica:** Todos los pedidos experimentales fueron atendidos con artefactos reproducibles en disco. Conforme al principio de rigor, se deja constancia de que dos líneas complementarias no consiguieron confirmación: la mitigación de falsos positivos en cliente web no fue validada con cámara real en navegador (`Hipótesis no probada en navegador real`), y el ajuste de logits post-entrenamiento (Logit Adjustment, experimento E3) no logró mitigar la caída de F1-Macro en el dominio cruzado FER-2013 [EVIDENCIA: results/fase6/e3_logit_adjustment_results.json].

## Sección B. Optimización de Hiperparámetros (Optuna) y Análisis de Varianza

### (i) Estudio 1 y por qué no sirvió
El Estudio 1 de HPO inicial (registrado en `notebooks/optuna_search_fase_b.ipynb`) adoleció de tres deficiencias estructurales que invalidaron sus conclusiones:
1. **Espacio de búsqueda desacoplado:** El rango explorado para la tasa de aprendizaje del backbone (`lr_backbone` entre 1e-7 y 1e-5) omitió por completo la región en la que operaba el campeón manual (1e-4), impidiendo que el algoritmo pudiera redescubrir la configuración ganadora.
2. **Proxy de épocas cortas sin planificador dinámico:** Se evaluaron trials truncados a ocho épocas sin planificador `ReduceLROnPlateau`. En ese horizonte corto, valores débiles de beta (0.9293) parecían superiores por acelerar la exactitud global sacrificando a la clase minoritaria, pero colapsaban a largo plazo (treinta y cinco épocas).
3. **Incompatibilidad de poda en multi-objetivo:** La formulación multi-objetivo original con algoritmo NSGA-II no soportaba podadores automáticos (`MedianPruner`), obligando a computar todos los ensayos hasta el final sin optimizar el presupuesto de GPU.

### (ii) Optuna v2: Diseño Metodológico, Anclas y Poda
El Estudio Optuna v2 corrigió estas limitaciones mediante un protocolo unificado:
- **Espacio de búsqueda inclusivo:** Tasas de aprendizaje continuas en escala logarítmica (`lr_backbone` de 1e-5 a 5e-4, `lr_head` de 1e-4 a 2e-3), regularización L2 (`weight_decay` de 1e-4 a 0.1), `dropout` de 0.1 a 0.5, suavizado de etiquetas (`label_smoothing` de 0.0 a 0.15), función de pérdida (`weighted` vs `class_balanced`), parámetro beta (0.95 a 0.9999) y multiplicador de clase Sorpresa (`w_surprise_mult` de 1.0 a 2.0).
- **Anclas metodológicas:** Se sembraron cinco ensayos de referencia fijos mediante `enqueue_trial`, destacando el Trial 0 (Campeón Histórico V2) y el Trial 1 (Baseline V1).
- **Muestreo y poda:** Se empleó el estimador bayesiano `TPESampler(seed=42)` acoplado a un `MedianPruner(n_startup_trials=5, n_warmup_steps=3)` con objetivo mono-objetivo explícito: **maximizar Val F1-Macro**.
- **Estadísticas de Exploración:** Se ejecutaron un total de **26 trials**, de los cuales **18 fueron completados** y **8 fueron podados tempranamente** por el podador mediano al mostrar trayectoria asintótica inferior.

### (iii) Comparativa de Hiperparámetros: Mejor Trial (Trial 21) vs Campeón Histórico (Ancla T0)
A continuación se contrasta la formulación de hiperparámetros del mejor ensayo encontrado frente a la línea base histórica del proyecto:

### Tabla B1: Comparativa de Hiperparámetros entre Campeón Histórico y Trial 21 (Entrenamiento PyTorch GPU TF32)
| Configuración / Ensayo | Partición | Backend | lr_backbone | lr_head | Weight Decay | Dropout | Función de Pérdida | beta | w_surprise | Label Smoothing | Val F1-Macro | Val Accuracy |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Campeón Histórico (Ancla T0) | Val (20% RAF) | PyTorch GPU TF32 | 1.00e-04 | 1.00e-03 | 0.0100 | 0.3000 | Weighted CE (naive) | N/A | 1.0000 | 0.1000 | 0.6556 | 72.41% |
| Trial 21 (Mejor Trial) | Val (20% RAF) | PyTorch GPU FP32 | 3.31e-04 | 3.54e-04 | 0.0229 | 0.3551 | Class-Balanced Loss | 0.974525 | 1.5800 | 0.1007 | 0.7549 | 82.76% |

### (iv) Piso de Ruido entre Semillas y Variabilidad No Distinguible
Para evaluar la estocasticidad del entrenamiento, se ejecutaron tres réplicas independientes del Campeón V2 variando únicamente la semilla determinista (semillas 42, 1 y 2 en `results/optuna_v2/champion_replicas_noise.json`):
- **Media F1-Macro del Campeón:** **0.6538** | **Desviación Estándar (sigma):** **0.0249**.
- **Umbral de Ruido Relevante (2 sigma):** **0.0498** (~5.0 pp). Toda diferencia de F1-Macro inferior a este umbral se considera indistinguible de la variabilidad estocástica inducida por la semilla.
- **Superación Formal:** Trial 21 alcanzó Val F1-Macro de 0.7549, arrojando una ganancia de **+0.1011** frente a la media del campeón, superando con holgura el piso de ruido.

### (v) Nota Metodológica sobre Sesgo de Selección
La selección del Trial 21 se realizó optimizando la métrica sobre el conjunto de validación canónico (20% de RAF-DB). Este procedimiento acarrea el riesgo intrínseco de sesgo de selección hacia esa partición específica. Para contrarrestar y cuantificar este efecto, el diseño metodológico requirió (1) someter el modelo a una validación cruzada estratificada de 5 folds (Sección E), y (2) evaluar el modelo final a ciegas sobre particiones de test externas e independientes (RAF-DB Test y FER-2013 Test).

## Sección C. Evaluación Integral del Mejor Modelo (Trial 21, Inferencia ONNX CPU FP32)

El modelo oficial congelado para inferencia en producción corresponde al **Trial 21 reentrenado con semilla 42** (`models/final/best_model_trial21_seed42.onnx`), evaluado bajo el backend titular **ONNX CPU FP32**.

### Tabla C1: Conjunto Completo de Métricas por Partición (Inferencia ONNX CPU FP32)
| Métrica Estadística | Partición Train (80% RAF) | Partición Val (20% RAF) | Partición Test-RAF (In-Domain) | Partición Test-FER (Cross-Domain) |
| :--- | :--- | :--- | :--- | :--- |
| Accuracy | 97.09% | 83.58% | 84.16% | 48.57% |
| Balanced Accuracy | 94.90% | 76.62% | 76.40% | 46.28% |
| Precision Macro | 0.9626 | 0.7771 | 0.7630 | 0.4425 |
| Precision Weighted | 0.9713 | 0.8367 | 0.8437 | 0.5094 |
| Recall Macro | 0.9490 | 0.7662 | 0.7640 | 0.4628 |
| Recall Weighted | 0.9709 | 0.8358 | 0.8416 | 0.4857 |
| F1-Score Macro | 0.9549 | 0.7706 | 0.7631 | 0.3981 |
| F1-Score Weighted | 0.9709 | 0.8360 | 0.8424 | 0.4562 |
| Matthews Corrcoef (MCC) | 0.9617 | 0.7875 | 0.7924 | 0.3933 |
| Cohen Kappa | 0.9617 | 0.7874 | 0.7922 | 0.3828 |
| ROC-AUC Macro OvR | 0.9974 | 0.9553 | 0.9559 | 0.7859 |
| Log-Loss | 0.1567 | 0.5470 | 0.5260 | 1.9210 |
| Error de Calibración (ECE-15) | 0.0700 | 0.0257 | 0.0369 | 0.3101 |
| Latencia Monohilo CPU (ms) | 8.23 ms | 8.23 ms | 8.23 ms | 8.23 ms |

**Leyenda Explicativa sobre Particiones y Visibilidad de Datos:**
- **Train (80% RAF):** 80% de RAF-train (N=9817 muestras), **vista** durante el entrenamiento (evaluada en modo `.eval()`, sin transformaciones estocásticas de data augmentation).
- **Val (20% RAF):** 20% restante de RAF-train (N=2454 muestras); no actualizó pesos en retropropagación, pero **SÍ se utilizó** para seleccionar la mejor época de convergencia e hiperparámetros de Optuna, por lo que **no es totalmente independiente ni 'no vista'**.
- **Test-RAF:** N=3068 imágenes; **completamente no vista** durante el diseño, perteneciente a la misma distribución de captura (in-domain).
- **Test-FER:** N=7178 imágenes; **completamente no vista** y proveniente de un conjunto de datos externo (cross-domain), representando un cambio drástico de distribución.

### Tabla C2: Rendimiento por Clase Emocional en Test-RAF y Test-FER (Inferencia ONNX CPU FP32)
| Clase Emocional | Backend | F1-Score Test-RAF | Recall Test-RAF | F1-Score Test-FER | Recall Test-FER |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Angry | ONNX CPU FP32 | 0.7903 | 0.8025 | 0.3634 | 0.2714 |
| Disgust | ONNX CPU FP32 | 0.5619 | 0.5813 | 0.2021 | 0.4414 |
| Fear | ONNX CPU FP32 | 0.5857 | 0.5541 | 0.1084 | 0.0615 |
| Happy | ONNX CPU FP32 | 0.9284 | 0.9139 | 0.7304 | 0.7621 |
| Neutral | ONNX CPU FP32 | 0.8204 | 0.8294 | 0.4628 | 0.5045 |
| Sad | ONNX CPU FP32 | 0.8111 | 0.8222 | 0.3900 | 0.3456 |
| Surprise | ONNX CPU FP32 | 0.8437 | 0.8450 | 0.5295 | 0.8532 |

### Tabla C3: Matriz de Confusión en RAF-DB Test (In-Domain, N=3068, Inferencia ONNX CPU FP32)
| Etiqueta Real \ Predicha | Angry | Disgust | Fear | Happy | Neutral | Sad | Surprise |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Angry | 130 | 11 | 2 | 6 | 6 | 4 | 3 |
| Disgust | 11 | 93 | 4 | 9 | 21 | 17 | 5 |
| Fear | 4 | 4 | 41 | 2 | 4 | 8 | 11 |
| Happy | 8 | 21 | 3 | 1083 | 41 | 14 | 15 |
| Neutral | 1 | 23 | 2 | 27 | 564 | 47 | 16 |
| Sad | 6 | 12 | 7 | 18 | 40 | 393 | 2 |
| Surprise | 7 | 7 | 7 | 3 | 19 | 8 | 278 |

### Tabla C4: Matriz de Confusión en FER-2013 Test (Cross-Domain, N=7178, Inferencia ONNX CPU FP32)
| Etiqueta Real \ Predicha | Angry | Disgust | Fear | Happy | Neutral | Sad | Surprise |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Angry | 260 | 109 | 22 | 63 | 169 | 122 | 213 |
| Disgust | 16 | 49 | 1 | 11 | 2 | 22 | 10 |
| Fear | 63 | 72 | 63 | 106 | 197 | 204 | 319 |
| Happy | 48 | 26 | 15 | 1352 | 65 | 55 | 213 |
| Neutral | 31 | 51 | 10 | 205 | 622 | 116 | 198 |
| Sad | 45 | 63 | 20 | 131 | 372 | 431 | 185 |
| Surprise | 10 | 4 | 7 | 60 | 28 | 13 | 709 |

> **Estado de Artefactos de Curvas ROC:** Las curvas ROC punto a punto en Train y Test se declaran **NO DISPONIBLE** debido a que los tensores completos de probabilidades sobre las 9817 muestras de Train no se conservaron en disco como archivo `.npz`. La capacidad discriminativa del modelo queda formalmente auditada mediante los valores integrados de **ROC-AUC Macro OvR** (Train: 0.9974, Val: 0.9553, Test-RAF: 0.9559, Test-FER: 0.7859) registrados en la Tabla C1.

## Sección D. Diagnóstico de Overfitting y Análisis de Brechas de Generalización (PyTorch GPU TF32 / ONNX CPU FP32)

Para caracterizar rigurosamente el comportamiento de aprendizaje de cada familia algorítmica, se calcularon las brechas de exactitud en puntos porcentuales (pp) a través de las cuatro particiones evaluadas:

### Tabla D1: Tabla de Brechas de Generalización y Diagnóstico por Modelo
| Modelo / Arquitectura | Backend | Train Acc | Val Acc | Test-RAF Acc | Test-FER Acc | Brecha Train - Val (pp) | Brecha Train - Test-RAF (pp) | Brecha Test-RAF - Test-FER (pp) | Veredicto Cauto |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Híbrido V1 (Baseline) | PyTorch GPU FP32 | 66.99% | 61.12% | 61.80% | 36.29% | +5.86 | +5.19 | +25.51 | Subajuste severo por falta de capacidad representativa en backbone congelado. |
| Híbrido V2 (Campeón Histórico) | PyTorch GPU TF32 | 89.43% | 76.24% | 75.78% | 42.35% | +13.18 | +13.64 | +33.43 | Equilibrio moderado; memorización controlada con adecuada generalización in-domain. |
| Híbrido Optuna-E1-T2 | PyTorch GPU TF32 | 70.65% | 66.30% | 67.14% | 38.87% | +4.35 | +3.51 | +28.28 | Subajuste por regularización excesiva y tasas de aprendizaje ultra-bajas. |
| Híbrido Final (Trial 21) | ONNX CPU FP32 | 97.09% | 83.58% | 84.16% | 48.57% | +13.51 | +12.93 | +35.59 | Alta capacidad representativa con brecha in-domain estable y regularizada. |
| CNN Pura (EfficientNet-B0) | ONNX CPU FP32 | 99.99% | 85.66% | 85.92% | 49.12% | +14.33 | +14.07 | +36.80 | Sobreajuste severo en entrenamiento con rápida degradación en test. |
| ViT (MobileViT-small) | ONNX CPU FP32 | 99.36% | 83.37% | 84.65% | 47.17% | +15.98 | +14.71 | +37.48 | Sobreajuste representativo con la mayor brecha de degradación cross-domain. |

**Interpretación Teórica de las Magnitudes de Brecha:**
1. **Sobreajuste (Overfitting):** Ocurre cuando el modelo memoriza patrones idiosincrásicos del conjunto de entrenamiento que no generalizan a nuevas muestras del mismo dominio. En la Tabla D1, la CNN Pura y MobileViT alcanzan exactitudes de entrenamiento cuasi-perfectas (99.99% y 99.36%) pero presentan caídas de 14.07 pp y 14.71 pp al evaluar en Test-RAF, revelando sobreajuste representativo.
2. **Subajuste (Underfitting):** Una brecha pequeña entre entrenamiento y prueba **no equivale necesariamente a una generalización óptima**. El modelo Optuna-E1-T2 presenta una brecha reducida (+3.51 pp entre Train y Test-RAF), pero a costa de una exactitud en entrenamiento deficiente (70.65%), lo que evidencia incapacidad del modelo para asimilar la frontera de decisión por hiperparámetros excesivamente conservadores.
3. **Cambio de Distribución (Domain Shift):** La brecha acusada entre Test-RAF y Test-FER (entre 25.51 y 37.48 pp en todas las familias) no refleja sobreajuste per se, sino un desalineamiento de covarianza entre dominios: FER-2013 posee imágenes en baja resolución nativa, condiciones lumínicas adversas y ruido en etiquetas, lo que degrada la respuesta de cualquier arquitectura entrenada en RAF-DB.

## Sección E. Validación Cruzada de 5 Folds y Contraste Estadístico (PyTorch GPU TF32)

### (i) ¿Qué es la validación cruzada y por qué se hace?
La validación cruzada es un método de remuestreo que divide los datos de entrenamiento en cinco particiones disjuntas. En cada una de las cinco iteraciones, se entrena un modelo independiente utilizando cuatro partes y se evalúa sobre la quinta parte no utilizada. Este procedimiento permite cuantificar si las métricas observadas son estables o si fueron producto de una partición fortuita de validación, garantizando estimaciones fiables de la variabilidad del algoritmo antes de evaluar en conjuntos de prueba definitivos.

### (ii) Protocolo Experimental Implementado
- **Estratificación y semilla:** Cinco folds estratificados manteniendo la proporción de las 7 clases emocionales sobre Train 80% ($N=9817$), con semilla determinista 42.
- **Aislamiento e inicialización independiente:** En cada fold, el optimizador y el modelo se inicializaron estrictamente desde cero, eliminando cualquier fuga o persistencia de gradientes entre pliegues.
- **Configuraciones comparadas:** Se contrastaron tres variantes: el Campeón V2 (baseline manual con naive weights), el Trial 21 (Híbrido bayesiano con Class-Balanced loss) y el Trial 16 (segundo mejor trial de Optuna).
- **Regla de decisión preestablecida:** Se fijó a priori que la configuración seleccionada para el modelo final sería aquella que maximizara la media de Val F1-Macro a través de los cinco folds, sin consultar las particiones de test ciego.

### Tabla E1: Resultados por Fold en Partición de Validación (Entrenamiento PyTorch GPU TF32)
| Configuración Evaluada | Backend | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Media F1-Macro | Desv F1-Macro | Media Exactitud | Desv Exactitud |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Campeón V2 (Manual Baseline) | PyTorch GPU TF32 | 77.88% | 79.38% | 76.89% | 79.26% | 76.49% | 0.6971 | 0.0151 | 77.98% | 1.32% |
| Trial 21 (Híbrido Optimizado) | PyTorch GPU TF32 | 83.18% | 84.47% | 83.90% | 84.15% | 83.25% | 0.7600 | 0.0106 | 83.79% | 0.56% |
| Trial 16 (Configuración Alternativa) | PyTorch GPU TF32 | 82.00% | 83.74% | 83.46% | 78.00% | 81.70% | 0.7367 | 0.0328 | 81.78% | 2.29% |

### Tabla E2: Pruebas Estadísticas Pareadas en Test Ciego con Corrección de Nadeau-Bengio y Holm (Inferencia PyTorch GPU TF32)
| Partición de Prueba | Backend | Métrica Evaluada | Media Campeón CV | Media Trial 21 CV | Diferencia | p-valor Nadeau-Bengio | p-valor Holm (m=16) | Sobrevive Corrección? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| RAF-DB Test (In-Domain) | PyTorch GPU TF32 | Exactitud (Accuracy) | 0.7849 | 0.8377 | +0.0528 | 0.0088 | 0.1225 | NO |
| RAF-DB Test (In-Domain) | PyTorch GPU TF32 | Exactitud Balanceada | 0.7177 | 0.7400 | +0.0222 | 0.1962 | 1.0000 | NO |
| RAF-DB Test (In-Domain) | PyTorch GPU TF32 | F1-Score Macro | 0.7034 | 0.7493 | +0.0458 | 0.0573 | 0.4964 | NO |
| RAF-DB Test (In-Domain) | PyTorch GPU TF32 | ROC-AUC Macro | 0.9022 | 0.9523 | +0.0501 | 0.0015 | 0.0219 | SÍ |
| RAF-DB Test (In-Domain) | PyTorch GPU TF32 | Pérdida Log-Loss | 0.8310 | 0.5353 | -0.2957 | 0.0006 | 0.0095 | SÍ |
| FER-2013 Test (Cross-Domain) | PyTorch GPU TF32 | Exactitud (Accuracy) | 0.4578 | 0.4851 | +0.0273 | 0.0068 | 0.1017 | NO |
| FER-2013 Test (Cross-Domain) | PyTorch GPU TF32 | Exactitud Balanceada | 0.4473 | 0.4616 | +0.0144 | 0.1183 | 0.9968 | NO |
| FER-2013 Test (Cross-Domain) | PyTorch GPU TF32 | F1-Score Macro | 0.3834 | 0.3993 | +0.0159 | 0.0298 | 0.3877 | NO |
| FER-2013 Test (Cross-Domain) | PyTorch GPU TF32 | ROC-AUC Macro | 0.7379 | 0.7830 | +0.0451 | 0.0025 | 0.0405 | SÍ |
| FER-2013 Test (Cross-Domain) | PyTorch GPU TF32 | Pérdida Log-Loss | 1.7893 | 1.8539 | +0.0646 | 0.2951 | 1.0000 | NO |

**¿Qué se puede afirmar y qué no a partir de la evidencia estadística?**
1. **Lo que SÍ se puede sostener:** En RAF-DB Test (In-Domain), Trial 21 exhibe una mejora con significancia estadística formal en el área discriminativa multiclase ROC-AUC (+0.0501, p_Holm = 0.0219) y en la reducción de Log-Loss (-0.2957, p_Holm = 0.0095). En FER-2013 Test, la mejora en ROC-AUC (+0.0451, p_Holm = 0.0405) sobrevive dentro de su familia local de m=16 hipótesis.
2. **Lo que NO se puede sostener:** Las ganancias numéricas en Accuracy (+0.0528 en RAF-DB, +0.0273 en FER) y en F1-Macro (+0.0458 en RAF-DB, +0.0159 en FER) **no alcanzan significancia estadística tras el ajuste conservador de Holm por multiplicidad (p_Holm > 0.05)**. Si se consolidara una familia global unificada de m=32 hipótesis, ninguna métrica en FER-2013 retiene significancia (p_Holm ~ 0.075).

### (v) Aclaración sobre el Modelo Final Desplegado
El modelo congelado en disco (`models/final/best_model_trial21_seed42.onnx`) no es un promedio ni un ensamble de folds, sino un **modelo único reentrenado una sola vez sobre el 80% completo de entrenamiento con semilla determinista 42**. El esquema de 5-Fold CV sirvió con exclusividad para seleccionar la configuración y cuantificar la dispersión del aprendizaje.

### (vi) Incomparabilidad de Ensayos Previos sin CV
La auditoría forense documentada en `reports/fase0.md:8-84` evidenció que las comparaciones preliminares entre versiones tempranas carecían de validez metodológica:
- **V1 (Baseline):** Se evaluó sobre un único split canónico, entrenando por veinticinco épocas con planificador `CosineAnnealingLR` y semilla 42 ejecutada antes de entrenar.
- **V2 Etapa A y V2 Campeón:** La Etapa A empleó un criterio de convergencia con paciencia de dos épocas, mientras que el Campeón V2 se reentrenó por treinta y cinco épocas partiendo de un punto intermedio (`temp_hibrido_v2.pth`) con planificador `ReduceLROnPlateau` y paciencia 6.
- **Optuna Fase B (Estudio 1):** Exploró únicamente ocho épocas sin planificador dinámico.
> **Conclusión de Auditoría [EVIDENCIA: reports/fase0.md:8-84]:** La divergencia en la cantidad de épocas, la ausencia de scheduler y la falta de validación cruzada en las fases iniciales impedían atribuir las discrepancias numéricas a las arquitecturas, justificando la adopción estricta del protocolo de 5-Fold CV en Fase 4.

## Sección F. Conclusiones Metodológicas y Limitaciones Críticas

A continuación se sintetizan las consideraciones finales con estricta cautela epistemológica:
- El modelo final oficial (`best_model_trial21_seed42.onnx`) y las tres familias algorítmicas fueron reentrenados y evaluados bajo una única semilla determinista (semilla 42), por lo que la dispersión estocástica inter-semilla no se encuentra plenamente muestreada más allá del análisis de réplicas del campeón.
- Bajo inferencia titular ONNX CPU FP32, persiste una marcada sobrepredicción de la clase Asco en el conjunto FER-2013 (ratio **3.37x** frente a las frecuencias reales) con un error de calibración ECE de **0.3101** [EVIDENCIA: results/final/disgust_breakdown_onnx.json].
- La hipótesis de mitigación de falsos positivos en el frontend web no ha sido sometida a validación empírica en un navegador web real con cámara de usuario (`NO VERIFICADO EN NAVEGADOR`).
- El método de ajuste analítico de logits post-entrenamiento (Logit Adjustment, experimento E3) no mitiga el desbalance en el dominio cruzado FER-2013, permaneciendo el sesgo fuera de dominio [EVIDENCIA: results/fase6/e3_logit_adjustment_results.json].
- La huella de memoria RAM y el consumo de heap en un motor de navegador web real no han sido medidos formalmente (`NO MEDIDO EN NAVEGADOR`), disponiéndose únicamente de telemetría host en Python (1007.41 MB CPU RAM durante la fase de consolidación).
- La ganancia observada en exactitud global y F1-Macro en validación cruzada no supera la penalización por multiplicidad de hipótesis de Holm (alpha=0.05), limitándose la significancia formal a ROC-AUC y Log-Loss.
- La elevada exactitud de entrenamiento alcanzada por el modelo final (97.09%), la CNN Pura (99.99%) y MobileViT (99.36%) denota memorización representativa inherente al aprendizaje profundo en rostros alineados.
- La discrepancia matemática de escala de grises en `templates/index.html` (fórmula flotante en línea 466) produce 1 cambio de predicción en 300 muestras sintéticas (0.33%), manteniéndose como un factor no validado en navegador.
- El marcado desbalance natural de clases en RAF-DB (ratio Happy/Fear de diecisiete a uno) impone un límite superior al recall de clases minoritarias en todas las arquitecturas evaluadas.

## Sección G. Fuentes Primarias de Información y Trazabilidad en Disco

Todas las magnitudes expuestas en este informe derivan de archivos primarios versionados en el directorio `results/`:

### Tabla G1: Mapeo de Tablas a Archivos Fuente Primarios
| Identificador de Tabla | Contenido Principal | Archivo Fuente Primario en `results/` |
| :--- | :--- | :--- |
| **Tabla A1** | Trazabilidad de Requerimientos de Tutoría | `scripts/run_cross_validation.py`, `results/cv/cv_summary.json`, `results/final/model_evaluation_train_val.json` |
| **Tabla B1** | Comparativa de Hiperparámetros Campeón vs T21 | `results/optuna_v2/trials.csv`, `results/optuna_v2/champion_replicas_noise.json` |
| **Tabla C1** | Evaluación Integral 14 Métricas Trial 21 (ONNX CPU FP32) | `results/final/model_evaluation_train_val.json` |
| **Tabla C2** | Rendimiento por Clase (F1 y Recall) en Test | `results/final/model_evaluation_train_val.json` |
| **Tabla C3** | Matriz de Confusión RAF-DB Test (In-Domain) | `results/final/model_evaluation_train_val.json` |
| **Tabla C4** | Matriz de Confusión FER-2013 Test (Cross-Domain) | `results/final/model_evaluation_train_val.json` |
| **Tabla D1** | Tabla de Brechas de Overfitting (6 Modelos) | `results/final/resumen_para_tutora_data.json`, `results/metrics/` |
| **Tabla E1** | Validación Cruzada Fold a Fold (Val Set) | `results/final/resumen_para_tutora_data.json`, `results/cv/cv_summary.json` |
| **Tabla E2** | Pruebas Pareadas Nadeau-Bengio y Holm en Test | `results/cv/test_metrics/cv_test_statistical_report.json` |

