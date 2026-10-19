# Changelog del Modelo y Preprocesamiento

Historial técnico de versiones del modelo neuronal de Reconocimiento de Expresiones Faciales (FER) y transformaciones de preprocesamiento en el proyecto de titulación.

---

## [Versión 3.0.0 - Modelo Definitivo Trial 21 (Híbrido V2 Retitulado)] - 2026-10-13

### Arquitectura y Entrenamiento
- **Configuración Ganadora de CV:** Seleccionado bajo la Regla 4.6 en Validación Cruzada Estratificada de 5 Folds (`mean_f1_macro` = 0.7303 vs Campeón = 0.6756, $\Delta = +5.47\text{ pp}$, $p = 0.0079$).
- **Optimizador:** AdamW desacoplado con dos grupos diferenciados:
  - Backbone `features` (EfficientNet-B0 preentrenado en ImageNet-1K): $\text{lr} = 3.504 \times 10^{-4}$.
  - Cabeza Adaptativa (Positional Encoding aprendible + Transformer Encoder de 1 capa + Clasificador lineal con Dropout $p = 0.3606$): $\text{lr} = 2.015 \times 10^{-4}$.
  - Weight Decay desacoplado: $\lambda = 0.0229$.
- **Función de Pérdida:** *Class-Balanced Loss* (Cui et al., 2019) estricta calculada sobre los conteos reales del particionamiento train ($N=9817$):
  - Parámetro de volumen efectivo: $\beta = 0.974525$.
  - Multiplicador de clase minoritaria Sorpresa: $w_{\text{Surprise}} = 1.57997$.
  - Suavizado de etiquetas (*Label Smoothing*): $\alpha = 0.10$.
- **Control de Convergencia:** Scheduler `ReduceLROnPlateau` ($\text{factor} = 0.5$, $\text{patience} = 2$ sobre val acc) con parada temprana (*Early Stopping*) con paciencia de 5 épocas. Mejor época alcanzada: Época 19.

### Rendimiento General
- **RAF-DB Test (Dominio Canónico, $N=3068$):** Accuracy **$82.69\%$** | F1-Macro **$0.7408$**. Precisión de Asco: **$54.25\%$** (vs 37.60% en V2 histórico).
- **FER-2013 Test (Estrés Fuera de Dominio, $N=7178$):** Accuracy **$48.76\%$** | F1-Macro **$0.3923$** (vs 42.35% / 0.3472 en V2 histórico).

### Corrección de Paridad de Preprocesamiento JS
- **Problema Detectado:** Discrepancia máxima en tensores de hasta $0.0087$ debida a la conversión a gris en JavaScript mediante aritmética de coma flotante (`0.299*R + 0.587*G + 0.114*B`) frente a la aritmética entera con redondeo a 16 bits de Pillow en C (`Image.convert("L")`).
- **Solución Implementada:** Se verificó empíricamente con $100\%$ de coincidencia en $10,000$ muestras que Pillow utiliza:
  $$\text{Gray} = (19595 \cdot R + 38470 \cdot G + 7471 \cdot B + 32768) \gg 16$$
- **Resultado de Paridad:** Error en tensores disminuyó a $\le 10^{-4}$ y concordancia de clasificación en $100\%$ de las muestras.

---

## [Versión 2.0.0 - Campeón V2 Manual] - 2026-09-03

### Características
- **Arquitectura:** EfficientNet-B0 + Positional Encoding aprendible + Transformer Encoder (1 capa, 8 cabezas, $d=1280$) + Cabeza Lineal (Dropout $p = 0.30$).
- **Pesos de Pérdida:** Weighted CrossEntropyLoss con ponderación ingenua calculada sobre conteos no normalizados.
- **Entrenamiento:** Split único 80/20 (semilla 42), Etapa A (congelado) + Etapa B (fine-tuning completo, mejor época 32).
- **Rendimiento:** RAF-Test Acc $75.78\%$ | F1-Macro $0.6734$. FER-Test Acc $42.35\%$ | F1-Macro $0.3472$.
- **Limitaciones Identificadas:** Sesgo severo de sobre-predicción en Asco (precisión en test de apenas $37.60\%$, ratio predicciones/reales de $1.513$) y Sorpresa dependiente de la apertura bucal.

---

## [Versión 1.0.0 - Baseline Híbrido V1] - Histórico

### Características
- **Arquitectura:** EfficientNet-B0 con Transformer Encoder sin Positional Encoding aprendible.
- **Entrenamiento:** Backbone congelado sin fine-tuning discriminativo.
- **Rendimiento:** RAF-Test Acc $61.80\%$, FER-Test Acc $36.29\%$.
- **Estado:** Obsoleto.
