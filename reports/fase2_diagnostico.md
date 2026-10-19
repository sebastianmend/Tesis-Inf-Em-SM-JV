# Informe de Diagnóstico Crítico: Flujos de Error, Confianza y Oclusión en Asco y Sorpresa (Fase 2)

**Autor:** Equipo de Investigación / Tesistas  
**Dataset Principal:** RAF-DB Test ($N = 3\,068$) y FER-2013 Test ($N = 7\,178$)  
**Modelos Analizados:** V1 (Baseline Inicial), V2 (Campeón Histórico) y Optuna-E1-T2  
**Origen de Datos:** `results/fase2/diagnostico_flujos_error.json` y `results/fase2/occlusion_test_results.json`

---

## 1. Contexto y Objetivos del Diagnóstico

Durante el despliegue del sistema en Edge Computing (interfaz web de entrevista asistida), se observaron empíricamente dos anomalías cualitativas persistentes:
1. **Síntoma 1 ("Cara Neutral $\to$ Asco"):** Candidatos con rostro en reposo o inexpresivo son clasificados con frecuencia anómala como *Asco* (Disgust).
2. **Síntoma 2 ("Hablar $\to$ Sorpresa"):** Durante la formulación de respuestas verbales, la apertura natural de la boca dispara erróneamente la emoción *Sorpresa* (Surprise).

El objetivo de esta fase es diagnosticar rigurosamente si estos comportamientos provienen de desbalances de probabilidad, márgenes estrechos de decisión, flujos patológicos de confusión entre clases específicas o sesgos locales de la arquitectura visual.

---

## 2. Flujos de Error y Sobrerrepresentación (Fase 2.1)

A partir de los archivos consolidados en `results/preds/` para las 3 configuraciones base evaluadas en RAF-DB Test ($N = 3\,068$), se analizan los volúmenes de soporte real frente a predicción efectiva:

### 2.1 Comparación de Balance y Sobrerrepresentación en Test-RAF

| Modelo | Emoción | Soporte Real | Predicciones | Razón Pred/Real | Verdaderos Positivos | Falsos Positivos | Falsos Negativos | Precisión | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V1** | **Asco (Disgust)** | 160 | 329 | **2.056** | 81 | 248 | 79 | 24.62% | 50.62% | 0.3313 |
| **V1** | **Sorpresa** | 329 | 437 | **1.328** | 227 | 210 | 102 | 51.95% | 68.99% | 0.5927 |
| **V2** | **Asco (Disgust)** | 160 | 242 | **1.513** | 91 | 151 | 69 | 37.60% | 56.88% | 0.4527 |
| **V2** | **Sorpresa** | 329 | 336 | **1.021** | 259 | 77 | 70 | 77.08% | 78.72% | 0.7789 |
| **Optuna-E1-T2** | **Asco (Disgust)** | 160 | 45 | **0.281** | 25 | 20 | 135 | 55.56% | 15.62% | 0.2439 |
| **Optuna-E1-T2** | **Sorpresa** | 329 | 363 | **1.103** | 244 | 119 | 85 | 67.22% | 74.16% | 0.7052 |

#### Análisis de los Flujos de Falsos Positivos:
- En **V1**, Asco se predice más del doble de las veces que su presencia real (razón $2.056$). De los $248$ falsos positivos de Asco, el **$39.11\%$** ($97$ muestras) provinieron de rostros felices (*Happy*), el **$28.23\%$** ($70$ muestras) de rostros neutrales (*Neutral*) y el **$17.34\%$** ($43$ muestras) de rostros tristes (*Sad*).
- En **V2**, aunque la razón baja a $1.513$, se producen $151$ falsos positivos de Asco. De ellos, el **$29.80\%$** ($45$) son rostros felices, el **$25.17\%$** ($38$) son rostros neutrales, el **$21.19\%$** ($32$) son tristes y el **$17.22\%$** ($26$) son enojados.
- De los errores que comete el modelo V2 sobre rostros verdaderamente **Neutrales** ($180$ confusiones en total):
  - $99$ casos ($55.00\%$) se confunden con *Tristeza*.
  - **$38$ casos ($21.11\%$) se confunden patológicamente con *Asco*** (confirmando cuantitativamente el Síntoma 1).
  - $21$ casos ($11.67\%$) se confunden con *Sorpresa*.
  - $18$ casos ($10.00\%$) se confunden con *Felicidad*.
- En **Optuna-E1-T2**, el desbalance se invirtió hacia el sub-ajuste severo: solo predijo $45$ veces Asco (razón $0.281$), colapsando el recall al $15.62\%$.

---

## 3. Distribución de Confianza y Márgenes de Decisión (Fase 2.2)

Se analizó la distribución de la certeza del modelo mediante la probabilidad máxima asignada ($\max P$) y el margen de separación entre la predicción ganadora y la segunda opción ($Margin = P_{\text{top1}} - P_{\text{top2}}$):

| Modelo | Emoción | Confianza Media ($\bar{P}_{\text{top1}}$) | Margen Medio ($\bar{M}$) | % Muestras con Margen Bajo ($< 0.2$) | Margen Medio en Falsos Positivos | % FP con Margen Bajo ($< 0.2$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **V1** | **Asco (Disgust)** | 0.5361 | 0.3014 | 43.16% | 0.2281 | 54.84% |
| **V1** | **Sorpresa** | 0.6558 | 0.4852 | 19.45% | 0.3205 | 39.05% |
| **V2** | **Asco (Disgust)** | 0.7508 | 0.6037 | 19.42% | 0.5225 | **25.17%** |
| **V2** | **Sorpresa** | 0.7964 | 0.6861 | 9.82% | 0.4789 | **22.08%** |

#### Conclusión Diagnóstica de Confianza:
En el modelo V2, a diferencia de V1, **la gran mayoría de los falsos positivos de Asco y Sorpresa no son producto de indecisión**:
- Solo el $25.17\%$ de los falsos positivos de Asco en V2 tienen un margen $< 0.2$, mientras que el margen promedio de estos errores es alto ($0.5225$).
- Esto implica que un **filtro simple por umbral de confianza o margen no resuelve la sobre-predicción de Asco sin destruir drásticamente el recall legítimo**. El modelo se equivoca con convicción probabilística debido a la correlación espuria de rasgos faciales.

---

## 4. Prueba de Oclusión Facial (Fase 2.3 — Hipótesis de la Boca Abierta)

Para evaluar si la sobre-predicción de *Sorpresa* está impulsada causalmente por la región bucal (hipótesis de que hablar abre la boca e induce la clasificación), se sometieron las $3\,068$ imágenes de RAF-DB Test a 4 condiciones de oclusión uniforme (enmascaramiento con el valor medio post-normalización $= 0.0$):
1. **Línea Base (`none`):** Imagen completa sin alterar.
2. **Franja Inferior (`bottom`):** Filas 150 a 224 tapadas (región de la boca y mentón).
3. **Franja Central (`middle`):** Filas 75 a 150 tapadas (región de la nariz y ojos).
4. **Franja Superior (`top`):** Filas 0 a 75 tapadas (región de la frente y cejas).

### 4.1 Resultados Cuantitativos de Oclusión

| Condición de Oclusión | Accuracy Global | Sorpresa: Recall | Sorpresa: Razón Pred/Real | Sorpresa: F1-Score | Asco: Recall | Asco: Razón Pred/Real | Predicciones de Sorpresa | Predicciones de Asco |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Línea Base (`none`)** | **75.75%** | **78.72%** | **1.021** | **0.7789** | 56.88% | 1.513 | 336 | 242 |
| **Franja Inferior (`bottom`)** | 60.63% | **57.14%** (-21.58 pp) | 0.909 | 0.5987 | **60.00%** | **3.281** | 299 | **525** (+117%) |
| **Franja Central (`middle`)** | 67.05% | 58.66% (-20.06 pp) | 0.857 | 0.6318 | 38.75% | 1.506 | 282 | 241 |
| **Franja Superior (`top`)** | 64.37% | **46.81%** (-31.91 pp) | **0.571** | 0.5957 | 57.50% | 2.475 | **188** (-44%) | 396 |

> [!NOTE]
> **Rótulo Metodológico: EVIDENCIA EXPLORATORIA (HIPÓTESIS)**  
> La oclusión uniforme con media cero altera la distribución espacial de entrada de las redes convolucionales y de atención. Los resultados deben interpretarse como evidencia de dependencia regional de representaciones visuales, no como una prueba causal perfecta.

### 4.2 Hallazgos Críticos de la Oclusión:
1. **Desmitificación de la "Hipótesis Exclusiva de la Boca":**
   - Aunque tapar la boca (`bottom`) reduce el recall de Sorpresa de $78.72\%$ a $57.14\%$ (caída de $-21.58\text{ pp}$), **tapar la parte superior del rostro (`top`, frente y cejas) produce una caída aún más severa**, reduciendo el recall a **$46.81\%$** (caída de $-31.91\text{ pp}$) y reduciendo la emisión de predicciones de Sorpresa casi a la mitad ($188$ frente a $336$).
   - Por tanto, el detector híbrido utiliza de forma conjunta la **elevación de cejas / apertura ocular** y la **apertura bucal** para identificar Sorpresa.
2. **Efecto Colateral Masivo en Asco:**
   - Cuando se oculta la franja inferior (`bottom`), las predicciones de Asco se duplican descontroladamente pasando de $242$ a **$525$** (razón pred/real de **$3.281$**).
   - Esto indica que cuando el modelo no puede observar la forma de la boca (por oclusión o micro-gestos atípicos en reposo), su sesgo apriorístico aprendido tiende a clasificar por defecto en la clase minoritaria ponderada *Asco*.

---

## 5. Conclusiones y Guía para las Siguientes Fases

1. El síntoma "Neutral $\to$ Asco" se confirma matemáticamente: en el modelo original, el $21.11\%$ de los errores en rostros neutrales desembocan en Asco debido a la amplificación del gradiente por los pesos de pérdida corruptos de la época histórica.
2. Como se demostró en la Fase 4.7, la configuración ganadora **Trial 21** mitiga estructuralmente este problema mediante el parámetro de pérdida balanceada efectiva ($\beta = 0.974525$), reduciendo la tasa Neutral $\to$ Asco a **$2.85\%$** en el test independiente y mejorando la precisión de Asco en $+19.26\text{ pp}$.
3. Para la Fase 6 (Mitigaciones experimentales), el ajuste post hoc de logits (E3) y las heurísticas de suavizado temporal en cliente (E4) constituyen las vías óptimas para el control en producción sin degradar el recall de las emociones mayoritarias.
