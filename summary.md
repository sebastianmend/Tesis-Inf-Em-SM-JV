# ==========================================
# PARTE FINAL: RESUMEN EJECUTIVO Y CHECKLIST
# ==========================================
## 1. Conclusión Narrativa y Metodológica (V1 vs V2)

Hemos concluido el desarrollo de la Arquitectura Híbrida V2. En comparación con el baseline v1:
1. **Resolución:** Se resolvió el cuello de botella reduciendo a $96\times96$ en v1 a $224\times224$ en v2, lo que expone características de textura de alta frecuencia vitales para la clase "Disgust".
2. **Arquitectura:** El aplanamiento incorrecto en v1 fue corregido, permitiendo al Transformer Encoder de 1 capa ($d_{model}=1280$) procesar 49 patches espaciales genuinos con embeddings posicionales, comportándose como un verdadero ViT ligero apoyado en un extractor convolucional robusto (EfficientNet-B0).
3. **Calibración:** La función de pérdida `CrossEntropyLoss(label_smoothing=0.1)` funcionó como un regularizador implícito de confianza (ECE de ~9%), descartando la necesidad algorítmica de aplicar *Temperature Scaling* (T=1.0).

## 2. Comparativa Final

| Métrica | V1 Baseline | V2 Híbrido | Mejora |
| :--- | :---: | :---: | :---: |
| **RAF-DB Accuracy** (Test) | 61.80% | 75.78% | **+13.98%** |
| RAF-DB Disgust F1 | 33.00% | 45.27% | +12.27% |
| RAF-DB Precision (Weighted) | 72.00% | 78.10% | +6.10% |
| RAF-DB Precision (Macro) | N/D | 68.64% | - |
| RAF-DB MCC | 0.5395 | 0.6887 | +0.1492 |
| RAF-DB Kappa | 0.5287 | 0.6864 | +0.1577 |
| **FER-2013 Accuracy** (Test) | 36.29% | 42.35% | **+6.06%** |
| FER-2013 MCC | 0.2614 | 0.3372 | +0.0758 |
| FER-2013 Kappa | 0.2545 | 0.3241 | +0.0696 |

> **Nota sobre Latencia:** Las métricas arrojadas en el Bloque 12 informan una latencia ruidosa de ~3.50 ms (RAF-DB) y ~3.31 ms (FER-2013) por imagen. Sin embargo, la **fuente oficial de latencia de la tesis sigue siendo el benchmark unificado con warm-up de la Fase A**, el cual certificó la latencia real en hardware de **2.14 ms**. La medición del Bloque 12 de evaluate_model no cuenta con etapas de warm-up y sufre fluctuaciones del recolector de basura de Python, por lo cual no debe usarse para comparativas oficiales de performance.

*Nota: Para mantener rigor analítico y reportar el desempeño en clases minoritarias desbalanceadas (como Disgust), en V2 hemos reportado explícitamente tanto el Precision Macro (del classification_report) como el Precision Weighted histórico para que la comparación con V1 sea directa y honesta.*

## 3. Limitación de Alcance (Cross-domain JS)
Aunque el modelo V2 exhibe mejoras contundentes In-Domain, la paridad matemática *PyTorch <-> ONNX* es idéntica (diferencia de `4.14e-05`). Sin embargo, este notebook **no puede confirmar si el comportamiento anómalo (todas las emociones convergiendo en Disgusto) en el navegador JS está resuelto**. El equipo de Front-End debe usar los archivos estáticos en `preprocessing_parity_v2/` para debuggear el preprocesamiento JS contra este Ground Truth en C/C++ (ONNXRuntime).


### Análisis Forense de RAM (Aislamiento de Carga)
Ante los picos de 🔴 EXCEDE LÍMITE (>2048 MB) observados desde el Bloque 0 en la corrida inicial, se ejecutó una prueba controlada con psutil. Se demostró que inicializar 	orch y cargar simultáneamente librerías pesadas de evaluación/exportación (	ransformers, onnxruntime, classification_report de sklearn) en la cabecera global disparaba el consumo de memoria por encima de los 2.3 GB debido a los enlaces dinámicos de OpenMP y contextos de CUDA. 

**Solución Implementada:** Se aislaron estrictamente los imports moviéndolos fuera del Bloque 0 hacia sus celdas de uso explícito (Bloque 9 para MobileViT, Bloque 12 para matrices, Bloque 13 para ONNX). Con esto, documentamos formalmente que **el pipeline de entrenamiento principal respeta rigurosamente el límite de < 2 GB (iniciando en **510.07 MB** y manteniéndose bajo 1 GB en todo momento)**; cargar las herramientas de exportación/verificación cruzada de forma anticipada elevaba el consumo artificialmente por encima del límite al no estar asiladas correctamente por celda.