### 1. Explicación: ¿Qué significa la "Conversión a pseudocolor" y el "Domain Gap"?

**La homologación de canales (Pseudocolor):**
FER-2013 es una base de datos en escala de grises, lo que significa que sus tensores tienen un solo canal `[1, Alto, Ancho]`. Sin embargo, las redes neuronales modernas (especialmente las preentrenadas) exigen entradas a color, es decir, tensores de tres canales RGB `[3, Alto, Ancho]`.
Para que el código no colapse al pasarle una imagen de FER-2013, tomas el único canal de grises y lo copias tres veces exactas (R = G = B). El resultado es un tensor de 3 canales que el modelo acepta, pero visualmente sigue siendo gris. A esto se le llama **pseudocolor**.

**El Domain Gap (Brecha de Dominio):**
Al hacer esto, tu modelo se entrenará viendo colores reales en RAF-DB (piel, sombras cálidas, rubor), pero se evaluará viendo el "pseudocolor" grisáceo de FER-2013. Esta diferencia estadística entre lo que el modelo aprendió (RGB real) y lo que está evaluando (R=G=B simulado) genera una caída en la precisión. Se debe declarar metodológicamente para que el tribunal sepa que si el rendimiento baja en FER-2013, no es porque tu algoritmo sea malo, sino por esta brecha cromática.

**La información sintética (Interpolación):**
FER-2013 mide 48x48. Al estirarlo a 96x96 para que encaje con el ViT, la computadora "inventa" los píxeles faltantes mediante un cálculo matemático (interpolación bilineal). Se le dice "sintética" porque esos detalles faciales no existen en la foto original.

---

### 2. ¿No sería mejor estandarizar todo a blanco y negro para que sea más liviano?

Aunque computacionalmente sería más liviano, destruiría la viabilidad de tu tesis por dos razones críticas:

1. **El problema del Transfer Learning:** Los modelos modernos (EfficientNet, ViT) no se entrenan desde cero, porque con solo 15,000 imágenes de RAF-DB sufrirían un sobreajuste masivo (*overfitting*). Se requiere usar **Transfer Learning**


, utilizando pesos preentrenados en gigantes como ImageNet. Esos pesos preentrenados *solo* funcionan si la entrada tiene 3 canales (RGB). Si les pasas 1 canal (escala de grises), los pesos preentrenados quedan inutilizables y tendrías que entrenar desde cero, arruinando la convergencia del modelo.
2.  **Validez Ecológica:** La cámara web del usuario captura video a color. El color contiene información vital para detectar emociones sutiles (cambios en el tono de piel por enojo o miedo). Si pasas todo a blanco y negro, pierdes información valiosa que los Transformers podrían usar para mejorar la precisión.

---

### 3. Siguientes Pasos: Obtención y Entrenamiento de Modelos

Para la Fase de Modelado, la estrategia se centra en tres arquitecturas, obtenidas directamente de repositorios estándar para garantizar su exportación web (ONNX / TensorFlow.js).

**A. Línea Base Convolucional (CNN Puro)**

* **Modelo:** EfficientNet-B0.
* **Por qué:** Es el estándar actual para *Edge Computing*. Nemati et al. (2025) demostraron su alta viabilidad en FER manteniendo un conteo de parámetros sumamente bajo.
* **De dónde sacarlo:** Librería nativa `torchvision.models` de PyTorch.

**B. Retador Global (Transformer Puro)**

* **Modelo:** MobileViT-Small.
* **Por qué:** Un Vision Transformer puro requiere demasiados recursos. MobileViT resuelve el costo computacional de la atención global manteniendo parámetros comparables a una CNN ligera, lo cual ataca directamente la brecha de "miopía local" ante oclusiones descrita en el estado del arte.
* **De dónde sacarlo:** Librería `transformers` de Hugging Face.

**C. Validación Híbrida (CNN + ViT)**

* **Modelo:** Extractor de características (MobileNetV3) acoplado a un bloque de atención (`nn.TransformerEncoder`).
* **Por qué:** Riaz et al. (2025) validaron que las arquitecturas híbridas logran inferencia en tiempo real superando las barreras de oclusión.
* **De dónde sacarlo:** Se construye nativamente acoplando `torchvision.models.mobilenet_v3_large` con `torch.nn.TransformerEncoder`. Hacerlo con librerías nativas garantiza que la exportación a ONNX no falle.

**Estrategia de Entrenamiento (Resumen Justificado):**

1. **Transfer Learning:** Todos los modelos iniciarán con pesos preentrenados en ImageNet para acelerar la convergencia y evitar el sobreajuste.
2. **Fine-Tuning:** Se congelarán las capas iniciales y se entrenarán únicamente las capas profundas de clasificación utilizando RAF-DB.
3. **Evaluación Cruzada:** Sin reentrenar, los modelos resultantes se pasarán por el conjunto de datos de FER-2013. Se extraerá la latencia (milisegundos) y el Macro F1-Score para evaluar la eficiencia computacional y la precisión en un entorno comparativo.