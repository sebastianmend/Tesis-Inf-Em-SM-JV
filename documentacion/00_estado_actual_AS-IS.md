# Estado Actual del Sistema (AS-IS) — Arquitectura y Software

**Trabajo de Titulación:** Reconocimiento de Expresiones Faciales (FER) en Edge Computing aplicado a Entrevistas Laborales Automatizadas.  
**Fecha de Auditoría:** 13 de Octubre de 2026.  
**Repositorio:** `Tesis-Inf-Em-SM-JV`.

---

## 1. Ficha Técnica del Stack Tecnológico

| Componente | Tecnología / Librería | Versión | Archivo y Línea de Referencia | Función en el Sistema |
|---|---|---|---|---|
| **Servidor Web / Backend** | FastAPI (ASGI / Uvicorn) | 0.115+ | [app.py:L10](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/app.py#L10) | Servidor HTTP, orquestación de endpoints de evaluación y proxy LLM. |
| **Plantillas y Renderizado** | Jinja2Templates | Estándar | [app.py:L23-L32](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/app.py#L23-L32) | Renderizado de la vista SPA (`index.html`). |
| **Archivos Estáticos** | `StaticFiles` (FastAPI) | Estándar | [app.py:L21](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/app.py#L21) | Montaje de ruta `/static` para distribución de modelos ONNX. |
| **LLM Proxy Reclutador** | `google-generativeai` (`gemini-3.5-flash`) | Estándar SDK | [app.py:L46-L61](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/app.py#L46-L61) | Generación conversacional de preguntas adaptadas a la emoción del candidato. |
| **Motor de Inferencia Edge** | ONNX Runtime Web | `1.14.0` | [templates/index.html:L9](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L9) | Ejecución determinista de la red neuronal en WebAssembly/WebGL en el navegador. |
| **Detección Facial y Puntos de Referencia** | MediaPipe Tasks-Vision (`FaceLandmarker`) | `0.10.3` | [templates/index.html:L167](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L167) | Detección de rostro (478 puntos de malla), recorte de ROI y gaze tracking. |
| **Captura y Visión Local** | HTML5 Canvas / WebRTC API | Estándar W3C | [templates/index.html:L163-L165](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L163-L165) | Adquisición de stream de video webcam y renderizado de frames en canvas 224x224. |
| **Síntesis y Reconocimiento de Voz** | Web Speech API (`SpeechRecognition`, `SpeechSynthesis`) | Nativo Navegador | [templates/index.html:L220-L322](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L220-L322) | Conversión voz a texto (STT) y texto a voz (TTS) para el reclutador virtual. |

---

## 2. Inventario Detallado de Elementos del Sistema

### 2.1 Carga del Modelo ONNX en el Cliente
- **Ruta de Carga:** `/static/models/best_ft_hibrido_v2.onnx` (definida en [templates/index.html:L413](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L413)).
- **Proveedor de Ejecución:** `wasm` (`executionProviders: ['wasm']`).
- **Nombres de Tensores:** Leídos dinámicamente mediante `onnxSession.inputNames[0]` y `onnxSession.outputNames[0]` en [templates/index.html:L472-L473](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L472-L473), garantizando compatibilidad ante cambios de firmas de entrada.
- **Dimensión de Entrada:** Tensor continuo 4D Float32: `[1, 3, 224, 224]`.

### 2.2 Pipeline de Preprocesamiento en el Navegador
1. **Detección de Bounding Box Facial:**  
   Se leen los puntos de referencia MediaPipe:  
   - Ancho: $x_{\min} = \text{landmark}[234].x \cdot W$, $x_{\max} = \text{landmark}[454].x \cdot W$.  
   - Alto: $y_{\min} = \text{landmark}[10].y \cdot H$, $y_{\max} = \text{landmark}[152].y \cdot H$.  
   - Centro y tamaño cuadrado: $c_x = (x_{\min} + x_{\max})/2$, $c_y = (y_{\min} + y_{\max})/2$, $\text{size} = \max(x_{\max} - x_{\min}, y_{\max} - y_{\min}) \cdot 1.0$ ([templates/index.html:L451-L456](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L451-L456)).
2. **Recorte e Interpolación en Canvas:**  
   Se limpia `cropCanvas` de $224 \times 224$ y se dibuja el recorte centrado con `cropCtx.drawImage(...)` ([templates/index.html:L458-L459](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L458-L459)).
3. **Conversión a Escala de Grises y Normalización:**  
   - Implementación original en JS: `gray = (0.299*R + 0.587*G + 0.114*B) / 255.0` ([templates/index.html:L466](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L466)).
   - Normalización ImageNet idéntica en los 3 canales:  
     $\text{data}[i] = (\text{gray} - 0.485) / 0.229$,  
     $\text{data}[i + 50176] = (\text{gray} - 0.456) / 0.224$,  
     $\text{data}[i + 100352] = (\text{gray} - 0.406) / 0.225$ ([templates/index.html:L467-L469](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L467-L469)).

### 2.3 Mapeo de Etiquetas y Post-procesamiento
- **Diccionario de Clases:** `["Enojo", "Asco", "Miedo", "Felicidad", "Neutral", "Tristeza", "Sorpresa"]` ([templates/index.html:L196](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L196)).
- **Correspondencia con Etiquetas del Dataset (Orden Alfabético Canónico):**  
  0: *Angry* (Enojo), 1: *Disgust* (Asco), 2: *Fear* (Miedo), 3: *Happy* (Felicidad), 4: *Neutral* (Neutral), 5: *Sad* (Tristeza), 6: *Surprise* (Sorpresa).
- **Decisión de Salida:** `argmax` determinista sobre los logits devueltos por ONNX (`logits.indexOf(Math.max(...logits))`, [templates/index.html:L474](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L474)).

### 2.4 Llamadas de Red y Flujo de Datos
El sistema opera bajo un esquema estricto de **Edge Computing con Preservación de Privacidad**:  
**NUNCA se envían imágenes, fotogramas de video ni audio crudo a través de la red.**

| Endpoint HTTP | Método | Carga Útil Enviada (Payload) | Respuesta Recibida | Frecuencia de Ejecución |
|---|---|---|---|---|
| `/api/chat` | `POST` | `{"message": str, "session_id": str, "turn": int}` (la emoción y la atención no se envían; preguntas a ciegas) ([templates/index.html:L286-L290](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L286-L290)) | `{"reply": str}` | Por cada intervención hablada completada por el candidato. |
| `/api/evaluate` | `POST` | `{"transcript": str, "stats": str}` ([templates/index.html:L380-L384](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L380-L384)) | `{"report": str}` (HTML) | Una sola vez al finalizar la entrevista laboral. |

### 2.5 Persistencia y Estado en Backend
- **Base de Datos:** **NO EXISTE base de datos relacional ni NoSQL en el backend.**
- **Gestión de Estado:** La sesión y métricas biométricas (`biometricLog.emotions`, `biometricLog.attention`) residen exclusivamente en la memoria RAM del navegador del cliente durante la sesión ([templates/index.html:L207](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/templates/index.html#L207)).
