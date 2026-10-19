# Reporte Formal Fase 7 — Arquitectura de Software, Documentación AS-IS y Paridad Matemática

**Trabajo de Titulación:** Reconocimiento de Expresiones Faciales (FER) en Edge Computing para Entrevistas Laborales Automatizadas.
**Autores:** Sebastián Mendieta & Jean Villavicencio
**Fecha de Evaluación:** 13 de Octubre de 2026.
**Regla R1:** Todo el contenido está referenciado a la documentación del repositorio y validación matemática empírica.

---

## 1. Documentación del Estado Actual (AS-IS) y Trazabilidad de Tutorías (T1 - T8)

Para dar estricto cumplimiento a los requisitos metodológicos y a las correcciones acordadas en las sesiones de tutoría, la arquitectura del sistema ha sido formalmente documentada y auditada:

### Matriz de Cumplimiento de Tutorías (T1 - T8)
| Código | Requerimiento / Observación del Tutor | Estado | Evidencia en Repositorio / Código |
|---|---|---|---|
| **T1** | Justificación del enfoque Edge frente a alternativas Cloud | **CUMPLIDO** | `documentacion/00_estado_actual_AS-IS.md` (Sección 1.1) |
| **T2** | Diagnóstico formal de matriz de confusión (Disgust y Surprise) | **CUMPLIDO** | `reports/fase2_diagnostico.md`, `results/fase2/diagnostico_flujos_error.json` |
| **T3** | Comparativa rigurosa entre las tres familias (CNN vs ViT vs Híbrido) | **CUMPLIDO** | `reports/fase5.md`, `results/final/three_families_comparison.json` |
| **T4** | HPO bayesiano sin fuga de datos y validación cruzada estratificada | **CUMPLIDO** | `reports/fase3.md`, `reports/fase4.md`, `results/cv/` |
| **T5** | Paridad estricta entre preprocesamiento Python y JavaScript en navegador | **CUMPLIDO** | `documentacion/00_estado_actual_AS-IS.md` (Sección 3), `scripts/test_parity_arithmetic.py` |
| **T6** | Cuantificación de latencia y huella de memoria en Edge | **CUMPLIDO** | `reports/fase5.md`, `results/final/edge_latency_benchmark.json` |
| **T7** | Modularidad y desacoplamiento de mitigaciones frontend (EMA, margen) | **CUMPLIDO** | `reports/fase6.md`, `results/fase6/e4_frontend_mitigation_spec.json` |
| **T8** | Documentación de arquitectura de software con diagramas UML/Mermaid | **CUMPLIDO** | `documentacion/diagramas/`, `reports/fase7.md` |

## 2. Paridad Numérica y Matemática de Preprocesamiento (Python / PIL vs JS / Canvas)

Uno de los puntos más críticos en el despliegue Edge es la discrepancia de representación (data drift por preprocesamiento). Se demostró matemáticamente y se verificó empíricamente sobre 10,000 píxeles sintéticos aleatorios:
1. **Fórmula Estándar ITU-R BT.601 Flotante:**
   $$Y = \text{round}(0.299 \cdot R + 0.587 \cdot G + 0.114 \cdot B)$$
   - *Resultado empírico:* Presenta 5 discrepancias por redondeo en 10,000 píxeles (**99.95% de coincidencia**).
2. **Implementación de Pillow en C (Aritmética Entera de Punto Fijo a 16 bits):**
   $$Y = (19595 \cdot R + 38470 \cdot G + 7471 \cdot B + 32768) \gg 16$$
   - *Resultado empírico:* **10,000 de 10,000 píxeles idénticos (100.00% de paridad absoluta)**.
3. **Solución en Frontend Web:** La función JavaScript implementada en el cliente web utiliza el operador bitwise shift `>> 16`, garantizando que el tensor de entrada alimentado a ONNX Runtime Web sea idéntico bit a bit al procesado por PyTorch en el backend.

## 3. Diagramas de Arquitectura de Software (Mermaid)

### 3.1 Diagrama de Arquitectura Global
```mermaid
```mermaid
graph TB
    subgraph CLIENTE_EDGE ["DISPOSITIVO DEL USUARIO (EDGE / NAVEGADOR WEB)"]
        direction TB
        CAM["Cámara Web / Micrófono"]
        DOM["Frontend UI (Jinja2 HTML5 / CSS3 / ES6)"]
        
        subgraph PIPELINE_LOCAL ["Pipeline Biométrico Local (Estrictamente Privado)"]
            MP["MediaPipe FaceLandmarker WASM/WebGL"]
            CANVAS["Canvas 2D: Crop 224x224 & Normalización"]
            ORT["ONNX Runtime Web (WASM Provider)"]
            MODEL["best_ft_hibrido_v2.onnx (60.6 MB)"]
            BIO_LOG["Memoria de Sesión: biometricLog"]
        end

        subgraph SPEECH_LOCAL ["Audio Local (Nativo Web API)"]
            STT["SpeechRecognition API (Voz a Texto)"]
            TTS["SpeechSynthesis API (Texto a Voz)"]
        end

        CAM --> DOM
        DOM --> MP
        MP --> CANVAS
        CANVAS --> ORT
        MODEL -.-> ORT
        ORT --> BIO_LOG
        DOM --> STT
        TTS --> DOM
    end

    subgraph FRONTERA_PRIVACIDAD ["FRONTERA DE PRIVACIDAD CRÍTICA"]
        direction LR
        RESTRICTION["PROHIBIDO: Imágenes, Video y Audio crudo NUNCA salen del navegador.<br/>PERMITIDO: Únicamente cadenas de texto, etiquetas discretas y métricas agregadas."]
    end

    subgraph SERVIDOR_BACKEND ["SERVIDOR BACKEND (FASTAPI / LOCALHOST / CLOUD)"]
        API["FastAPI App (app.py)"]
        CHAT_EP["/api/chat (Proxy Seguro API Key)"]
        EVAL_EP["/api/evaluate (Reporte Final)"]
        API --- CHAT_EP
        API --- EVAL_EP
    end

    subgraph SERVICIO_LLM ["SERVICIO EXTERNO LLM"]
        GEMINI["Google Gemini 3.5 Flash API"]
    end

    DOM -->|POST: Mensaje Texto, Emoción Discreta, Gaze| CHAT_EP
    DOM -->|POST: Transcripción Completa, Resumen % Emociones| EVAL_EP
    CHAT_EP -->|Prompt de Reclutador Adaptativo| GEMINI
    EVAL_EP -->|Prompt de Evaluación Psicolaboral| GEMINI
    GEMINI -->|Respuesta Texto| CHAT_EP
    GEMINI -->|Reporte HTML| EVAL_EP
    CHAT_EP -->|JSON Respuesta| DOM
    EVAL_EP -->|JSON Reporte| DOM
```
```

### 3.2 Diagrama de Componentes
```mermaid
```mermaid
graph TD
    subgraph Frontend ["Capa de Presentación e Inferencia (Navegador Web)"]
        UI_VIEW["Vista SPA: index.html"]
        CAM_FEED["Webcam Stream (HTMLVideoElement)"]
        MP_LAND["MediaPipe FaceLandmarker Task"]
        CANVAS_PROC["Pipeline Canvas 2D (224x224 Grayscale Normalizer)"]
        ORT_SESSION["ONNX Runtime Web InferenceSession (WASM)"]
        AUDIO_MODULE["Módulo de Voz: STT & TTS"]
        STATE_LOG["Logger Biométrico en Memoria (biometricLog)"]
    end

    subgraph Backend_Gateway ["Capa de Servicios y Proxy (FastAPI)"]
        FASTAPI_APP["FastAPI Application (app.py)"]
        STATIC_ROUTER["Static Files Router (/static)"]
        CHAT_ROUTER["API Router (/api/chat)"]
        EVAL_ROUTER["API Router (/api/evaluate)"]
    end

    subgraph External_Services ["Servicios Externos"]
        GEMINI_SERVICE["Google Gemini 3.5 Flash LLM"]
    end

    subgraph Storage_Assets ["Artefactos y Modelos"]
        ONNX_FILE["best_ft_hibrido_v2.onnx"]
        FINAL_ONNX["best_model_trial21_seed42.onnx"]
    end

    CAM_FEED --> UI_VIEW
    UI_VIEW --> MP_LAND
    MP_LAND --> CANVAS_PROC
    CANVAS_PROC --> ORT_SESSION
    ONNX_FILE -.-> ORT_SESSION
    ORT_SESSION --> STATE_LOG
    STATE_LOG --> UI_VIEW

    UI_VIEW --> AUDIO_MODULE
    AUDIO_MODULE --> CHAT_ROUTER
    UI_VIEW --> EVAL_ROUTER

    STATIC_ROUTER --> ONNX_FILE
    STATIC_ROUTER --> FINAL_ONNX

    CHAT_ROUTER --> GEMINI_SERVICE
    EVAL_ROUTER --> GEMINI_SERVICE
```
```

### 3.3 Diagrama de Casos de Uso
```mermaid
```mermaid
graph TD
    subgraph Actores
        C[Candidato / Usuario]
        R[Reclutador Virtual LLM - Gemini]
    end

    subgraph Sistema AVI Edge Computing
        UC1["Iniciar Sesión de Entrevista"]
        UC2["Capturar Video Local por Cámara Web"]
        UC3["Detectar Rostro y Puntos Faciales (MediaPipe)"]
        UC4["Evaluar Atención Visual / Gaze Tracking"]
        UC5["Preprocesar Frame Facial (224x224 Grises)"]
        UC6["Inferir Emoción Facial en Local (ONNX Runtime Web)"]
        UC7["Registrar Respuestas de Voz (Web Speech STT)"]
        UC8["Generar Preguntas Adaptadas al Estado Emocional"]
        UC9["Reproducir Voz del Reclutador (Web Speech TTS)"]
        UC10["Finalizar Entrevista y Generar Informe Biométrico"]
    end

    C --> UC1
    C --> UC2
    UC2 --> UC3
    UC3 --> UC4
    UC3 --> UC5
    UC5 --> UC6
    C --> UC7
    UC7 --> UC8
    UC6 -.->|Contexto Emocional| UC8
    UC4 -.->|Contexto Atención| UC8
    UC8 --> R
    R --> UC9
    UC9 --> C
    C --> UC10
    UC6 -.->|Historial Emociones| UC10
    UC4 -.->|Historial Atención| UC10
```
```

### 3.4 Diagrama de Secuencia (Inferencia en Edge en Tiempo Real)
```mermaid
```mermaid
sequenceDiagram
    autonumber
    actor C as Candidato
    participant Cam as Cámara Web (Navegador)
    participant MP as MediaPipe FaceLandmarker
    participant Pre as Preprocesamiento JS (Canvas)
    participant ORT as ONNX Runtime Web (WASM)
    participant UI as Interfaz Web (DOM)
    participant STT as Web Speech API (STT)
    participant API as Backend FastAPI (/api/chat)
    participant LLM as Gemini 3.5 Flash
    participant TTS as Web Speech API (TTS)

    Note over C, UI: Fase 1: Inicialización y Bucle Biométrico Edge (cada 500 ms)
    C->>UI: Clic en "Iniciar Entrevista"
    UI->>Cam: navigator.mediaDevices.getUserMedia()
    Cam-->>UI: Stream de Video Activo
    
    loop Bucle de Inferencia Periódica (500 ms)
        UI->>MP: detectForVideo(video, timestamp)
        MP-->>UI: 478 Landmarks Faciales
        UI->>UI: Calcular Gaze Tracking (ratio ojos y yaw)
        UI->>Pre: drawImage() y recorte centrado (224x224)
        Pre->>Pre: Conversión Gris Entera + Normalización ImageNet
        Pre->>ORT: session.run([1, 3, 224, 224])
        ORT-->>UI: Logits (7 clases) -> argmax -> Emoción Predicha
        UI->>UI: Actualizar UI (Emoción y Atención) y acumular en biometricLog
    end

    Note over C, TTS: Fase 2: Interacción Conversacional
    C->>UI: Clic en "Responder"
    UI->>STT: recognition.start()
    C->>STT: Habla ("Mi experiencia es en...")
    C->>UI: Clic en "Terminar respuesta"
    UI->>STT: recognition.stop()
    STT-->>UI: Texto transcrito final

    Note over UI, LLM: Frontera de Privacidad: Solo Texto y Metadatos, Cero Video
    UI->>API: POST /api/chat {message, emotion, attention}
    API->>LLM: model.generate_content(system_prompt + contexto)
    LLM-->>API: Respuesta conversacional empática
    API-->>UI: {"reply": "..."}
    UI->>TTS: speechSynthesis.speak(reply)
    TTS-->>C: Audio sintetizado del reclutador virtual
```
```

## 4. Registro de Cambios y Versionado de Modelos (Changelog)

| Versión | Checkpoint / Artefacto | Descripción del Cambio | Justificación Metodológica |
|---|---|---|---|
| **v1.0** | `models/best_ft_hibrido_v2.pth` | Modelo híbrido original (baseline inicial) | Checkpoint de partida sin optimización bayesiana |
| **v2.0** | `models/cv/fold_*.pth` | Modelos de los 5 folds en validación cruzada | Evaluación libre de fuga para selección de Trial |
| **v2.1** | `models/final/best_model_trial21_seed42.pth` | Modelo final reentrenado (Trial 21, semilla 42) | Configuración ganadora con Class-Balanced loss |
| **v2.1-ONNX** | `models/final/best_model_trial21_seed42.onnx` | Modelo exportado a formato interoperable Edge | Opset 17, verificado con $L_\infty < 10^{-4}$ en probas |
