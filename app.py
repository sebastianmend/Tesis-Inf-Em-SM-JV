import os
import json
import glob
from dotenv import load_dotenv

# Cargar variables de entorno desde archivo .env si existe
load_dotenv()
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import google.generativeai as genai

app = FastAPI()

# Configuración de rutas
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
STATIC_MODELS_DIR = os.path.join(STATIC_DIR, "models")

# Asegurar que los directorios estáticos existan
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(STATIC_MODELS_DIR, exist_ok=True)

def sync_static_models():
    """Garantiza que los cuatro modelos de la tesis (M1-M4) estén disponibles
    en static/models/ copiándolos desde models/ o models/final/.
    Se usa shutil.copy2 (copia real, nunca enlace simbólico) para que
    StaticFiles de Starlette pueda servirlos sin necesitar follow_symlinks=True."""
    import shutil
    sources = {
        "pure_cnn.onnx": [
            os.path.join(BASE_DIR, "models", "final", "pure_cnn.onnx"),
            os.path.join(BASE_DIR, "models", "pure_cnn.onnx"),
        ],
        "mobilevit.onnx": [
            os.path.join(BASE_DIR, "models", "final", "mobilevit.onnx"),
            os.path.join(BASE_DIR, "models", "mobilevit.onnx"),
        ],
        "best_model_trial21_seed42.onnx": [
            os.path.join(BASE_DIR, "models", "final", "best_model_trial21_seed42.onnx"),
            os.path.join(BASE_DIR, "models", "best_model_trial21_seed42.onnx"),
        ],
        "best_ft_hibrido_v2.onnx": [
            os.path.join(BASE_DIR, "models", "best_ft_hibrido_v2.onnx"),
            os.path.join(BASE_DIR, "models", "final", "best_ft_hibrido_v2.onnx"),
        ],
    }
    for filename, candidates in sources.items():
        dst = os.path.join(STATIC_MODELS_DIR, filename)
        # Si ya existe como enlace simbólico, eliminarlo y reemplazar con copia real
        if os.path.islink(dst):
            os.unlink(dst)
        if not os.path.exists(dst):
            for src in candidates:
                if os.path.exists(src) and not os.path.islink(src):
                    shutil.copy2(src, dst)
                    break

# Sincronización automática de modelos al arrancar
sync_static_models()

# Montar archivos estáticos para que el Frontend pueda descargar el ONNX y otros assets
# follow_symlinks=True no es necesario porque sync_static_models() siempre copia (shutil.copy2)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

templates = Jinja2Templates(directory="templates")

class ChatRequest(BaseModel):
    message: str
    emotion: str
    attention: str

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

MODELS_CATALOG = {
    "pure_cnn.onnx": {
        "id": "M1",
        "label": "#1 🏆 M1 Pure CNN · EfficientNet-B0 (Modelo desplegado) | RAF-DB 85.92% | F1 0.7790",
        "input_name": "input",
        "input_size": 224,
        "normalization": "imagenet",
        "output_name": "output",
        "canonical_cpu_ms": 5.30,
        "order": 1,
    },
    "mobilevit.onnx": {
        "id": "M2",
        "label": "#2 M2 MobileViT-Small (Transformer ligero) | RAF-DB 84.65% | F1 0.7569",
        "input_name": "pixel_values",
        "input_size": 256,
        "normalization": "standard",  # Rango [0, 1] sin normalización ImageNet
        "output_name": "logits",
        "canonical_cpu_ms": 19.21,
        "order": 2,
    },
    "best_model_trial21_seed42.onnx": {
        "id": "M4",
        "label": "#3 M4 Híbrido V2 Trial 21 · EfficientNet-B0 + Transformer 1 capa (Optuna v2) | RAF-DB 84.16% | F1 0.7631",
        "input_name": "input",
        "input_size": 224,
        "normalization": "imagenet",
        "output_name": "output",
        "canonical_cpu_ms": 8.68,
        "order": 3,
    },
    "best_ft_hibrido_v2.onnx": {
        "id": "M3",
        "label": "#4 M3 Híbrido V2 · EfficientNet-B0 + Transformer 1 capa (Campeón manual) | RAF-DB 75.78% | F1 0.6734",
        "input_name": "input",
        "input_size": 224,
        "normalization": "imagenet",
        "output_name": "output",
        "canonical_cpu_ms": None,
        "order": 4,
    },
}

@app.get("/api/models")
async def list_models():
    """Lista los 4 modelos ONNX consolidados de la tesis disponibles en static/models/
    con sus metadatos de preprocesamiento, ranking y dimensiones."""
    sync_static_models()
    models = []
    
    for filename, meta in sorted(MODELS_CATALOG.items(), key=lambda item: item[1]["order"]):
        filepath = os.path.join(STATIC_MODELS_DIR, filename)
        if os.path.exists(filepath):
            size_mb = round(os.path.getsize(filepath) / 1_000_000, 2)
            models.append({
                "id": meta["id"],
                "filename": filename,
                "url": f"/static/models/{filename}",
                "label": meta["label"],
                "size_mb": size_mb,
                "input_name": meta["input_name"],
                "input_size": meta["input_size"],
                "normalization": meta["normalization"],
                "output_name": meta["output_name"],
                "canonical_cpu_ms": meta["canonical_cpu_ms"]
            })
            
    return {"models": models}

@app.post("/api/chat")
async def chat_endpoint(data: ChatRequest):
    try:
        # El backend actúa como proxy para que tu API KEY no se filtre al frontend
        api_key = os.environ.get("GEMINI_API_KEY")
        
        if not api_key:
            # Mock de respuesta si no hay API KEY configurada en el entorno
            return {
                "reply": f"[Modo Simulación, sin API Key] He detectado que estás {data.emotion} y tu atención es: {data.attention}. Háblame sobre tus fortalezas."
            }
            
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-3.5-flash')
        
        # Inyección del contexto biométrico en el prompt del LLM
        system_prompt = f"""Eres un reclutador de Recursos Humanos conduciendo una entrevista por videollamada. 
        El candidato experimenta la emoción: {data.emotion} y su nivel de atención visual es: {data.attention}. 
        El candidato acaba de decirte: '{data.message}'. 
        Responde a lo que dijo y formula la siguiente pregunta. 
        REGLAS CRÍTICAS:
        1. Tu respuesta será leída en voz alta por un sintetizador de voz (Text-to-Speech).
        2. NO uses formato markdown (ni asteriscos, ni negritas, ni viñetas).
        3. Sé conversacional, natural y muy breve (máximo 2 oraciones).
        4. Adapta el tono de tu respuesta a la emoción que siente el candidato para mostrar empatía."""
        
        response = model.generate_content(system_prompt)
        return {"reply": response.text}
        
    except Exception as e:
        return {"reply": f"Error de comunicación con el LLM: {str(e)}"}

class EvaluateRequest(BaseModel):
    transcript: str
    stats: str

@app.post("/api/evaluate")
async def evaluate_endpoint(data: EvaluateRequest):
    try:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            return {"report": "<h2>Modo Simulación</h2><p>No se configuró API Key. Aquí iría el reporte final.</p>"}
            
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-3.5-flash')
        
        eval_prompt = f"""Eres un psicólogo experto en selección de personal. Acabas de finalizar una entrevista.
        
        Métricas Biométricas del Candidato:
        {data.stats}
        
        Transcripción de la entrevista (Lo que dijo el candidato):
        {data.transcript}
        
        Por favor, redacta un "Reporte Final del Candidato" detallado. Analiza si sus emociones coinciden con sus respuestas y si su nivel de atención (Gaze Tracking) demuestra seguridad.
        Tu respuesta debe estar formateada en HTML (usa <h3>, <p>, <ul>) para que pueda ser renderizada directamente en la web. No uses Markdown, SOLO etiquetas HTML limpias."""
        
        response = model.generate_content(eval_prompt)
        # Limpiar backticks si el LLM los envía por costumbre
        clean_html = response.text.replace("```html", "").replace("```", "")
        
        return {"report": clean_html}
        
    except Exception as e:
        return {"report": f"<p>Error generando el reporte: {str(e)}</p>"}
