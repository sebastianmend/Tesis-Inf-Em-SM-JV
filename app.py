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
import agent_trace

app = FastAPI()

# Configuración de rutas
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
STATIC_MODELS_DIR = os.path.join(STATIC_DIR, "models")

# Asegurar que los directorios estáticos existan
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(STATIC_MODELS_DIR, exist_ok=True)

def sync_static_models():
    """Garantiza que los dos modelos desplegados de la tesis (M1 y M4) estén
    disponibles en static/models/ copiándolos desde models/final/.
    Se usa shutil.copy2 (copia real, nunca enlace simbólico) para que
    StaticFiles de Starlette pueda servirlos sin necesitar follow_symlinks=True."""
    import shutil
    sources = {
        "pure_cnn.onnx": [
            os.path.join(BASE_DIR, "models", "final", "pure_cnn.onnx"),
            os.path.join(BASE_DIR, "models", "pure_cnn.onnx"),
        ],
        "best_model_trial21_seed42.onnx": [
            os.path.join(BASE_DIR, "models", "final", "best_model_trial21_seed42.onnx"),
            os.path.join(BASE_DIR, "models", "best_model_trial21_seed42.onnx"),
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

GEMINI_MODEL = "gemini-3.5-flash"


class ChatRequest(BaseModel):
    """Entrada de /api/chat. Las preguntas se generan a ciegas: el esquema no
    tiene campos de emoción ni de atención, y Pydantic descarta cualquier campo
    adicional que envíe el cliente, de modo que el dato afectivo no puede
    llegar al prompt del reclutador."""
    message: str
    session_id: str = "sin-sesion"
    turn: int = 0


# Campos del cuerpo JSON que entran al prompt de /api/chat (auditoría).
CHAT_PROMPT_FIELDS = ["message"]


def build_chat_prompt(message: str) -> str:
    """Prompt del reclutador. Depende solo del texto que dijo el candidato."""
    return f"""Eres un reclutador de Recursos Humanos conduciendo una entrevista por videollamada.
        El candidato acaba de decirte: '{message}'.
        Responde a lo que dijo y formula la siguiente pregunta.
        REGLAS CRÍTICAS:
        1. Tu respuesta será leída en voz alta por un sintetizador de voz (Text-to-Speech).
        2. NO uses formato markdown (ni asteriscos, ni negritas, ni viñetas).
        3. Sé conversacional, natural y muy breve (máximo 2 oraciones).
        4. Basa la pregunta únicamente en el contenido de la respuesta; no supongas el estado de ánimo del candidato."""

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

MODELS_CATALOG = {
    "pure_cnn.onnx": {
        "id": "M1",
        "label": "M1 · CNN pura (EfficientNet-B0) — Rostro visible (por defecto)",
        "input_name": "input",
        "input_size": 224,
        "output_name": "output",
        "order": 1,
    },
    "best_model_trial21_seed42.onnx": {
        "id": "M4",
        "label": "M4 · Híbrido (EfficientNet-B0 + Transformer) — Recomendado ante oclusiones",
        "input_name": "input",
        "input_size": 224,
        "output_name": "output",
        "order": 2,
    },
}

@app.get("/api/models")
async def list_models():
    """Lista los dos modelos ONNX desplegados de la tesis (M1 y M4) disponibles
    en static/models/ con los metadatos utilizados por el cliente."""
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
                "output_name": meta["output_name"],
            })
            
    return {"models": models}

@app.post("/api/chat")
async def chat_endpoint(request: Request, data: ChatRequest):
    received = sorted((await request.json()).keys())
    prompt = build_chat_prompt(data.message)
    trace = dict(endpoint="/api/chat", session_id=data.session_id, turn=data.turn,
                 received_fields=received, prompt_fields=CHAT_PROMPT_FIELDS, prompt=prompt)
    # El backend actúa como proxy para que la API KEY no se filtre al frontend
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        reply = "[Modo Simulación, sin API Key] Gracias por tu respuesta. Háblame sobre tus fortalezas."
        agent_trace.record(**trace, mode="simulacion", model=None, reply=reply, latency_ms=0.0, error=None)
        return {"reply": reply}
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(GEMINI_MODEL)
        with agent_trace.Timer() as t:
            response = model.generate_content(prompt)
        agent_trace.record(**trace, mode="gemini", model=GEMINI_MODEL, reply=response.text,
                           latency_ms=t.ms, error=None)
        return {"reply": response.text}
    except Exception as e:
        agent_trace.record(**trace, mode="gemini", model=GEMINI_MODEL, reply=None, latency_ms=None, error=str(e))
        return {"reply": f"Error de comunicación con el LLM: {str(e)}"}

class EvaluateRequest(BaseModel):
    transcript: str
    stats: str
    session_id: str = "sin-sesion"

@app.post("/api/evaluate")
async def evaluate_endpoint(data: EvaluateRequest):
    try:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            report = "<h2>Modo Simulación</h2><p>No se configuró API Key. Aquí iría el reporte final.</p>"
            agent_trace.record(endpoint="/api/evaluate", session_id=data.session_id,
                               prompt_fields=["transcript", "stats"], mode="simulacion",
                               model=None, reply=report, latency_ms=0.0, error=None)
            return {"report": report}

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(GEMINI_MODEL)
        
        eval_prompt = f"""Eres un psicólogo experto en selección de personal. Acabas de finalizar una entrevista.
        
        Métricas Biométricas del Candidato:
        {data.stats}
        
        Transcripción de la entrevista (Lo que dijo el candidato):
        {data.transcript}
        
        Por favor, redacta un "Reporte Final del Candidato" detallado. Analiza si sus emociones coinciden con sus respuestas y si su nivel de atención (Gaze Tracking) demuestra seguridad.
        Tu respuesta debe estar formateada en HTML (usa <h3>, <p>, <ul>) para que pueda ser renderizada directamente en la web. No uses Markdown, SOLO etiquetas HTML limpias."""
        
        with agent_trace.Timer() as t:
            response = model.generate_content(eval_prompt)
        agent_trace.record(endpoint="/api/evaluate", session_id=data.session_id,
                           prompt_fields=["transcript", "stats"], prompt=eval_prompt, mode="gemini",
                           model=GEMINI_MODEL, reply=response.text, latency_ms=t.ms, error=None)
        # Limpiar backticks si el LLM los envía por costumbre
        clean_html = response.text.replace("```html", "").replace("```", "")
        
        return {"report": clean_html}
        
    except Exception as e:
        return {"report": f"<p>Error generando el reporte: {str(e)}</p>"}
