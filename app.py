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


def _get_gemini_api_keys() -> list[str]:
    """Obtiene la lista ordenada de claves Gemini desde GEMINI_API_KEY (separadas por coma)
    y opcionalmente GEMINI_API_KEY_2, eliminando espacios y duplicados."""
    raw_values = [
        os.environ.get("GEMINI_API_KEY", ""),
        os.environ.get("GEMINI_API_KEY_2", ""),
    ]
    keys = []
    for raw in raw_values:
        for part in raw.split(","):
            key = part.strip()
            if key and key not in keys:
                keys.append(key)
    return keys


def _generate_with_fallback(prompt: str, api_keys: list[str]) -> str:
    """Ejecuta generate_content intentando las claves en orden; si una falla (p. ej. cuota/tokens),
    hace fallback automático a la siguiente."""
    last_exc = None
    for idx, api_key in enumerate(api_keys):
        try:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel(GEMINI_MODEL)
            response = model.generate_content(prompt)
            return response.text
        except Exception as exc:
            last_exc = exc
            if idx + 1 < len(api_keys):
                print(f"[Gemini] Clave #{idx + 1} falló ({exc}); intentando respaldo #{idx + 2}...")
    raise last_exc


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
    api_keys = _get_gemini_api_keys()
    if not api_keys:
        reply = "[Modo Simulación, sin API Key] Gracias por tu respuesta. Háblame sobre tus fortalezas."
        agent_trace.record(**trace, mode="simulacion", model=None, reply=reply, latency_ms=0.0, error=None)
        return {"reply": reply}
    try:
        with agent_trace.Timer() as t:
            reply_text = _generate_with_fallback(prompt, api_keys)
        agent_trace.record(**trace, mode="gemini", model=GEMINI_MODEL, reply=reply_text,
                           latency_ms=t.ms, error=None)
        return {"reply": reply_text}
    except Exception as e:
        agent_trace.record(**trace, mode="gemini", model=GEMINI_MODEL, reply=None, latency_ms=None, error=str(e))
        return {"reply": f"Error de comunicación con el LLM: {str(e)}"}

class EvaluateRequest(BaseModel):
    transcript: str
    stats: str
    session_id: str = "sin-sesion"

def build_eval_prompt(transcript: str, stats: str) -> str:
    """Prompt del reporte final. La evaluación se basa en lo que dijo el candidato; la atención y las emociones
    se presentan como estimaciones del modelo, sin diagnósticos psicológicos ni decisiones de contratación."""
    return f"""Eres un asistente de selección de personal. Acaba de terminar una entrevista simulada de práctica y vas a
        escribir un reporte de retroalimentación para el propio candidato.

        Transcripción de lo que dijo el candidato (viene del reconocimiento de voz y puede tener errores de transcripción):
        {transcript}

        Estimaciones automáticas de la sesión:
        {stats}

        Cómo interpretar esas estimaciones:
        - Las emociones las estima un modelo de visión a partir de la expresión del rostro. Acierta en torno al 85% con
          fotos de laboratorio y menos con una cámara web real; confunde expresiones neutras o concentradas con asco,
          tristeza o ira. Una expresión no indica lo que la persona siente.
        - La atención es el porcentaje de tiempo en que la mirada se estimó dirigida a la pantalla. Mirar a otro lado
          al pensar una respuesta es normal.

        REGLAS:
        1. Basa la evaluación en el contenido de las respuestas: claridad, ejemplos concretos, estructura y relación
           con las preguntas.
        2. Presenta la atención y las emociones solo como datos aproximados del sistema, en una sección breve, con sus
           porcentajes y la advertencia de que son estimaciones automáticas con margen de error.
        3. No hagas diagnósticos ni suposiciones psicológicas o de salud (estrés, burnout, ansiedad, desmotivación,
           depresión, rechazo, etc.) y no relaciones las emociones estimadas con la personalidad o la idoneidad.
        4. No des una recomendación de contratación ni de rechazo. Termina con dos o tres sugerencias concretas para
           mejorar sus respuestas.
        5. No comentes fallas técnicas ni frases sueltas que parezcan errores de transcripción.
        6. Escribe en español, en un tono respetuoso, en no más de 350 palabras.
        7. Responde en HTML (usa <h3>, <p> y <ul>) para mostrarlo directamente en la web. No uses Markdown, SOLO
           etiquetas HTML limpias."""


@app.post("/api/evaluate")
async def evaluate_endpoint(data: EvaluateRequest):
    try:
        api_keys = _get_gemini_api_keys()
        if not api_keys:
            report = "<h2>Modo Simulación</h2><p>No se configuró API Key. Aquí iría el reporte final.</p>"
            agent_trace.record(endpoint="/api/evaluate", session_id=data.session_id,
                               prompt_fields=["transcript", "stats"], mode="simulacion",
                               model=None, reply=report, latency_ms=0.0, error=None)
            return {"report": report}

        eval_prompt = build_eval_prompt(data.transcript, data.stats)
        
        with agent_trace.Timer() as t:
            report_text = _generate_with_fallback(eval_prompt, api_keys)
        agent_trace.record(endpoint="/api/evaluate", session_id=data.session_id,
                           prompt_fields=["transcript", "stats"], prompt=eval_prompt, mode="gemini",
                           model=GEMINI_MODEL, reply=report_text, latency_ms=t.ms, error=None)
        # Limpiar backticks si el LLM los envía por costumbre
        clean_html = report_text.replace("```html", "").replace("```", "")
        
        return {"report": clean_html}
        
    except Exception as e:
        return {"report": f"<p>Error generando el reporte: {str(e)}</p>"}
