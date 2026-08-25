import os
import json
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

# Asegurar que el directorio estático existe
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(os.path.join(STATIC_DIR, "models"), exist_ok=True)

# Montar archivos estáticos para que el Frontend pueda descargar el ONNX y otros assets
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

templates = Jinja2Templates(directory="templates")

class ChatRequest(BaseModel):
    message: str
    emotion: str
    attention: str

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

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
