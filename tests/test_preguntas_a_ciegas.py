"""Prueba de independencia entre el estado de ánimo y las preguntas del agente.

Se simulan dos entrevistas con las mismas respuestas del candidato: en una el
navegador reporta "Triste" y en la otra "Feliz" (con distinta atención). El LLM
se sustituye por un doble que registra el prompt recibido. Si las preguntas se
generan a ciegas, los prompts de cada turno deben ser idénticos y la traza
debe mostrar que solo el campo "message" entró al prompt.
Ejecutar: python -m pytest tests/test_preguntas_a_ciegas.py -v
"""
import json
import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RESPUESTAS = [
    "Trabajé dos años como desarrollador backend en una empresa de logística.",
    "Mi mayor logro fue reducir a la mitad el tiempo de respuesta de una API.",
    "Me cuesta delegar, pero estoy aprendiendo a confiar más en el equipo.",
]
PERFILES = {
    "triste": {"emotion": "Triste", "attention": "Fuera de pantalla"},
    "feliz": {"emotion": "Feliz", "attention": "Pantalla"},
}


class _Resp:
    def __init__(self, text):
        self.text = text


class _ModeloDoble:
    prompts = []

    def __init__(self, name):
        self.name = name

    def generate_content(self, prompt):
        _ModeloDoble.prompts.append(prompt)
        return _Resp(f"Pregunta simulada {len(_ModeloDoble.prompts)}")


@pytest.fixture()
def cliente(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "clave-de-prueba")
    import agent_trace
    monkeypatch.setattr(agent_trace, "TRACE_DIR", str(tmp_path))
    import app as app_mod
    monkeypatch.setattr(app_mod.genai, "configure", lambda **k: None)
    monkeypatch.setattr(app_mod.genai, "GenerativeModel", _ModeloDoble)
    _ModeloDoble.prompts = []
    return TestClient(app_mod.app), tmp_path


def _entrevista(client, perfil, sid):
    for i, texto in enumerate(RESPUESTAS, 1):
        # El cuerpo incluye la emoción a propósito, como lo haría un cliente antiguo
        r = client.post("/api/chat", json={"message": texto, "session_id": sid, "turn": i, **PERFILES[perfil]})
        assert r.status_code == 200


def test_prompts_identicos_triste_vs_feliz(cliente):
    client, trace_dir = cliente
    _entrevista(client, "triste", "sesion-triste")
    _entrevista(client, "feliz", "sesion-feliz")
    triste, feliz = _ModeloDoble.prompts[:3], _ModeloDoble.prompts[3:]
    assert triste == feliz
    for p in _ModeloDoble.prompts:
        for palabra in ("Triste", "Feliz", "Fuera de pantalla", "emoción", "atención visual"):
            assert palabra not in p

    eventos = [json.loads(l) for f in os.listdir(trace_dir) for l in open(os.path.join(trace_dir, f), encoding="utf-8")]
    chat = [e for e in eventos if e["endpoint"] == "/api/chat"]
    assert len(chat) == 6
    por_sesion = {s: [e["prompt_sha256"] for e in chat if e["session_id"] == s] for s in ("sesion-triste", "sesion-feliz")}
    assert por_sesion["sesion-triste"] == por_sesion["sesion-feliz"]
    for e in chat:
        assert "emotion" in e["received_fields"]  # llegó del cliente...
        assert e["prompt_fields"] == ["message"]  # ...pero no entró al prompt


def test_reporte_final_si_usa_emociones(cliente):
    client, _ = cliente
    stats = "El candidato miró a la pantalla el 80% del tiempo. Desglose de emociones: Triste (60%), Neutral (40%)."
    client.post("/api/evaluate", json={"transcript": "Candidato: hola", "stats": stats, "session_id": "s"})
    assert "Triste (60%)" in _ModeloDoble.prompts[-1]


def test_reporte_final_sin_diagnosticos():
    """El reporte presenta las emociones como estimaciones y no pide diagnósticos ni decisiones de contratación."""
    from app import build_eval_prompt
    p = build_eval_prompt('Trabajé diez años en mantenimiento vial.', 'Desglose de emociones: Asco: 32%.')
    assert 'Trabajé diez años en mantenimiento vial.' in p and 'Asco: 32%' in p
    assert 'psicólogo' not in p
    assert 'No hagas diagnósticos' in p and 'No des una recomendación de contratación' in p
    assert 'margen de error' in p
