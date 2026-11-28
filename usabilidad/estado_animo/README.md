# Prueba de estados de ánimo

Objetivo: comprobar que el estado de ánimo del candidato no influye en las preguntas del reclutador virtual (preguntas a ciegas) y sí aparece en el reporte final.

1. Prueba automática, sin LLM real: `python -m pytest tests/test_preguntas_a_ciegas.py -v`. Simula una entrevista con perfil triste y otra con perfil feliz y comprueba que los prompts de cada turno son idénticos.
2. Prueba con Gemini real: con el servidor en marcha y `GEMINI_API_KEY` definida, `python scripts/prueba_estado_animo.py --reps 5`. Guarda `resultados_<fecha>.csv` y `resumen_<fecha>.json` en esta carpeta.
3. Prueba con personas: dos sesiones por participante con el mismo guion de respuestas, una con expresión triste y otra con expresión feliz. Registrar cada turno en `registro_sesiones_plantilla.csv`; el `session_id` y la huella del prompt están en `logs/agent_trace/`.
