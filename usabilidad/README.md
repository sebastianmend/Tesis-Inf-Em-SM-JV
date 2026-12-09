# Usabilidad y rendimiento

| Carpeta o archivo | Contenido | Sección del TIC |
|---|---|---|
| `latencia/` | Telemetría de 120 ciclos con la cámara encendida, una sesión por modelo, medida por el equipo de desarrollo el 11 de noviembre de 2026 | 4.5.6, Tabla 21 |
| `estado_animo/` | Prueba de independencia entre el estado de ánimo y las preguntas del agente | 4.5.7 |
| `registro_tareas.csv` | Hoja de observación de la prueba con usuarios: una fila por participante y tarea | 4.5.6 |
| `sus_respuestas.csv` | Respuestas al cuestionario SUS (1 a 5), una fila por participante | 4.5.6 |
| `rendimiento_sesiones/` | Telemetría por sesión que descarga la aplicación en el modo prueba con usuarios | 4.5.6 |
| `instrumentos/` | Consentimiento informado, protocolo y guion del moderador, cuestionario SUS con hoja de observación (Word y PDF) y libro de tabulación | 4.5.6 y Apéndice C |

## Prueba con usuarios (10 participantes)

La prueba mide en la misma sesión la usabilidad (eficacia, eficiencia y satisfacción, ISO 9241-11) y el rendimiento de la aplicación en el equipo del participante. Los instrumentos (consentimiento informado, protocolo y guion del moderador, cuestionario SUS, hoja de observación y libro de tabulación) están en `instrumentos/`.

1. Abrir Google Chrome en una ventana de invitado y entrar a `http://localhost:8000/?prueba=P01`, con el código del participante (P01 a P10). La cabecera muestra "Sesión de prueba P01".
2. Los participantes impares usan M1 y los pares M4. La duración de la entrevista es "20 Minutos"; el contador de la aplicación solo avanza mientras el candidato responde, por eso el moderador indica cuándo terminar al cumplirse 20 minutos de reloj.
3. Al pulsar "Terminar", la aplicación descarga `rendimiento_P01_M1_<fecha>.json`. Copiarlo a `rendimiento_sesiones/`. Si la descarga no aparece, el reporte muestra un enlace para descargarlo otra vez.
4. Registrar las tareas en `registro_tareas.csv` (resultado: E = éxito sin ayuda, A = éxito con ayuda, F = no completada) y el SUS en `sus_respuestas.csv`.
5. Resumir:

```bash
python scripts/compute_sus.py usabilidad/sus_respuestas.csv --salida results/usabilidad/sus.json
python scripts/resumen_rendimiento_sesiones.py "usabilidad/rendimiento_sesiones/*.json" --csv results/usabilidad/rendimiento_sesiones.csv
```

### Qué guarda la telemetría por sesión

- Por ciclo de 500 ms: si hubo rostro, tiempo de MediaPipe, del preprocesamiento, de ONNX Runtime Web, del ciclo completo y el intervalo real desde el ciclo anterior.
- Por sesión: ciclos con y sin rostro (tasa de detección), ciclos omitidos, tiempo de respuesta de `/api/chat` en cada turno, tiempo del reporte (`/api/evaluate`), memoria JS (`performance.memory`, solo Chrome), tiempo hasta que la aplicación quedó lista, duración de reloj y datos del equipo que expone el navegador (núcleos lógicos, memoria aproximada, resolución, user agent).
- No guarda imágenes, audio, emociones, estado de atención ni la transcripción. El procesador exacto y la RAM real del equipo se anotan a mano en la hoja de observación, porque el navegador no los expone.
- Si `llm.simulacion` es `true`, el backend respondió sin clave de Gemini y la sesión no sirve para medir el tiempo del LLM.
