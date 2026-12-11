# Usabilidad y rendimiento

| Carpeta o archivo | Contenido | Sección del TIC |
|---|---|---|
| `latencia/` | Telemetría de 120 ciclos con la cámara encendida, una sesión por modelo, medida por el equipo de desarrollo el 11 de noviembre de 2026 | 4.5.6, Tabla 21 |
| `estado_animo/` | Prueba de independencia entre el estado de ánimo y las preguntas del agente | 4.5.7 |
| `registro_tareas.csv` | Registro de tareas de la prueba con usuarios, pasado del Formato de Prueba de Usabilidad: una fila por participante y tarea | 4.5.6 |
| `sus_respuestas.csv` | Respuestas al cuestionario SUS (1 a 5), una fila por participante | 4.5.6 |
| `rendimiento_sesiones/` | Telemetría por sesión que descarga la aplicación en el modo prueba con usuarios, con el reporte final de la entrevista | 4.5.6 |
| `reportes_finales/` | Reporte final de cada participante (`reporte_final_P01_M1.md`) y su índice `reportes_finales.csv`, sacados de la telemetría por sesión | 4.5.6 y Apéndice D |
| `instrumentos/` | Consentimiento informado (firma a mano), protocolo y guion del moderador, Formato de Prueba de Usabilidad con el cuestionario SUS y las preguntas finales (Word y PDF) y libro de tabulación | 4.5.6 y Apéndice C |

## Prueba con usuarios (10 participantes)

La prueba mide en la misma sesión la usabilidad (eficacia, eficiencia y satisfacción, ISO 9241-11) y el rendimiento de la aplicación. Se hace en dos computadoras del equipo, PC1 (P01 a P05) y PC2 (P06 a P10), y la moderan Jean Villavicencio y Sebastian Mendieta. El consentimiento se firma a mano y cada sesión se registra en el Formato de Prueba de Usabilidad (`instrumentos/03_Formato_Prueba_Usabilidad`), que se llena encerrando en un círculo la opción o escribiendo un número: la hoja 1 la llena el moderador, la hoja 2 (SUS y preguntas finales) el participante, y la ficha de las computadoras se llena una vez. Sus secciones siguen el Formato Común de la Industria (CIF) de ISO 25062:2025, que reemplazó a ISO/IEC 25062:2006. Los instrumentos están en `instrumentos/`.

1. Abrir Google Chrome en una ventana de invitado y entrar a `http://localhost:8000/?prueba=P01`, con el código del participante (P01 a P10). La cabecera muestra "Sesión de prueba P01".
2. Los participantes impares usan M1 y los pares M4. La duración de la entrevista es "20 Minutos"; el contador de la aplicación solo avanza mientras el candidato responde, por eso el moderador indica cuándo terminar al cumplirse 20 minutos de reloj.
3. Al pulsar "Terminar", la aplicación muestra el reporte final y descarga `rendimiento_P01_M1_<fecha>.json`, que trae la telemetría y el reporte final. Copiarlo a `rendimiento_sesiones/` y marcar "Reporte final guardado: Sí" en la sección 4 del formato. Si la descarga no aparece, el reporte muestra un enlace para descargarlo otra vez. No se toman capturas de pantalla ni fotos del participante.
4. Al terminar, pasar los formatos llenos (escaneados) a `registro_tareas.csv` (resultado: E = éxito sin ayuda, A = éxito con ayuda, F = no completada) y el SUS a `sus_respuestas.csv`; las preguntas finales van a la hoja Preguntas_finales del libro de tabulación. Los consentimientos firmados no se escanean ni se suben.
5. Resumir:

```bash
python scripts/compute_sus.py usabilidad/sus_respuestas.csv --salida results/usabilidad/sus.json
python scripts/resumen_rendimiento_sesiones.py "usabilidad/rendimiento_sesiones/*.json" --csv results/usabilidad/rendimiento_sesiones.csv
python scripts/exportar_reportes_finales.py "usabilidad/rendimiento_sesiones/*.json" --salida usabilidad/reportes_finales
```

### Qué guarda la telemetría por sesión

- Por ciclo de 500 ms: si hubo rostro, tiempo de MediaPipe, del preprocesamiento, de ONNX Runtime Web, del ciclo completo y el intervalo real desde el ciclo anterior.
- Por sesión: ciclos con y sin rostro (tasa de detección), ciclos omitidos, tiempo de respuesta de `/api/chat` en cada turno, tiempo del reporte (`/api/evaluate`), memoria JS (`performance.memory`, solo Chrome), tiempo hasta que la aplicación quedó lista, duración de reloj y datos del equipo que expone el navegador (núcleos lógicos, memoria aproximada, resolución, user agent).
- Al final, el reporte final que vio el participante (`reporte_final`): el resumen en porcentajes de atención y emociones de toda la sesión y la evaluación del LLM, en texto y en HTML sin imágenes.
- No guarda imágenes, video, audio, la emoción o la atención de cada ciclo ni la transcripción. El procesador exacto y la RAM real del equipo se anotan una vez en la ficha de las computadoras del Formato de Prueba de Usabilidad, porque el navegador no los expone.
- Si `llm.simulacion` es `true`, el backend respondió sin clave de Gemini y la sesión no sirve para medir el tiempo del LLM.
