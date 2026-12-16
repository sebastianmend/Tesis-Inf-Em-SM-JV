# Usabilidad y rendimiento

| Carpeta o archivo | Contenido | Sección del TIC |
|---|---|---|
| `latencia/` | Telemetría de 120 ciclos con la cámara encendida, una sesión por modelo, medida por el equipo de desarrollo el 11 de noviembre de 2026 | 4.5.6, Tabla 21 |
| `estado_animo/` | Prueba de independencia entre el estado de ánimo y las preguntas del agente | 4.5.7 |
| `formularios/crear_formulario.gs` | Script de Google Apps Script que crea el formulario de Google de la prueba y su hoja de respuestas | 4.5.9 y Apéndice C |
| `sesiones.csv`, `registro_tareas.csv`, `tareas_tabla.csv`, `sus_respuestas.csv`, `preguntas_finales.csv` | Respuestas del formulario pasadas a CSV con `scripts/importar_formularios.py` (`registro_tareas.csv` y `sus_respuestas.csv` traen las filas vacías de P01 a P10; el script crea los demás) | 4.5.9 |
| `rendimiento_sesiones/` | Telemetría por sesión que descarga la aplicación en el modo prueba con usuarios, con el reporte final de la entrevista | 4.5.9 |
| `reportes_finales/` | Reporte final de cada participante (`reporte_final_P01_M1.md`) y su índice `reportes_finales.csv`, sacados de la telemetría por sesión | 4.5.9 y Apéndice D |
| `instrumentos/` | Consentimiento informado de una hoja (firma a mano), guía corta de la prueba y libro de tabulación | 4.5.9 y Apéndice C |

## Prueba con usuarios (10 participantes)

La prueba mide en la misma sesión la usabilidad (eficacia, eficiencia y satisfacción, ISO 9241-11) y el rendimiento de la aplicación. Dura unos 20 minutos por participante, con una entrevista de 10 minutos de reloj. Se hace en dos computadoras del equipo, PC1 (P01 a P05, MacBook Pro con Apple M4 y 16 GB) y PC2 (P06 a P10, MacBook Air con Apple M1 y 8 GB), y la moderan Jean Villavicencio y Sebastian Mendieta. El consentimiento es una hoja que se firma a mano y no se sube. Todo lo demás se llena en un solo formulario de Google por participante: la página 1 la llena el moderador (código, perfil, resultado de T1 a T3 y tiempos) y la página 2 el participante (las 10 frases del SUS y tres preguntas cortas). La guía es `instrumentos/02_Guia_Prueba_Usabilidad`.

### Crear el formulario (una sola vez)

1. Entrar a <https://script.google.com> con la cuenta de Google del equipo y crear un proyecto nuevo.
2. Borrar el contenido de `Código.gs`, pegar el de `formularios/crear_formulario.gs` y guardar.
3. Elegir la función `crearFormulario` y pulsar "Ejecutar". La primera vez Google pide autorizar el acceso a Formularios, Hojas y Drive.
4. Al terminar quedan en la carpeta "Prueba de usabilidad TIC" de Drive el formulario "Prueba de usabilidad · TIC UTPL" y la hoja "Prueba de usabilidad · Respuestas". Los enlaces para llenar y para editar están en la pestaña "Enlaces" de esa hoja y en el registro de ejecución.

El formulario no pide correo ni nombre. Si se cambia el título de una pregunta, `scripts/importar_formularios.py` avisa que falta y no importa nada.

### Cada sesión

1. Abrir Google Chrome en una ventana de invitado y entrar a `http://localhost:8000`. La aplicación registra el rendimiento de cada entrevista y no muestra ningún código.
2. Los participantes impares usan M1 y los pares M4. La duración de la entrevista es "10 Minutos". El contador de la aplicación solo avanza mientras el candidato responde, por eso el moderador avisa al cumplirse 10 minutos de reloj desde que se pulsó "Iniciar Entrevista".
3. Al pulsar "Terminar", la aplicación muestra una pantalla de carga y luego el reporte final. Debajo del reporte, el moderador escribe el código del participante (P01 a P15; sirve P3 o P03) y pulsa "Guardar archivo de la sesión", que descarga `rendimiento_P01_M1_<fecha>.json`, que trae la telemetría y el reporte final. Copiarlo a `rendimiento_sesiones/` y marcar "Sí" en la pregunta del archivo descargado. Si la descarga no aparece, el reporte muestra un enlace para descargarlo otra vez. No se toman capturas de pantalla ni fotos del participante.
4. Llenar la página 1 del formulario y pasarle la computadora al participante para la página 2.

### Al terminar las 10 sesiones

1. Descargar la hoja "Prueba de usabilidad · Respuestas" como Excel (Archivo > Descargar > Microsoft Excel).
2. Pasar las respuestas a CSV y resumir:

```bash
python scripts/importar_formularios.py --xlsx respuestas.xlsx
python scripts/compute_sus.py usabilidad/sus_respuestas.csv --salida results/usabilidad/sus.json
python scripts/resumen_rendimiento_sesiones.py "usabilidad/rendimiento_sesiones/*.json" --csv results/usabilidad/rendimiento_sesiones.csv
python scripts/exportar_reportes_finales.py "usabilidad/rendimiento_sesiones/*.json" --salida usabilidad/reportes_finales
```

3. Pegar los CSV en el libro `instrumentos/03_Tabulacion_Pruebas_Usabilidad_Rendimiento.xlsx` como dice su hoja Instrucciones. La hoja Tablas_TIC da los valores de las Tablas 24, 25 y 26 (Sección 4.5.9) y D2 (Apéndice D) del TIC.

### Qué guarda la telemetría por sesión

- Por ciclo de 500 ms: si hubo rostro, tiempo de MediaPipe, del preprocesamiento, de ONNX Runtime Web, del ciclo completo y el intervalo real desde el ciclo anterior.
- Por sesión: ciclos con y sin rostro (tasa de detección), ciclos omitidos, tiempo de respuesta de `/api/chat` en cada turno, tiempo del reporte (`/api/evaluate`), memoria JS (`performance.memory`, solo Chrome), tiempo hasta que la aplicación quedó lista, duración de reloj y datos del equipo que expone el navegador (núcleos lógicos, memoria aproximada, resolución, user agent).
- Al final, el reporte final que vio el participante (`reporte_final`): el resumen en porcentajes de atención y emociones de toda la sesión y la evaluación del LLM, en texto y en HTML sin imágenes.
- No guarda imágenes, video, audio, la emoción o la atención de cada ciclo ni la transcripción. El procesador exacto y la RAM real del equipo están en la ficha de las computadoras de la guía y los agrega `scripts/importar_formularios.py`, porque el navegador no los expone.
- Si `llm.simulacion` es `true`, el backend respondió sin clave de Gemini y la sesión no sirve para medir el tiempo del LLM.
