# Tesis-Inf-Em-SM-JV

Trabajo de Integración Curricular (TIC): reconocimiento de expresiones faciales en el navegador para un prototipo de entrevistas de video asíncronas.

Autores: Sebastian Felipe Mendieta Lima y Jean Daniel Villavicencio Samaniego.

## Qué contiene

El TIC compara cuatro modelos entrenados en RAF-DB y evaluados además en FER-2013 (solo como prueba fuera de dominio):

| Modelo | Arquitectura | Exactitud RAF-DB | Exactitud FER-2013 | ONNX (MB) | Mediana WASM (ms) |
|---|---|---|---|---|---|
| M1 | CNN pura, EfficientNet-B0 (modelo desplegado) | 85.92% | 49.12% | 16.06 | 81.05 |
| M2 | MobileViT-Small | 84.65% | 47.17% | 20.05 | 243.81 |
| M3 | Híbrido EfficientNet-B0 + Transformer Encoder, receta manual | 75.78% | 42.35% | 63.58 | 141.22 |
| M4 | El mismo híbrido con la receta del Trial 21 de Optuna v2 | 84.16% | 48.57% | 63.58 | 139.63 |

Fuentes: `results/notebook_4m/tabla_maestra.csv` y `results/final/wasm_benchmark_all_models.json` (ONNX Runtime en CPU FP32; WebAssembly con onnxruntime-web 1.14.0 en Node.js, un hilo, Intel Core i7-12700H).

## Estructura

- `app.py`, `templates/index.html`, `static/`: prototipo web. La aplicación solo ofrece M1 (por defecto) y M4 (recomendado cuando hay oclusiones). FastAPI sirve la página, los dos modelos ONNX, `/api/models` y los endpoints `/api/chat` y `/api/evaluate` (Google Gemini). La inferencia facial corre en el navegador con MediaPipe Face Landmarker y ONNX Runtime Web (WebAssembly); el video no sale del dispositivo.
- `models/`: pesos y modelos ONNX (`models/final/` contiene M1, M2 y M4; `models/best_ft_hibrido_v2.onnx` es M3).
- `notebooks/`: cuadernos de exploración, entrenamiento y el consolidado de los cuatro modelos.
- `scripts/`: entrenamiento, búsqueda con Optuna, validación cruzada, evaluación, pruebas estadísticas, oclusión y mediciones de latencia y memoria.
- `results/`, `reports/`, `figures/`: métricas, predicciones, informes por fase y figuras generadas por los scripts.
- `documentacion/`: documentación técnica y diagramas del sistema.
- `data/`: conjuntos de datos locales (RAF-DB, FER-2013, AffectNet, CK+ y KDEF).

## Ejecutar el prototipo

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...   # opcional; sin la clave, el backend responde en modo simulación
uvicorn app:app --reload
```

Luego abrir `http://localhost:8000` en Chrome y permitir el acceso a la cámara y al micrófono. Con `http://localhost:8000/?dev=1` se muestran las herramientas de medición de latencia y la duración de prueba de 1 minuto.

## Reproducir mediciones

```bash
npm install                                        # onnxruntime-web 1.14.0
node scripts/benchmark_wasm_all_models.js          # latencia WebAssembly de M1 a M4
node scripts/measure_wasm_memory.js                # memoria máxima del proceso por modelo
python scripts/run_occlusion_four_models_onnx.py   # oclusión por bandas en los cuatro modelos
```
