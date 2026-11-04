# Registro de Progreso - Auditoría y Documentación de Experimentos FER

- **Fecha de inicio:** 2026-10-22 23:55
- **Estado general:** En ejecución
- **Nivel en curso:** Fase 2 - Construcción y Ejecución del Notebook Consolidado (`Experimentos_FER_consolidado.ipynb`)
- **Entorno detectado:** Windows PowerShell, Python venv local (`venv/Scripts/python.exe`), PyTorch 2.5.1+cu121 (CUDA disponible), ONNX Runtime 1.27.0.

---

## Fases del Proyecto

- [x] **Inicialización:** Creación de directorios `entregables/experimentos/{cache,logs,figuras,tablas}` y archivos base de seguimiento.
- [x] **Fase 0: Reconocimiento e Inventario del Directorio**
  - [x] Exploración exhaustiva del árbol de directorios (profundidad 4).
  - [x] Inventario de modelos (`*.pth`, `*.onnx`, etc.) con SHA256 y bytes exactos.
  - [x] Inventario de notebooks celda por celda (`nbformat`).
  - [x] Inventario de scripts, resultados, reportes, figuras y datasets.
  - [x] Comprobación del orden de las 7 clases (Angry:0, Disgust:1, Fear:2, Happy:3, Neutral:4, Sad:5, Surprise:6) y preprocesamiento canónico.
  - [x] Generación de `00_inventario_directorio.md` y `00_inventario_directorio.csv`.
  - [x] Generación preliminar de `mapa_modelos.csv`.
- [x] **Fase 1: Registro de Experimentos (`EXPERIMENTOS.md`)**
  - [x] Identificación y catálogo de todos los experimentos (E01 a E40).
  - [x] Mapeo formal Modelo ↔ Experimento con certeza y evidencia.
  - [x] Actualización de `mapa_modelos.csv`.
  - [x] Redacción de `EXPERIMENTOS.md` con plantilla obligatoria, tablas índices, líneas de tiempo y discrepancias.
  - [x] Generación de `registro_experimentos.json`.
  - [x] Congelación: creación de `EXPERIMENTOS_v1_congelado.md`.
- [ ] **Fase 2: Construcción y Ejecución del Notebook Consolidado**
  - [ ] Script de generación automática `construir_notebook.py`.
  - [ ] Generación del esqueleto completo de `Experimentos_FER_consolidado.ipynb`.
  - [ ] Ejecución y llenado de métricas Nivel 1 (Modelo final, tres familias, CV, Optuna v2).
  - [ ] Ejecución y llenado de métricas Nivel 2 (Campeón histórico, V1, Optuna-1, ablaciones, calibración).
  - [ ] Ejecución y llenado de métricas Nivel 3 (Tempranos, diagnósticos, despliegue, galerías, oclusión).
  - [ ] Comparaciones transversales, pruebas estadísticas (McNemar, Bootstrap, Nadeau-Bengio, Holm).
  - [ ] Generación y exportación de figuras (110 dpi) y tablas CSV.
  - [ ] Ejecución validada con `nbclient` / `jupyter` (0 errores).
  - [ ] Exportación a HTML (`Experimentos_FER_consolidado.html`).
- [ ] **Fase 3: Auditoría y Verificación**
  - [ ] Verificación cruzada (al menos 40 cifras aleatorias vs evidencia primaria).
  - [ ] Verificación de existencia de todas las rutas y hashes.
  - [ ] Redacción de `VERIFICACION.md`.
  - [ ] Actualización final de `DECISIONES.md` y `PREGUNTAS_PENDIENTES.md`.
  - [ ] Mensaje final según directiva 9.
