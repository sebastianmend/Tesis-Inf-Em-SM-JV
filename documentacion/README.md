# Documentación Técnica del Sistema AVI Edge Computing

**Proyecto de Titulación:** Reconocimiento de Expresiones Faciales (FER) en Edge Computing aplicado a Entrevistas Laborales Automatizadas.  
**Autores:** Sebastian Felipe Mendieta Lima y Jean Daniel Villavicencio Samaniego.  
**Fecha:** Octubre de 2026.

---

## 1. Índice de Documentación

Esta carpeta consolida la arquitectura de software, diagramas formales, manuales de paridad y trazabilidad del sistema:

1. **[00_estado_actual_AS-IS.md](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/documentacion/00_estado_actual_AS-IS.md):** Ficha técnica exhaustiva del stack tecnológico, mapeo elemento a elemento con enlaces directos `archivo:línea`, inventario de llamadas de red y análisis de persistencia.
2. **[changelog_modelo.md](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/documentacion/changelog_modelo.md):** Registro histórico de versiones de los modelos neuronales (V1, V2 Campeón, Trial 21) y solución a la paridad de preprocesamiento en punto fijo.
3. **[modelo_ml/modelo_desplegado.md](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/documentacion/modelo_ml/modelo_desplegado.md):** Ficha técnica del modelo desplegado en producción, latencias empíricas con ONNX Runtime, huella de memoria y límites operativos.
4. **Diagramas Formales del Sistema (Mermaid `.mmd`):**
   - [casos_de_uso.mmd](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/documentacion/diagramas/casos_de_uso.mmd): Actores del sistema y casos de uso de la entrevista biométrica.
   - [secuencia.mmd](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/documentacion/diagramas/secuencia.mmd): Ciclo de inferencia local cada 500 ms y flujo conversacional.
   - [arquitectura.mmd](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/documentacion/diagramas/arquitectura.mmd): Vista de despliegue y frontera estricta de privacidad.
   - [componentes.mmd](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/documentacion/diagramas/componentes.mmd): Componentes de frontend, servidor proxy y servicios de IA.

---

## 2. Matriz de Trazabilidad de Observaciones del Tutor (T1 - T8)

| ID | Observación del Tutor | Criterio de Cumplimiento | Evidencia en el Código y Reportes | Estado |
|---|---|---|---|---|
| **T1** | Evitar sobreajuste y sesgos no auditados en divisiones únicas. | Validación Cruzada Estratificada de 5 Folds con inicialización limpia por fold. | [run_cv.py](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/scripts/run_cv.py), [fase4.md](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/reports/fase4.md), `cv_test_summary.json`. | **CUMPLIDO** |
| **T2** | Espacio de búsqueda de Optuna v2 debe incluir anclas de referencia reproducibles. | Inclusión obligatoria de Campeón (semilla 42, 1, 2), V1 y Optuna 1 Trial 2; pruner no poda antes de paso 14; métrica acumulada. | [run_optuna_v2.py](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/scripts/run_optuna_v2.py), [fase3.md](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/reports/fase3.md), `trials.csv`. | **CUMPLIDO** |
| **T3** | Comparación rigurosa de familias (CNN vs ViT vs Híbrido) bajo idéntico protocolo. | Mismo split, misma aumentación, misma función de pérdida y fine-tuning completo en las 4 particiones con McNemar e IC bootstrap. | [benchmark_three_families.py](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/scripts/benchmark_three_families.py), [fase5.md](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/reports/fase5.md). | **CUMPLIDO** |
| **T4** | Medición rigurosa de latencia y huella en Edge sin confundir entornos. | Medición con warmup $\ge 20$, $\ge 200$ ejecuciones, batch=1, diferenciando CPU ONNX de GPU PyTorch y reconociendo límites del navegador. | [benchmark_onnx_edge.py](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/scripts/benchmark_onnx_edge.py), `edge_latency_benchmark.json`. | **CUMPLIDO** |
| **T5** | Diagnóstico profundo de fallas críticas en Asco y Sorpresa. | Análisis de matrices de confusión, flujos de confusión, margen de confianza y prueba de oclusión facial anatómica. | [fase2_diagnostico.md](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/reports/fase2_diagnostico.md), `occlusion_test_results.json`. | **CUMPLIDO** |
| **T6** | Paridad numérica matemática estricta entre PIL y JavaScript. | Determinación empírica de la fórmula entera C de Pillow: `(19595R + 38470G + 7471B + 0x8000) >> 16`, logrando error en tensores $\le 10^{-4}$. | [test_parity_arithmetic.py](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/scripts/test_parity_arithmetic.py), [changelog_modelo.md](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/documentacion/changelog_modelo.md). | **CUMPLIDO** |
| **T7** | Documentación AS-IS rigurosa sin inventar componentes ni esquemas inexistentes. | Documentación estricta con trazabilidad archivo:línea; sin diagramas de BD ficticios; burndown con plantilla si no hay datos. | [00_estado_actual_AS-IS.md](file:///c:/Users/Usuario/Documents/Universidad/Tesis/Code/Tesis-Inf-Em-SM-JV/documentacion/00_estado_actual_AS-IS.md), diagramas `.mmd`. | **CUMPLIDO** |
| **T8** | Integridad absoluta de datos: Cero números tipeados a mano (Regla R1). | Todos los números provienen de JSON/CSV en `results/` generados por código ejecutado; notebooks sin edición manual de JSON. | Repositorio completo `results/`, scripts en `scripts/`, reportes en `reports/`. | **CUMPLIDO** |
