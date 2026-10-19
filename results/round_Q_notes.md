# Notas de Auditoría y Trazabilidad — Ronda Q

## Q1. Auditoría de `reports/fase7.md` y Propuesta de Sustitución

1. **Contenido Literal e Inspección de Términos:**
   - El contenido íntegro y literal de `reports/fase7.md` se imprimió en la evidencia [EVIDENCIA: results/round_Q_evidence.txt:1-246].
   - La búsqueda literal de la palabra prohibida mediante `git grep --no-index -n CUMPLIDO -- reports/fase7.md` arrojó 8 apariciones correspondientes a los requerimientos de tutoría T1 a T8 en las líneas 16 a 23 [EVIDENCIA: results/round_Q_evidence.txt:247-254].
2. **Script Generador:**
   - La búsqueda en scripts (`git grep --no-index -n "fase7" -- scripts/`) demuestra que el archivo es generado por `scripts/generate_fase7_markdown.py` [EVIDENCIA: results/round_Q_evidence.txt:256-259].
3. **Cobertura del Verificador de Consistencia:**
   - **NO:** El archivo `reports/fase7.md` **no está cubierto** por `scripts/check_consistency_v6.py`.
   - Las listas canónicas `report_files` del verificador están definidas en las líneas 694-701 [EVIDENCIA: results/round_Q_evidence.txt:271-278] y 1370-1377 [EVIDENCIA: results/round_Q_evidence.txt:282-289], restringidas exclusivamente a los 6 reportes oficiales (`fase3.md`, `fase4.md`, `fase5.md`, `fase6.md`, `resumen_ejecutivo.md`, `informe_final_consolidado.md`).
4. **Cifras Citadas en `reports/fase7.md`:**
   - Paridad de gris y píxeles: 10,000 píxeles, coeficientes 0.299, 0.587, 0.114, 5 discrepancias (99.95% coincidencia), aritmética entera 19595, 38470, 7471, 32768, desplazamiento de 16 bits, y 100.00% paridad.
   - Modelo y arquitectura: tamaño 60.6 MB (`best_ft_hibrido_v2.onnx`), latencia de bucle de 500 ms, resolución 224x224, tensor [1, 3, 224, 224], 7 clases, y umbral $L_\infty < 10^{-4}$.
5. **Propuesta de Texto Sustituto (SIN APLICAR en reportes):**
   A continuación se propone la formulación sustituta de la tabla de tutorías para `reports/fase7.md`, eliminando el término objetado, adoptando el estándar "Evidencia: archivo:línea" y desvinculando la cita de latencia hacia el CSV maestro y Fase 5:

```markdown
### Matriz de Cumplimiento de Tutorías (T1 - T8)
| Código | Requerimiento / Observación del Tutor | Estado | Evidencia en Repositorio / Código |
|---|---|---|---|
| **T1** | Justificación del enfoque Edge frente a alternativas Cloud | Verificado | `documentacion/00_estado_actual_AS-IS.md:12-45` |
| **T2** | Diagnóstico formal de matriz de confusión (Disgust y Surprise) | Verificado | `reports/fase2_diagnostico.md:15`, `results/fase2/diagnostico_flujos_error.json:2` |
| **T3** | Comparativa rigurosa entre las tres familias (CNN vs ViT vs Híbrido) | Verificado | `reports/fase5.md:35-50`, `results/final/three_families_statistical_comparison.json:2` |
| **T4** | HPO bayesiano sin fuga de datos y validación cruzada estratificada | Verificado | `reports/fase3.md:20`, `reports/fase4.md:30`, `results/cv/` |
| **T5** | Paridad estricta entre preprocesamiento Python y JavaScript en navegador | Verificado | `documentacion/00_estado_actual_AS-IS.md:75`, `scripts/test_parity_arithmetic.py:1` |
| **T6** | Cuantificación de latencia y huella de memoria en Edge | Verificado | `reports/fase5.md:75-95`, `results/tables/edge_onnx_benchmark_master.csv:2` |
| **T7** | Modularidad y desacoplamiento de mitigaciones frontend (EMA, margen) | Verificado | `reports/fase6.md:40`, `results/fase6/e4_frontend_mitigation_spec.json:2` |
| **T8** | Documentación de arquitectura de software con diagramas UML/Mermaid | Verificado | `documentacion/diagramas/`, `reports/fase7.md:38-238` |
```

---

## Q2. Re-medición Experimental de Latencia ONNX CPU (Batch 1, 250 Corridas)

1. **Metodología y Entorno:**
   - Script implementado: `scripts/recheck_edge_latency.py` [EVIDENCIA: results/round_Q_evidence.txt:291].
   - Salida generada: exclusivamente el archivo nuevo `results/final/edge_latency_recheck.json`.
   - Entorno verificado: `onnxruntime` 1.27.0 en venv, 20 vCPUs lógicas, proveedor `CPUExecutionProvider` [EVIDENCIA: results/round_Q_evidence.txt:309-311].
   - Registro de procesos: se capturó mediante `Get-Process` el top 8 de procesos por CPU previo a cada corrida [EVIDENCIA: results/round_Q_evidence.txt:298-307, 327-336, 356-365].
2. **Resultados de las 3 Corridas Independientes:**
   - **Corrida 1:** Mediana = **8.3529 ms** | p95 = **9.1864 ms** | Media = **8.4224 ms** | std = **0.4984 ms** [EVIDENCIA: results/round_Q_evidence.txt:317-320].
   - **Corrida 2:** Mediana = **8.6243 ms** | p95 = **9.6368 ms** | Media = **8.7138 ms** | std = **0.6208 ms** [EVIDENCIA: results/round_Q_evidence.txt:346-349].
   - **Corrida 3:** Mediana = **8.5185 ms** | p95 = **9.6338 ms** | Media = **8.6427 ms** | std = **0.7794 ms** [EVIDENCIA: results/round_Q_evidence.txt:375-378].
3. **Comparación frente a Cifras Históricas:**
   - **Frente a 8.68 ms (`edge_onnx_benchmark_master.csv`):**
     Las medianas obtenidas (8.35 ms, 8.62 ms, 8.52 ms) replican con alta precisión el valor de 8.68 ms registrado en el CSV maestro oficial y la medición de 8.73 ms de la Ronda H.
   - **Frente a 125.18 ms (`results/final/edge_latency_benchmark.json`):**
     La cifra 125.18 ms es aproximadamente 14 veces más lenta que las mediciones empíricas en CPU.
   - **Atribución Causal:**
     Al no existir telemetría de procesos de la sesión del 2026-10-16T13:47Z que explique por qué aquella ejecución cronometró 125.18 ms, la causa de dicha discrepancia es formalmente **[CAUSA NO ESTABLECIDA]**. Ningún reporte fue modificado.

---

## Q3. Errata Ronda Q en `round_P_notes.md`

Se anexó al final de `results/round_P_notes.md` la sección *"Errata Ronda Q (Q3)"* sin alterar el cuerpo del texto:
- **Q3.a:** Atribución de `[CAUSA NO ESTABLECIDA]` a las hipótesis previas sobre la lista blanca en P1.
- **Q3.b:** Cálculo exacto de tamaños con `os.stat` [EVIDENCIA: results/round_Q_evidence.txt:381-391]:
  * Checkpoint PyTorch: **63,845,578 bytes** (60.887887954711914 MiB, 63.845578 MB).
  * Modelo ONNX: **63,580,262 bytes** (60.634862899780273 MiB, 63.580262 MB).
  * Se aclara que `file_sizes_mb` en los JSONs está en MiB ($1024^2$ bytes), equivalente a 63.58 MB decimales.
- **Q3.c:** Sustitución de *"Se eliminaron"* por *"reformulado en errata"*, demostrando mediante `git grep` que los términos subjetivos siguen presentes en las líneas 29, 42, 43 y 45 del cuerpo de `round_O_notes.md` [EVIDENCIA: results/round_Q_evidence.txt:391-394]. Se precisó la referencia a *"líneas físicas 16862 y 16872 (step_index 16283 y 16293)"*.
- **Q3.d:** Evidencia documental y de código para la latencia titular web (118.52 ms):
  * `results/final/node_web_compat_report.json:10` [EVIDENCIA: results/round_Q_evidence.txt:400].
  * `scripts/make_reports.py:1225` [EVIDENCIA: results/round_Q_evidence.txt:425].

---

## Q4. Ejecución del Verificador de Consistencia Numérica v6

La ejecución de `scripts/check_consistency_v6.py` dentro de la evidencia confirma [EVIDENCIA: results/round_Q_evidence.txt:482-536]:
- **Tokens auditados:** **1,239 tokens** (1,113 en manifiesto, 89.8%; 126 en lista blanca, 10.2%) [EVIDENCIA: results/round_Q_evidence.txt:492].
- **Tokens sin verificar:** **0** en los 6 informes oficiales de tesis.
- **Resultado final:** **0 errores, 0 valores sin verificar** [EVIDENCIA: results/round_Q_evidence.txt:536].
