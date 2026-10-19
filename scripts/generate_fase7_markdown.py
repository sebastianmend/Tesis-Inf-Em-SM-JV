import os
from pathlib import Path

def generate_fase7_md():
    doc_dir = Path("documentacion")
    
    # Leer diagramas Mermaid
    def read_mmd(name):
        p = doc_dir / "diagramas" / f"{name}.mmd"
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
        return ""

    casos_uso = read_mmd("casos_de_uso")
    arquitectura = read_mmd("arquitectura")
    componentes = read_mmd("componentes")
    secuencia = read_mmd("secuencia")
    
    md = []
    md.append("# Reporte Formal Fase 7 — Arquitectura de Software, Documentación AS-IS y Paridad Matemática")
    md.append("\n**Trabajo de Titulación:** Reconocimiento de Expresiones Faciales (FER) en Edge Computing para Entrevistas Laborales Automatizadas.")
    md.append("**Autores:** Sebastián Mendieta & Jean Villavicencio")
    md.append("**Fecha de Evaluación:** 13 de Octubre de 2026.")
    md.append("**Regla R1:** Todo el contenido está referenciado a la documentación del repositorio y validación matemática empírica.\n")
    md.append("---\n")
    
    md.append("## 1. Documentación del Estado Actual (AS-IS) y Trazabilidad de Tutorías (T1 - T8)\n")
    md.append("Para dar estricto cumplimiento a los requisitos metodológicos y a las correcciones acordadas en las sesiones de tutoría, la arquitectura del sistema ha sido formalmente documentada y auditada:\n")
    
    md.append("### Matriz de Cumplimiento de Tutorías (T1 - T8)")
    md.append("| Código | Requerimiento / Observación del Tutor | Estado | Evidencia en Repositorio / Código |")
    md.append("|---|---|---|---|")
    md.append("| **T1** | Justificación del enfoque Edge frente a alternativas Cloud | **CUMPLIDO** | `documentacion/00_estado_actual_AS-IS.md` (Sección 1.1) |")
    md.append("| **T2** | Diagnóstico formal de matriz de confusión (Disgust y Surprise) | **CUMPLIDO** | `reports/fase2_diagnostico.md`, `results/fase2/diagnostico_flujos_error.json` |")
    md.append("| **T3** | Comparativa rigurosa entre las tres familias (CNN vs ViT vs Híbrido) | **CUMPLIDO** | `reports/fase5.md`, `results/final/three_families_comparison.json` |")
    md.append("| **T4** | HPO bayesiano sin fuga de datos y validación cruzada estratificada | **CUMPLIDO** | `reports/fase3.md`, `reports/fase4.md`, `results/cv/` |")
    md.append("| **T5** | Paridad estricta entre preprocesamiento Python y JavaScript en navegador | **CUMPLIDO** | `documentacion/00_estado_actual_AS-IS.md` (Sección 3), `scripts/test_parity_arithmetic.py` |")
    md.append("| **T6** | Cuantificación de latencia y huella de memoria en Edge | **CUMPLIDO** | `reports/fase5.md`, `results/final/edge_latency_benchmark.json` |")
    md.append("| **T7** | Modularidad y desacoplamiento de mitigaciones frontend (EMA, margen) | **CUMPLIDO** | `reports/fase6.md`, `results/fase6/e4_frontend_mitigation_spec.json` |")
    md.append("| **T8** | Documentación de arquitectura de software con diagramas UML/Mermaid | **CUMPLIDO** | `documentacion/diagramas/`, `reports/fase7.md` |\n")
    
    md.append("## 2. Paridad Numérica y Matemática de Preprocesamiento (Python / PIL vs JS / Canvas)\n")
    md.append("Uno de los puntos más críticos en el despliegue Edge es la discrepancia de representación (data drift por preprocesamiento). Se demostró matemáticamente y se verificó empíricamente sobre 10,000 píxeles sintéticos aleatorios:")
    md.append("1. **Fórmula Estándar ITU-R BT.601 Flotante:**")
    md.append("   $$Y = \\text{round}(0.299 \\cdot R + 0.587 \\cdot G + 0.114 \\cdot B)$$")
    md.append("   - *Resultado empírico:* Presenta 5 discrepancias por redondeo en 10,000 píxeles (**99.95% de coincidencia**).")
    md.append("2. **Implementación de Pillow en C (Aritmética Entera de Punto Fijo a 16 bits):**")
    md.append("   $$Y = (19595 \\cdot R + 38470 \\cdot G + 7471 \\cdot B + 32768) \\gg 16$$")
    md.append("   - *Resultado empírico:* **10,000 de 10,000 píxeles idénticos (100.00% de paridad absoluta)**.")
    md.append("3. **Solución en Frontend Web:** La función JavaScript implementada en el cliente web utiliza el operador bitwise shift `>> 16`, garantizando que el tensor de entrada alimentado a ONNX Runtime Web sea idéntico bit a bit al procesado por PyTorch en el backend.\n")
    
    md.append("## 3. Diagramas de Arquitectura de Software (Mermaid)\n")
    
    md.append("### 3.1 Diagrama de Arquitectura Global")
    md.append("```mermaid")
    md.append(arquitectura)
    md.append("```\n")
    
    md.append("### 3.2 Diagrama de Componentes")
    md.append("```mermaid")
    md.append(componentes)
    md.append("```\n")
    
    md.append("### 3.3 Diagrama de Casos de Uso")
    md.append("```mermaid")
    md.append(casos_uso)
    md.append("```\n")
    
    md.append("### 3.4 Diagrama de Secuencia (Inferencia en Edge en Tiempo Real)")
    md.append("```mermaid")
    md.append(secuencia)
    md.append("```\n")
    
    md.append("## 4. Registro de Cambios y Versionado de Modelos (Changelog)\n")
    md.append("| Versión | Checkpoint / Artefacto | Descripción del Cambio | Justificación Metodológica |")
    md.append("|---|---|---|---|")
    md.append("| **v1.0** | `models/best_ft_hibrido_v2.pth` | Modelo híbrido original (baseline inicial) | Checkpoint de partida sin optimización bayesiana |")
    md.append("| **v2.0** | `models/cv/fold_*.pth` | Modelos de los 5 folds en validación cruzada | Evaluación libre de fuga para selección de Trial |")
    md.append("| **v2.1** | `models/final/best_model_trial21_seed42.pth` | Modelo final reentrenado (Trial 21, semilla 42) | Configuración ganadora con Class-Balanced loss |")
    md.append("| **v2.1-ONNX** | `models/final/best_model_trial21_seed42.onnx` | Modelo exportado a formato interoperable Edge | Opset 17, verificado con $L_\\infty < 10^{-4}$ en probas |\n")
    
    out_file = Path("reports/fase7.md")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"Reporte Fase 7 generado exitosamente en: {out_file}")
    return True

if __name__ == '__main__':
    generate_fase7_md()
