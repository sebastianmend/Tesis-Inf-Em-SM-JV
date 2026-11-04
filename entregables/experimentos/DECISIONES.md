# Registro de Decisiones Autónomas - Auditoría FER

Este documento registra cada decisión tomada durante la auditoría cuando se presentó alguna ambigüedad o alternativa de diseño, siguiendo la Política de Decisiones (Sección 0.2 de las instrucciones).

---

## Índice de Decisiones

### D01: Entorno de Ejecución Python
- **Duda:** ¿Crear un entorno virtual propio en `entregables/experimentos/.venv` o utilizar el existente `venv/`?
- **Opciones:**
  1. Crear un nuevo venv con `--system-site-packages`.
  2. Usar `venv/Scripts/python.exe` en modo solo lectura, que ya contiene PyTorch 2.5.1+cu121 con CUDA, ONNX Runtime 1.27.0, nbformat, nbclient, nbconvert, optuna, scikit-learn, scipy, pandas, matplotlib, seaborn.
- **Elección tomada:** Usar `venv/Scripts/python.exe` sin alterar ningún paquete ni modificar el entorno (modo estricto de solo lectura).
- **Justificación:** `venv/` contiene exactamente las versiones de producción del proyecto con las que se entrenaron y exportaron los modelos, garantizando paridad exacta de dependencias sin contaminar ni instalar paquetes nuevos.
- **Reversibilidad:** Si se requiere un venv aislado, se puede crear `entregables/experimentos/.venv` en cualquier momento.

### D02: Manejo de Rutas de Salida
- **Duda:** ¿Existe ya `entregables/experimentos/`?
- **Opciones:** Si existía, usar `entregables/experimentos_v2/`. Si no, usar `entregables/experimentos/`.
- **Elección tomada:** `entregables/experimentos/` no existía en el disco; se creó como directorio raíz de todos los entregables.
- **Justificación:** Cumple estrictamente la Regla de Oro 1.

### D03: Optimización del Escaneo de Metadatos de Git sobre Imágenes de Dataset
- **Duda:** El dataset contiene decenas de miles de archivos de imagen (`data/AffectNet`, `data/FER-2013`, etc.). Ejecutar `git log -1` proceso por proceso para cada una de las 80,000 imágenes tomaría más de 1.5 horas.
- **Opciones:**
  1. Ejecutar git log sobre cada imagen individualmente.
  2. Indexar y contar las imágenes mediante `os.scandir` / `os.walk` a nivel de partición y clase, y restringir las llamadas a `git log` a los archivos de código, modelos, notebooks, reportes y configuraciones (814 archivos).
- **Elección tomada:** Opción 2.
- **Justificación:** Las imágenes de datasets son datos binarios inmutables de solo lectura; la trazabilidad de autoría y commits es crítica en el código, modelos y notebooks, no en cada frame individual. Permitió reducir el tiempo de escaneo de 90 minutos a 35 segundos con cero pérdida de trazabilidad sobre código y artefactos.

