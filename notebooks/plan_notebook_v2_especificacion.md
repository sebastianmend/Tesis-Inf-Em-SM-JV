# Especificación Técnica — `fase2_modelado_evaluacion_v2.ipynb`
## Documento de construcción para agente de IA (Lead MLOps Engineer)

> **Rol del ejecutor:** Actúa como Lead MLOps Engineer / Investigador en Visión por Computadora especializado en Edge Computing. Este documento es una especificación de ingeniería, no una sugerencia — cada bloque tiene un objetivo, una justificación y un criterio de validación medible. Ejecuta en orden. No omitas ningún bloque sin justificarlo explícitamente en una celda markdown del notebook resultante.

---

## 🚨 0. Diagnóstico previo — LEE ESTO ANTES DE TOCAR CÓDIGO

### El síntoma reportado
Al probar el modelo **ya desplegado en el navegador** (ONNX Runtime Web, cámara en vivo), una cara neutral se clasifica consistentemente como **"Asco" (Disgust)**. Esto ocurrió en producción, **no** dentro del notebook Python.

### Por qué esto importa para el alcance de este documento
Existen tres hipótesis de causa raíz, y **este notebook solo puede atacar directamente una de ellas**:

| # | Hipótesis | ¿La resuelve este notebook? |
|---|---|---|
| 1 | **Sobre-corrección de la Weighted Cross-Entropy** (el modelo real, entrenado, tiene sesgo aprendido hacia Disgust) | ✅ Sí — Bloque 8 (nueva función de pérdida) |
| 2 | **Desajuste de preprocesamiento Python↔JavaScript** (resize, orden de canales, normalización, o el frame de la webcam no está recortado a la cara de la misma forma que las imágenes de entrenamiento) | ⚠️ Este notebook **no puede corregir código JS que no está en su alcance**, pero SÍ debe producir los artefactos de verificación numérica (Bloque 1) para que se pueda diagnosticar con certeza, no con conjeturas |
| 3 | **Ambigüedad de etiqueta Neutral↔Disgust** en RAF-DB/FER-2013 (ruido de anotación humana documentado en la literatura de FER) | 🟡 Parcialmente — Bloque 9 (análisis dirigido) + calibración (Bloque 8b) mitigan el impacto, no eliminan la causa |

**Regla de oro para el agente ejecutor:** No reportes "problema resuelto" solo porque el accuracy global subió. La métrica de éxito de este notebook v2 es específica: **la precisión y el recall de la clase Disgust deben mejorar de forma medible y documentada**, y debe existir un artefacto de paridad de preprocesamiento verificable fuera de este notebook. Si al final del notebook la matriz de confusión sigue mostrando que Neutral se confunde masivamente con Disgust, el notebook debe decirlo explícitamente en la conclusión — no maquillarlo.

### Baseline v1 (para comparación obligatoria en todo el documento)

| Métrica | RAF-DB (in-domain) | FER-2013 (out-of-domain) |
|---|---|---|
| Accuracy | 61.80% | 36.29% |
| Balanced Accuracy | 61.91% | 36.29% |
| F1-Macro | 0.5460 | 0.3288 |
| MCC | 0.5395 | 0.2614 |
| Kappa | 0.5287 | 0.2545 |
| **Disgust — Precision / Recall / F1** | **0.25 / 0.51 / 0.33** | **0.05 / 0.32 / 0.08** |
| Latencia | 3.72 ms/img | 3.51 ms/img |

Estas cifras deben quedar hardcodeadas como constantes al inicio del notebook v2 (`V1_BASELINE = {...}`) para poder imprimir automáticamente el delta v1→v2 en cada fase de evaluación.

---

## 1. Objetivo y alcance

Construir `fase2_modelado_evaluacion_v2.ipynb` como archivo **nuevo e independiente** — **nunca sobrescribir ni modificar** `fase2_modelado_evaluacion.ipynb` (es el artefacto de tesis ya evaluado/aprobado; debe quedar intacto como evidencia de la iteración v1).

Alcance confirmado por el usuario: **arreglar el sesgo hacia "Asco" + implementar todas las mejoras identificadas en la auditoría de v1**:
- Positional Encoding en el Transformer del modelo Híbrido
- Learning Rate discriminativa en Fine-Tuning
- Épocas basadas en convergencia (no números fijos arbitrarios) en Fase 0.5, 1.5 y A
- Corrección de la metodología de uso del test set (dejar de usarlo para decisiones de diseño)
- Eliminación del registro duplicado de módulos en `HybridFERModel`
- Verificación de paridad ONNX↔PyTorch

Más las adiciones nuevas específicas para el problema de Asco (detalladas abajo).

---

## 2. Reglas no negociables (heredadas del proyecto de tesis)

- RAM/VRAM del proceso Python **< 2048 MB** en todo momento — audita por fase, no solo al final.
- Datasets: **estrictamente RAF-DB y FER-2013**. No se agregan datasets nuevos ni imágenes de webcam reales (no las tenemos etiquetadas ni con visto bueno del comité).
- No usar SMOTE ni oversampling que materialice copias en memoria — cualquier técnica de balanceo debe operar a nivel de función de pérdida o muestreo del `DataLoader`, no de duplicación física del dataset.
- Metodología CRISP-DM / CRISP-ML(Q): cada cambio debe estar acompañado de una celda markdown que explique el "por qué" antes del código.
- Métricas obligatorias en cada evaluación: Accuracy, Balanced-Accuracy, F1 (Macro/Weighted), Precision, Recall, MCC, Kappa, Latencia (ms/img).

---

## 3. Convención de archivos y estructura

```
fase2_modelado_evaluacion_v2.ipynb        # el notebook nuevo
/models_v2/
    best_hybrid_model_v2.pth
    hybrid_fer_v2.onnx
/preprocessing_parity/
    sample_01.png ... sample_08.png        # imágenes de referencia (crudas, sin procesar)
    expected_tensors.json                  # tensor esperado por imagen tras el pipeline canónico
    expected_predictions.json              # logits/probabilidades esperadas del modelo para cada imagen
    calibration.json                       # temperatura de calibración (ver Bloque 8b)
```

Estos tres artefactos de `/preprocessing_parity/` son el entregable más importante para descartar la Hipótesis #2 (bug de JS) — sin ellos, cualquier debugging del navegador es a ciegas.

---

## 4. Bloque 0 — Setup y utilidades compartidas (nuevo respecto a v1)

```python
import random, os, json
import numpy as np
import torch, torch.nn as nn, torchvision
from pathlib import Path

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)

import psutil
def ram_checkpoint(label):
    """Auditoría de RAM por fase — a diferencia de v1, se llama después de CADA fase mayor, no solo al final."""
    process = psutil.Process(os.getpid())
    mb = process.memory_info().rss / (1024 ** 2)
    status = "✅ OK" if mb < 2048 else "🔴 EXCEDE LÍMITE"
    print(f"[RAM CHECKPOINT · {label}] {mb:.2f} MB / 2048 MB — {status}")
    return mb

RAM_LOG = {}  # se va llenando fase por fase, para la tabla comparativa del resumen ejecutivo
```

**Por qué:** El crash de v1 ocurrió en la última celda con RAM ya al 93% del límite, y el orden de ejecución no lineal (`In[14]→In[18]→In[16]→None`) impidió saber en qué fase se acumuló la memoria. `ram_checkpoint()` debe invocarse al cierre de cada Fase (0.5, 1, 1.5, 2, A, B, Análisis Granular, ONNX) para tener una curva de memoria completa, no un solo punto final. Guarda cada valor en `RAM_LOG['<fase>'] = mb` para poder graficarlo en el resumen ejecutivo.

**Regla de higiene de memoria (nueva):** después de cada Fase mayor, ejecutar explícitamente:
```python
del <variables_de_modelos_temporales>
torch.cuda.empty_cache(); gc.collect()
ram_checkpoint("<nombre_de_fase>")
```
antes de pasar a la siguiente fase — esto es lo que v1 no hacía de forma consistente entre fases (solo dentro de `train_model`).

**Validación:** Al final del notebook, `RAM_LOG` debe tener una entrada por cada fase mayor y ningún valor debe superar 2048 MB. Si alguno lo hace, el notebook debe imprimir una advertencia explícita en la conclusión — no ocultarlo.

---

## 5. Bloque 1 — 🚨 Auditoría de Paridad de Preprocesamiento (NUEVO, máxima prioridad)

**Por qué va primero, antes incluso de reentrenar nada:** Si la Hipótesis #2 (bug de JS) es la causa real, todo el trabajo de las fases siguientes no arreglará lo que ves en el navegador. Este bloque no requiere que el modelo ya esté reentrenado — puede correr con el modelo v1 actual para generar el diagnóstico cuanto antes.

```python
# Función canónica de preprocesamiento — ESTA debe ser la única fuente de verdad,
# usada tanto para entrenamiento/evaluación como para generar los artefactos de paridad.
canonical_eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def export_preprocessing_parity(model, sample_images: list[Path], out_dir: Path, temperature: float = 1.0):
    """
    Genera el paquete de verificación numérica Python -> JavaScript.
    sample_images: 6-8 imágenes reales (algunas de RAF-DB test, idealmente también
    1-2 capturas de webcam si las tienes disponibles, aunque no se usen para entrenar).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_tensors = {}
    expected_predictions = {}
    model.eval()
    for i, img_path in enumerate(sample_images):
        img = Image.open(img_path).convert('RGB')
        img.save(out_dir / f"sample_{i:02d}.png")
        tensor = canonical_eval_transform(img).unsqueeze(0).to(device)
        expected_tensors[f"sample_{i:02d}"] = tensor.cpu().numpy().flatten().round(6).tolist()
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits / temperature, dim=1).cpu().numpy().flatten().round(6).tolist()
        expected_predictions[f"sample_{i:02d}"] = {
            "logits": logits.cpu().numpy().flatten().round(6).tolist(),
            "probabilities_calibrated": probs,
            "predicted_class": int(logits.argmax(dim=1).item()),
        }
    with open(out_dir / "expected_tensors.json", "w") as f:
        json.dump(expected_tensors, f)
    with open(out_dir / "expected_predictions.json", "w") as f:
        json.dump(expected_predictions, f)
    print(f"Paquete de paridad exportado en {out_dir} — {len(sample_images)} muestras.")
```

**Instrucción para el equipo de frontend/JS (documentar esto en una celda markdown del notebook, textualmente):**
> Toma cada `sample_XX.png`, procésala con el pipeline exacto que usa el navegador (captura → resize → escala de grises → normalización → tensor), y compara el arreglo resultante contra `expected_tensors.json['sample_XX']` elemento por elemento (tolerancia `< 1e-4`). Si difieren, el bug está en el preprocesamiento JS, no en el modelo — no reentrenes nada hasta corregir eso primero. Si coinciden pero la predicción en el navegador sigue siendo distinta de `expected_predictions.json`, el problema está en la carga del modelo ONNX (versión de opset, ejecución del grafo), no en el preprocesamiento.

**Validación:** El notebook debe dejar generados y listados los 3 archivos JSON/PNG descritos en la sección 3, con al menos 6 imágenes de muestra que incluyan explícitamente 1-2 ejemplos etiquetados como `Neutral` (para que quien audite el JS pueda reproducir justo el caso que falla).

---

## 6. Fase 0.5 v2 — Ablación de resolución con criterio de convergencia

**Cambio respecto a v1:** (a) épocas basadas en estabilización de la pérdida, no un número fijo; (b) evaluación sobre `val_loader`, no `test_loader_raf` (blindaje del test set — ver Bloque 10).

```python
def train_until_convergence(model, train_loader, optimizer, criterion,
                             max_epochs=15, min_delta=0.01, patience=2, verbose=True):
    """Entrena hasta que la pérdida deje de bajar más de min_delta durante `patience` épocas seguidas."""
    losses = []
    stall_count = 0
    for epoch in range(max_epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            if hasattr(outputs, 'logits'): outputs = outputs.logits
            loss = criterion(outputs, labels)
            loss.backward(); optimizer.step()
            running_loss += loss.item()
            del inputs, labels, outputs, loss
        avg_loss = running_loss / len(train_loader)
        losses.append(avg_loss)
        if verbose:
            print(f"Época {epoch+1}/{max_epochs} - Loss: {avg_loss:.4f}")
        if epoch > 0 and (losses[-2] - losses[-1]) < min_delta:
            stall_count += 1
            if stall_count >= patience:
                print(f"Convergencia alcanzada en época {epoch+1} (Δloss < {min_delta} por {patience} épocas).")
                break
        else:
            stall_count = 0
    return losses
```
Reemplaza la llamada de v1 (`train_model(model_temp, train_dl, optimizer_temp, criterion_temp, epochs=3)`) por `train_until_convergence(model_temp, train_dl, optimizer_temp, criterion_temp, max_epochs=15, min_delta=0.01, patience=2)`, y cambia `evaluate_model(model_temp, test_dl, ...)` por evaluación sobre un `val_dl` construido con el mismo split 80/20 semilla 42 que usa el resto del notebook.

**Validación:** El log debe mostrar explícitamente en qué época se detuvo cada resolución, y ambas configuraciones deben alcanzar `Δloss < 0.01` antes de comparar sus accuracies — si una para en época 5 y la otra en época 14, es válido, siempre que ambas hayan realmente convergido.

---

## 7. Fase 1 v2 — Pipeline de datos (augmentation dirigido al problema de Asco/webcam)

**Cambio respecto a v1:** se añade `RandomResizedCrop` para simular que la cara no llena el cuadro exactamente igual que en RAF-DB/FER-2013 (posible causa de la Hipótesis #2 si el recorte de cara en el navegador no es idéntico al de los datasets).

```python
train_transforms_v2 = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),  # NUEVO — antes era Resize fijo
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2)
])
# base_transforms (val/test) se mantiene IDÉNTICO a v1 — es intencional:
# el pipeline de evaluación debe ser determinista y es la referencia para el Bloque 1 de paridad.
```

**Por qué el rango `scale=(0.8, 1.0)` y no más agresivo:** Las imágenes de RAF-DB/FER-2013 ya vienen recortadas alrededor del rostro. Un `scale` demasiado bajo (p. ej. 0.3) arriesga cortar ojos o boca — información diagnóstica crítica para FER — y podría degradar el aprendizaje en vez de ayudar. `0.8-1.0` da variación de encuadre suave sin destruir la semántica facial. Documenta en el notebook que este rango es un punto de partida conservador y puede ajustarse si, tras revisar el pipeline JS real (Bloque 1), se determina que el desajuste de encuadre es mayor o menor de lo estimado aquí.

**Nota importante a incluir como celda markdown:** Esta augmentation es una mitigación *indirecta y especulativa* para la Hipótesis #2 — no sustituye la verificación real del Bloque 1. Está aquí porque es barata de implementar y no tiene downside conocido, no porque se sepa con certeza que el encuadre es la causa.

**Validación:** No cambia el conteo de batches respecto a v1 (307/77/96/225) — si cambia, algo se rompió en la construcción de los `ImageFolder`.

---

## 8. Fase 2 v2 — Arquitectura `HybridFERModel` corregida

**Cambios respecto a v1:** (a) Positional Encoding añadido; (b) eliminado el registro duplicado de `features`/`cnn`.

```python
class HybridFERModelV2(nn.Module):
    def __init__(self, num_classes=7, num_patches=49, d_model=1280, transformer_layers=1):
        super().__init__()
        backbone = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = backbone.features          # SOLO el extractor — sin registrar el modelo completo
        for param in self.features.parameters():
            param.requires_grad = False

        self.pos_embedding = nn.Parameter(torch.zeros(1, num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)   # NUEVO

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(d_model, num_classes))

    def forward(self, x):
        x = self.features(x)
        B, C, H, W = x.shape
        x = x.view(B, C, H * W).permute(0, 2, 1)
        x = x + self.pos_embedding                  # NUEVO — inyecta posición espacial
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)
```

**Validación:** `sum(p.numel() for p in model.state_dict())` debe ser **menor** que el equivalente en v1 (sin el `cnn.classifier` de 1000 clases muerto). Imprime el conteo de parámetros totales y entrenables de v1 vs v2 lado a lado como evidencia en el notebook.

---

## 9. Fase 1.5 v2 y Fase A v2 — Ablaciones con blindaje de test set

Aplica el mismo `train_until_convergence` del Bloque 6 (más épocas, criterio de convergencia) tanto a la ablación Vanilla/Augmented como a la comparación de las 3 arquitecturas. **Cambio de metodología no negociable:** ambas ablaciones deben evaluarse contra `val_loader`, **nunca** contra `test_loader_raf` / `test_loader_fer`.

**Regla estructural para el agente ejecutor:** para forzar que esto se cumpla y no sea solo una promesa en texto, `test_loader_raf` y `test_loader_fer` **no deben instanciarse en el notebook v2 hasta el Bloque de Análisis Granular v2 (Bloque 11)**. Si alguna celda anterior a ese bloque hace referencia a esas variables, es un error de diseño — el notebook debe fallar con un `NameError` claro en vez de silenciosamente reutilizar el test set.

**Adición nueva en Fase A v2 — chequeo temprano de Neutral↔Disgust:** al terminar de comparar las 3 arquitecturas, añade una celda que imprima específicamente, para el modelo Híbrido (ya con Positional Encoding), cuántas muestras `Neutral` del `val_loader` son predichas como `Disgust` y viceversa — esto da una primera señal, antes de llegar al fine-tuning completo, de si el problema mejora solo con la arquitectura corregida o si necesita la función de pérdida nueva del Bloque 8.

---

## 10. Fase B v2 — Fine-Tuning con LR discriminativa y pérdida anti-sobre-corrección

### 10a. Learning Rate discriminativa

```python
backbone_params = list(champion_model_v2.features.parameters())
head_params = list(champion_model_v2.pos_embedding.data.requires_grad_(True).unsqueeze(0)) \
    if False else [champion_model_v2.pos_embedding] + \
    list(champion_model_v2.transformer.parameters()) + list(champion_model_v2.classifier.parameters())

for p in champion_model_v2.parameters():
    p.requires_grad = True   # descongela todo, pero con LR distinta por grupo

optimizer_ft_v2 = torch.optim.AdamW([
    {'params': backbone_params, 'lr': 1e-6},   # preserva conocimiento de ImageNet
    {'params': head_params,     'lr': 1e-4},   # Transformer+cabezal son nuevos, aprenden más rápido
], weight_decay=1e-4)
```
*(Nota para el agente: simplifica la línea de `head_params` — el `if False else` de arriba es solo ilustrativo de qué incluir; escribe la lista directamente sin ese artefacto.)*

### 10b. Función de pérdida — reemplazo de la Weighted CE ingenua

**Por qué:** La fórmula de v1 (`total_samples / (num_classes * class_counts[j])`) da pesos proporcionales al inverso exacto de la frecuencia — con un ratio de desbalance ~16x entre `Happy` y `Fear`/`Disgust`, esto puede sobre-penalizar al modelo por no predecir las clases raras, empujándolo a "adivinar" esas clases ante la duda. Esta es la hipótesis principal (#1) del sesgo hacia Asco.

```python
def compute_class_balanced_weights(class_counts: list[int], beta: float = 0.999) -> torch.Tensor:
    """
    Class-Balanced Loss (Cui et al., CVPR 2019) — usa el 'número efectivo de muestras'
    en vez del inverso de frecuencia puro. Da una relación de pesos mucho menos extrema
    (~3-5x en vez de ~16x), reduciendo el riesgo de sobre-corrección hacia clases minoritarias.
    """
    effective_num = 1.0 - np.power(beta, class_counts)
    weights = (1.0 - beta) / np.array(effective_num)
    weights = weights / weights.sum() * len(class_counts)   # normaliza para mantener escala de loss comparable
    return torch.tensor(weights, dtype=torch.float32).to(device)

# El agente debe calcular class_counts_ft directamente desde train_subset (no asumir los números de este documento)
class_weights_v2 = compute_class_balanced_weights(class_counts_ft, beta=0.999)
criterion_ft_v2 = nn.CrossEntropyLoss(weight=class_weights_v2, label_smoothing=0.1)
```

**Experimento de ablación obligatorio (rigor científico para la tesis):** entrena dos variantes cortas (5-8 épocas cada una, sobre `val_loader`, no test) — (a) Weighted CE original de v1, (b) Class-Balanced Loss nueva — y compara específicamente el **F1 y Recall de la clase Disgust** entre ambas antes de comprometerte a 25+ épocas completas con la ganadora. Esto te da evidencia empírica defendible de que el cambio de función de pérdida es la causa de la mejora, no una casualidad de la arquitectura o el LR.

**Opcional (si el tiempo de cómputo lo permite) — Class-Balanced Focal Loss:**
```python
class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, class_weights, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.weights = class_weights
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing, reduction='none')

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        pt = torch.exp(-ce_loss)                 # probabilidad de la clase verdadera
        focal_term = (1 - pt) ** self.gamma       # reduce el peso de ejemplos ya bien clasificados
        return (focal_term * ce_loss).mean()
```
Documentar como experimento secundario/ablación adicional, no como reemplazo obligatorio — añade complejidad y debe justificarse con mejora medible en Disgust F1 antes de adoptarse como definitiva.

### 10c. Épocas adaptativas en Fase B

Sustituye el `epochs=25` fijo de v1 por `max_epochs=35, patience=6` sobre `val_acc` (igual que ya hace el checkpointing, pero deteniendo el loop si no mejora en 6 épocas seguidas, en vez de gastar cómputo hasta el final del rango fijo). Documenta en qué época terminó realmente.

**Validación de todo el Bloque 10:** Al final, imprime una tabla comparativa v1 vs v2 con las mismas 8 métricas del baseline de la sección 0, **más** una fila específica: `Disgust F1 (val_loader)` antes y después. El criterio de éxito mínimo: **Disgust F1 en v2 debe superar 0.33 (v1 RAF-DB) sin que el accuracy global caiga más de 2 puntos porcentuales.**

---

## 11. Bloque nuevo — Calibración por Temperature Scaling

**Por qué:** Si el modelo es sistemáticamente confiado (softmax cercano a 1.0) al predecir Disgust incorrectamente, calibrar no cambia *qué* predice pero sí *cuánta confianza* reporta — esto le permite al pipeline de despliegue (JS) implementar un umbral de "no estoy seguro" en vez de forzar siempre una etiqueta. Es una técnica post-hoc (Guo et al., 2017), de costo casi nulo, que no requiere reentrenar el modelo.

```python
def fit_temperature(model, val_loader):
    model.eval()
    logits_list, labels_list = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            out = model(inputs)
            if hasattr(out, 'logits'): out = out.logits
            logits_list.append(out.cpu())
            labels_list.append(labels)
    logits = torch.cat(logits_list); labels = torch.cat(labels_list)

    temperature = nn.Parameter(torch.ones(1) * 1.5)
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
    nll = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = nll(logits / temperature, labels)
        loss.backward()
        return loss
    optimizer.step(closure)
    return temperature.item()

optimal_temperature = fit_temperature(best_model_v2, val_loader)
# Guardar este valor en /preprocessing_parity/calibration.json para que el navegador
# lo aplique: probabilidades_calibradas = softmax(logits / optimal_temperature)
```

**Validación:** Reporta el *Expected Calibration Error* (ECE) antes y después de aplicar la temperatura sobre `val_loader`. Guarda `optimal_temperature` en `calibration.json`.

---

## 12. Bloque 12 — Análisis Granular v2 (aquí, y solo aquí, se toca el test set)

Repite `analyze_real_data` de v1 sobre `best_model_v2`, pero añade:

1. **Matriz de confusión en conteos absolutos** (no solo `classification_report`) — v1 nunca imprimió los números crudos de la matriz, solo precision/recall derivados. Necesitas el número exacto de casos `Neutral→Disgust` y `Disgust→Neutral` para poder decir con datos si mejoró.
2. **Celda dedicada "Diagnóstico Neutral↔Disgust"**: extrae específicamente la fila y columna de esas dos clases de la matriz de confusión, en RAF-DB y en FER-2013, y compáralas contra v1 (aunque v1 no las reportó explícitamente, puedes re-derivarlas si conservas el `best_hybrid_model.pth` original y corres esta misma celda sobre él para tener el número real de v1, no solo precision/recall).
3. **Tabla comparativa v1 vs v2** con las 8 métricas del baseline (sección 0) más la fila de Disgust, para RAF-DB y FER-2013.

---

## 13. Bloque 13 — Exportación ONNX v2 + verificación de paridad + artefactos finales

```python
export_to_onnx(best_model_v2, "models_v2/hybrid_fer_v2.onnx", opset_version=14)

# Verificación de paridad PyTorch <-> ONNX (nuevo respecto a v1)
import onnxruntime as ort
session = ort.InferenceSession("models_v2/hybrid_fer_v2.onnx")
dummy = torch.randn(1, 3, 224, 224).to(device)
with torch.no_grad():
    torch_out = best_model_v2(dummy).cpu().numpy()
onnx_out = session.run(None, {session.get_inputs()[0].name: dummy.cpu().numpy()})[0]
max_diff = np.abs(torch_out - onnx_out).max()
print(f"Diferencia máxima PyTorch vs ONNX: {max_diff:.6f}")
assert max_diff < 1e-3, "🔴 Divergencia numérica significativa en la exportación ONNX"

# Genera el paquete de paridad de preprocesamiento (Bloque 1) usando YA el modelo v2 final
sample_paths = [...]  # 6-8 imágenes de test_raf/test_fer, incluir al menos 2 'Neutral'
export_preprocessing_parity(best_model_v2, sample_paths, Path("preprocessing_parity"), temperature=optimal_temperature)
```

**Opcional — cuantización INT8 (reduce tamaño/latencia, útil para Edge):** si se implementa, es obligatorio re-correr el Bloque 12 (Análisis Granular) sobre el modelo cuantizado y confirmar que el F1 de Disgust **no empeora** respecto al modelo FP32 — la cuantización puede desplazar fronteras de decisión de forma impredecible en clases ya débiles, así que no se adopta a ciegas solo por ganar velocidad.

---

## 14. Bloque 14 — Resumen Ejecutivo v2 + Auditoría de RAM por fase + Conclusión

- Tabla `RAM_LOG` completa (una fila por fase, del Bloque 0) con gráfico simple de barras si es posible.
- Tabla final v1 vs v2 (las 8 métricas + Disgust F1, para RAF-DB y FER-2013).
- Conclusión dinámica generada con Markdown (igual que v1), pero **precedida** de una limpieza explícita de memoria (`del`, `empty_cache()`, `gc.collect()`) de todos los modelos/loaders intermedios que ya no se necesiten, para evitar el crash que sufrió v1 en su última celda.
- La conclusión debe declarar explícitamente, en una frase clara: si el problema de Disgust se atribuye a la función de pérdida (arreglado aquí), a la arquitectura (positional encoding), o si sigue sin explicación completa dentro del alcance de este notebook (en cuyo caso, remitir al Bloque 1 — paridad de preprocesamiento JS).

---

## 15. ✅ Checklist de Definición de Terminado

El notebook v2 está completo si y solo si se cumple **todo** lo siguiente:

- [ ] `fase2_modelado_evaluacion.ipynb` (v1) no fue modificado.
- [ ] `test_loader_raf` / `test_loader_fer` no aparecen instanciados antes del Bloque 12.
- [ ] `RAM_LOG` tiene una entrada por cada fase mayor y ningún valor supera 2048 MB (o está claramente marcado como excedido si ocurre).
- [ ] `HybridFERModelV2` tiene `pos_embedding` y **no** registra `cnn` completo (solo `features`).
- [ ] Fase 0.5, 1.5 y A usan `train_until_convergence`, no un número de épocas fijo sin justificar.
- [ ] Existe la ablación explícita Weighted-CE-v1 vs Class-Balanced-Loss-v2, con Disgust F1 reportado para ambas.
- [ ] `Disgust F1` en RAF-DB val/test supera el baseline de 0.33 sin que el accuracy global caiga más de 2pp.
- [ ] `/preprocessing_parity/` contiene las 3 imágenes/JSON descritos en la sección 3, con al menos 2 muestras `Neutral`.
- [ ] Verificación de paridad ONNX↔PyTorch con diferencia máxima `< 1e-3`.
- [ ] `calibration.json` con la temperatura óptima calculada sobre `val_loader`.
- [ ] Tabla comparativa v1 vs v2 completa presente en el Resumen Ejecutivo.
- [ ] La conclusión final declara explícitamente la atribución de causa del problema de Disgust (o su falta de resolución dentro del alcance del notebook).

---

## 16. Qué este notebook v2 **no puede** resolver por sí solo

Sé honesto sobre esto en la conclusión del notebook: si tras aplicar todo lo anterior el navegador **sigue** mostrando el mismo comportamiento con la misma consistencia, la causa más probable es la Hipótesis #2 (paridad de preprocesamiento JS) o un problema de recorte/detección facial previo a la inferencia — ninguno de los dos es corregible desde este notebook porque ese código vive fuera de su alcance. En ese caso, el artefacto de `/preprocessing_parity/` generado en el Bloque 1/13 es el siguiente paso obligatorio de debugging, no una repetición de este notebook con más ajustes de modelo.

---

## 17. Prompt para acompañar este documento

Usa el siguiente texto tal cual, junto con este `.md`, al entregárselo al agente que construirá el notebook:

```
Tienes acceso al archivo original fase2_modelado_evaluacion.ipynb y al documento
adjunto plan_notebook_v2_especificacion.md. Haz todo lo que el .md indica, en el
orden en que está escrito, sin omitir ningún bloque. Genera un notebook nuevo
llamado fase2_modelado_evaluacion_v2.ipynb — nunca modifiques el archivo original.

Ejecuta cada celda a medida que la construyes (no dejes celdas sin ejecutar ni
outputs sin generar) y valida cada bloque contra su "Criterio de validación"
correspondiente antes de pasar al siguiente. Si algún criterio de validación
no se cumple, no continúes al siguiente bloque: diagnostica por qué, corrige,
y vuelve a validar.

Al terminar, confirma explícitamente, uno por uno, cada ítem del checklist de
la sección 15 ("Definición de Terminado"), indicando cuál se cumplió y cuál no,
con evidencia (número, celda o archivo generado) para cada uno — no una
confirmación genérica de "todo listo".

Si en algún punto tienes que tomar una decisión no especificada explícitamente
en el .md (por ejemplo, un valor exacto de hiperparámetro no fijado), documenta
en una celda markdown qué decidiste y por qué, en vez de elegir en silencio.

Recuerda especialmente la sección 16: si al final los indicadores de Disgust
mejoran pero no se puede confirmar la causa raíz del comportamiento observado
en el navegador, dilo explícitamente en la conclusión del notebook — no lo
presentes como un problema resuelto si no hay evidencia suficiente para
afirmarlo.
```
