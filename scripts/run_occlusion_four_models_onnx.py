"""
scripts/run_occlusion_four_models_onnx.py

Prueba de oclusión por bandas horizontales sobre los cuatro modelos (M1-M4)
con ONNX Runtime en CPU FP32, para comparar su robustez con las mismas
imágenes ocluidas.

- RAF-DB test (N = 3,068), preprocesamiento canónico de evaluación:
  Resize -> escala de grises en 3 canales -> [0, 1] -> normalización ImageNet
  (M1, M3, M4, 224x224) o rango [0, 1] sin normalizar (M2, 256x256).
- La banda cubre el 33.5% de la altura (75 de 224 px; en M2, las filas
  equivalentes de 256 px) y se rellena con la media de ImageNet, que en los
  modelos normalizados equivale al valor 0 usado en scripts/occlusion_raw_run.py.
- Condiciones: sin oclusión, tres tercios dirigidos ([0,75), [75,149), [149,224))
  y las mismas 30 posiciones aleatorias (RandomState(42).randint(0, 150)).
- Verifica que la línea base reproduzca los aciertos oficiales antes de seguir.

Salidas:
  results/fase6/occlusion_four_models_onnx.json   (métricas y pruebas pareadas)
  results/fase6/occlusion_four_models_onnx_preds.npz (predicciones por condición)
"""
import json
import sys
import time
import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
TEST_DIR = REPO / 'data/RAF-DB/DATASET/test'
OUT_JSON = REPO / 'results/fase6/occlusion_four_models_onnx.json'
OUT_NPZ = REPO / 'results/fase6/occlusion_four_models_onnx_preds.npz'

CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

MODELS = {
    'M1': dict(path='models/final/pure_cnn.onnx', size=224, norm=True, expected=2636),
    'M2': dict(path='models/final/mobilevit.onnx', size=256, norm=False, expected=2597),
    'M3': dict(path='models/best_ft_hibrido_v2.onnx', size=224, norm=True, expected=2325),
    'M4': dict(path='models/final/best_model_trial21_seed42.onnx', size=224, norm=True, expected=2582),
}
THIRDS = {'tercio_superior': (0, 75), 'tercio_medio': (75, 149), 'tercio_inferior': (149, 224)}


def list_images():
    items = []
    for idx, c in enumerate(CLASSES):
        for p in sorted((TEST_DIR / c).iterdir()):
            if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'):
                items.append((p, idx))
    return items


def load_gray(items, size):
    """Devuelve [N, size, size] float32 en [0, 1] (un canal; se replica después)."""
    out = np.empty((len(items), size, size), dtype=np.float32)
    for i, (p, _) in enumerate(items):
        img = Image.open(p).convert('RGB').resize((size, size), Image.BILINEAR).convert('L')
        out[i] = np.asarray(img, dtype=np.float32) / 255.0
    return out


def make_input(gray, norm, band=None, size=224):
    """gray: [B, H, W] en [0, 1]. band: (y0, y1) en coordenadas de 224 px."""
    x = np.repeat(gray[:, None, :, :], 3, axis=1)
    if band is not None:
        y0 = int(round(band[0] * size / 224.0))
        y1 = int(round(band[1] * size / 224.0))
        x[:, :, y0:y1, :] = MEAN  # gris medio de ImageNet, igual para todos los modelos
    if norm:
        x = (x - MEAN) / STD
    return np.ascontiguousarray(x, dtype=np.float32)


def predict(sess, gray, cfg, band, bs=64):
    name = sess.get_inputs()[0].name
    preds = []
    for i in range(0, len(gray), bs):
        x = make_input(gray[i:i + bs], cfg['norm'], band, cfg['size'])
        preds.append(np.argmax(sess.run(None, {name: x})[0], axis=1))
    return np.concatenate(preds)


def summarize(pred, y):
    rec = {c: float(np.mean(pred[y == k] == k)) for k, c in enumerate(CLASSES)}
    return dict(accuracy=float(np.mean(pred == y)), correct=int(np.sum(pred == y)),
                recall=rec, balanced_accuracy=float(np.mean(list(rec.values()))),
                disgust_pred=int(np.sum(pred == 1)))


def mcnemar_cc(a_ok, b_ok):
    """McNemar con corrección de continuidad; p por chi-cuadrado con 1 g.l."""
    from math import erfc, sqrt
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    if b + c == 0:
        return b, c, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, float(erfc(sqrt(stat / 2.0)))


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    m = len(pvals)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def main():
    t0 = time.perf_counter()
    items = list_images()
    y = np.array([lab for _, lab in items])
    assert len(y) == 3068, len(y)
    rng = np.random.RandomState(42)
    random_starts = [int(rng.randint(0, 150)) for _ in range(30)]
    conditions = [('sin_oclusion', None)] + [(k, v) for k, v in THIRDS.items()] + \
                 [(f'aleatoria_{i + 1:02d}', (s, s + 75)) for i, s in enumerate(random_starts)]

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    gray_cache, preds, results = {}, {}, {}
    for mid, cfg in MODELS.items():
        if cfg['size'] not in gray_cache:
            gray_cache[cfg['size']] = load_gray(items, cfg['size'])
        gray = gray_cache[cfg['size']]
        sess = ort.InferenceSession(str(REPO / cfg['path']), so, providers=['CPUExecutionProvider'])
        results[mid] = {}
        for cname, band in conditions:
            p = predict(sess, gray, cfg, band)
            preds[f'{mid}__{cname}'] = p.astype(np.int8)
            results[mid][cname] = summarize(p, y)
            if cname == 'sin_oclusion':
                got = results[mid][cname]['correct']
                assert got == cfg['expected'], f'{mid}: línea base {got} != {cfg["expected"]}'
                print(f'[{mid}] línea base verificada: {got}/3068', flush=True)
        print(f'[{mid}] listo en {time.perf_counter() - t0:.0f} s', flush=True)

    # Resumen por modelo
    summary = {}
    for mid in MODELS:
        base = results[mid]['sin_oclusion']['accuracy']
        rand = np.array([results[mid][c]['accuracy'] for c, _ in conditions if c.startswith('aleatoria')])
        summary[mid] = dict(
            baseline=base,
            thirds={k: results[mid][k]['accuracy'] for k in THIRDS},
            drop_pp={k: 100 * (base - results[mid][k]['accuracy']) for k in THIRDS},
            random_mean=float(rand.mean()), random_std=float(rand.std(ddof=1)),
            random_min=float(rand.min()), random_max=float(rand.max()),
            random_mean_drop_pp=float(100 * (base - rand.mean())),
        )

    # Pruebas pareadas entre modelos bajo cada tercio (McNemar + Holm) y
    # bootstrap pareado de la diferencia de caídas (interacción modelo x oclusión)
    pairs = [('M1', 'M4'), ('M1', 'M2'), ('M2', 'M4'), ('M4', 'M3')]
    boot = np.random.RandomState(42)
    idx_boot = boot.randint(0, len(y), size=(1000, len(y)))
    tests = []
    for a, b in pairs:
        ok_a0 = preds[f'{a}__sin_oclusion'] == y
        ok_b0 = preds[f'{b}__sin_oclusion'] == y
        for k in THIRDS:
            ok_a = preds[f'{a}__{k}'] == y
            ok_b = preds[f'{b}__{k}'] == y
            n_b, n_c, p = mcnemar_cc(ok_a, ok_b)
            # diferencia de caídas: (caída de A) - (caída de B); negativa => A es más robusto
            d = (ok_a0.astype(float) - ok_a) - (ok_b0.astype(float) - ok_b)
            bs = d[idx_boot].mean(axis=1) * 100
            tests.append(dict(pair=f'{a}-{b}', condition=k,
                              acc_a=float(ok_a.mean()), acc_b=float(ok_b.mean()),
                              diff_acc_pp=float(100 * (ok_a.mean() - ok_b.mean())),
                              mcnemar_b=n_b, mcnemar_c=n_c, p_mcnemar=p,
                              diff_drop_pp=float(100 * d.mean()),
                              diff_drop_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]))
    adj = holm([t['p_mcnemar'] for t in tests])
    for t, a in zip(tests, adj):
        t['p_holm'] = a
    # Promedio sobre las 30 posiciones aleatorias: diferencia de exactitud media entre modelos
    rand_names = [c for c, _ in conditions if c.startswith('aleatoria')]
    rand_tests = []
    for a, b in pairs:
        da = np.mean([(preds[f'{a}__{c}'] == y) for c in rand_names], axis=0)
        db = np.mean([(preds[f'{b}__{c}'] == y) for c in rand_names], axis=0)
        d0 = (preds[f'{a}__sin_oclusion'] == y).astype(float) - (preds[f'{b}__sin_oclusion'] == y)
        d = (da - db)
        bs = d[idx_boot].mean(axis=1) * 100
        dd = (d0 - d)  # (caída A) - (caída B)
        bs2 = dd[idx_boot].mean(axis=1) * 100
        rand_tests.append(dict(pair=f'{a}-{b}', diff_mean_acc_pp=float(100 * d.mean()),
                               diff_mean_acc_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                               diff_mean_drop_pp=float(100 * dd.mean()),
                               diff_mean_drop_ci95=[float(np.percentile(bs2, 2.5)), float(np.percentile(bs2, 97.5))]))

    out = dict(
        generated_by='scripts/run_occlusion_four_models_onnx.py',
        generated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        engine=f'ONNX Runtime {ort.__version__} CPUExecutionProvider FP32',
        n=int(len(y)), band_height_px_224=75, fill='media de ImageNet (0 tras normalizar)',
        random_starts=random_starts, models={k: v['path'] for k, v in MODELS.items()},
        summary=summary, per_condition=results, paired_tests_thirds=tests,
        paired_tests_random=rand_tests, elapsed_s=round(time.perf_counter() - t0, 1),
    )
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    np.savez_compressed(OUT_NPZ, y=y.astype(np.int8), **preds)
    print(json.dumps(summary, indent=1))
    print('OK', OUT_JSON)


if __name__ == '__main__':
    sys.exit(main())
