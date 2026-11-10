"""
scripts/compute_sus.py

Calcula el System Usability Scale (Brooke, 1996) de cada participante y el
resumen del grupo, y resume los archivos de latencia con cámara descargados
desde la aplicación.

  python scripts/compute_sus.py usabilidad/sus_respuestas.csv \
      [--latencia usabilidad/latencia/*.json] [--salida results/usabilidad/resumen.json]

El CSV lleva una fila por participante: participante,q1,...,q10 con valores de 1 a 5.
"""
import argparse
import csv
import glob
import json
import math
import statistics
from pathlib import Path

T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
             9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
             16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def sus_score(r):
    """r: lista de 10 respuestas (1-5). Impares: r-1; pares: 5-r; total x 2.5."""
    if len(r) != 10 or any(v not in (1, 2, 3, 4, 5) for v in r):
        raise ValueError(f'respuestas inválidas: {r}')
    return 2.5 * sum((v - 1) if i % 2 == 0 else (5 - v) for i, v in enumerate(r))


def adjetivo(score):
    """Escala de adjetivos aproximada de Bangor, Kortum y Miller (2009)."""
    for limite, nombre in [(85, 'excelente'), (71, 'bueno'), (51, 'aceptable (OK)'), (0, 'pobre')]:
        if score >= limite:
            return nombre


def resumen_latencia(paths):
    filas = []
    for p in sorted(paths):
        d = json.loads(Path(p).read_text(encoding='utf-8'))
        s = d['summary']
        filas.append({
            'archivo': Path(p).name, 'modelo': d['model']['id'],
            'nucleos': d['environment'].get('logical_cores'),
            'ciclos': d['cycles_with_face'],
            **{f'{k}_{q}': round(s[k][q], 1) for k in ('mediapipe_ms', 'onnx_ms', 'total_ms') for q in ('median', 'p95')},
            'ocupacion_500ms_pct': round(100 * s['total_ms']['median'] / 500, 1),
        })
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--latencia', nargs='*', default=[])
    ap.add_argument('--salida', default='results/usabilidad/resumen.json')
    a = ap.parse_args()

    por_participante = []
    with open(a.csv, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if not any((row.get(f'q{i}') or '').strip() for i in range(1, 11)):
                continue
            r = [int(row[f'q{i}']) for i in range(1, 11)]
            s = sus_score(r)
            por_participante.append({'participante': row['participante'], 'sus': s, 'adjetivo': adjetivo(s)})
    if not por_participante:
        raise SystemExit('El CSV no tiene respuestas completas.')

    scores = [p['sus'] for p in por_participante]
    n = len(scores)
    media = statistics.mean(scores)
    de = statistics.stdev(scores) if n > 1 else 0.0
    t = T_CRIT_95.get(n - 1, 1.96) if n > 1 else float('nan')
    margen = t * de / math.sqrt(n) if n > 1 else float('nan')
    out = {
        'n': n, 'sus_media': round(media, 2), 'sus_de': round(de, 2),
        'sus_ic95': [round(media - margen, 2), round(media + margen, 2)] if n > 1 else None,
        'sus_mediana': statistics.median(scores), 'adjetivo_media': adjetivo(media),
        'participantes': por_participante,
    }
    paths = [p for pat in a.latencia for p in glob.glob(pat)]
    if paths:
        out['latencia_camara'] = resumen_latencia(paths)
    Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
    Path(a.salida).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in out.items() if k != 'participantes'}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
