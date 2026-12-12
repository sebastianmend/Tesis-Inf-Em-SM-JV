"""
scripts/resumen_rendimiento_sesiones.py

Resume los archivos de telemetría por sesión que descarga la aplicación en el modo
prueba con usuarios (http://localhost:8000/?prueba=P01) y deja una fila por participante
con las mismas columnas de la hoja "Rendimiento" del libro de tabulación.

  python scripts/resumen_rendimiento_sesiones.py usabilidad/rendimiento_sesiones/*.json \
      [--csv results/usabilidad/rendimiento_sesiones.csv]

Imprime además el resumen por modelo (mediana de los valores de los participantes).
"""
import argparse
import csv
import glob
import json
import re
import statistics
from pathlib import Path

COLUMNAS = [
    'participante', 'modelo', 'navegador', 'nucleos_logicos', 'memoria_gb', 'video',
    'duracion_reloj_min', 'app_lista_s', 'ciclos_total', 'ciclos_con_rostro', 'tasa_deteccion_pct',
    'ciclos_omitidos', 'mediapipe_mediana_ms', 'onnx_mediana_ms', 'ciclo_mediana_ms', 'ciclo_p95_ms',
    'ocupacion_500ms_pct', 'intervalo_p95_ms', 'turnos', 'llm_mediana_ms', 'llm_p95_ms',
    'llm_errores', 'reporte_ms', 'memoria_js_max_mb', 'simulacion', 'cross_origin_isolated', 'archivo',
]


def navegador(ua):
    """Nombre y versión mayor del navegador a partir del user agent."""
    for patron, nombre in [(r'Edg/(\d+)', 'Edge'), (r'OPR/(\d+)', 'Opera'), (r'Chrome/(\d+)', 'Chrome'),
                           (r'Firefox/(\d+)', 'Firefox'), (r'Version/(\d+).*Safari', 'Safari')]:
        m = re.search(patron, ua or '')
        if m:
            return f'{nombre} {m.group(1)}'
    return 'desconocido'


def _q(summary, clave, q):
    v = (summary.get(clave) or {}).get(q)
    return None if v is None else round(v, 1)


def fila(path):
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    if d.get('formato') != 1 or 'participante' not in d:
        raise ValueError(f'{path}: no es un archivo de telemetría por sesión (formato 1)')
    s, env, c, llm = d['summary'], d['environment'], d['ciclos'], d['llm']
    chat = llm.get('chat_ms') or {}
    mem = d.get('memoria_js_mb') or {}
    return {
        'participante': d['participante'], 'modelo': d['model']['id'],
        'navegador': navegador(env.get('user_agent')), 'nucleos_logicos': env.get('logical_cores'),
        'memoria_gb': env.get('device_memory_gb'), 'video': env.get('video'),
        'duracion_reloj_min': round(d['duracion_reloj_s'] / 60, 1),
        'app_lista_s': None if d.get('app_lista_ms') is None else round(d['app_lista_ms'] / 1000, 1),
        'ciclos_total': c['total'], 'ciclos_con_rostro': c['con_rostro'],
        'tasa_deteccion_pct': c['tasa_deteccion_pct'], 'ciclos_omitidos': c['omitidos'],
        'mediapipe_mediana_ms': _q(s, 'mediapipe_ms', 'median'), 'onnx_mediana_ms': _q(s, 'onnx_ms', 'median'),
        'ciclo_mediana_ms': _q(s, 'total_ms', 'median'), 'ciclo_p95_ms': _q(s, 'total_ms', 'p95'),
        'ocupacion_500ms_pct': d.get('ocupacion_500ms_pct'), 'intervalo_p95_ms': _q(s, 'interval_ms', 'p95'),
        'turnos': llm['turnos'],
        'llm_mediana_ms': None if chat.get('median') is None else round(chat['median']),
        'llm_p95_ms': None if chat.get('p95') is None else round(chat['p95']),
        'llm_errores': llm['errores'],
        'reporte_ms': None if llm.get('evaluate_ms') is None else round(llm['evaluate_ms']),
        'memoria_js_max_mb': mem.get('max'), 'simulacion': llm.get('simulacion', False),
        'cross_origin_isolated': env.get('cross_origin_isolated'), 'archivo': Path(path).name,
    }


def resumen_por_modelo(filas):
    claves = ['tasa_deteccion_pct', 'ciclo_mediana_ms', 'ciclo_p95_ms', 'ocupacion_500ms_pct',
              'llm_mediana_ms', 'reporte_ms', 'memoria_js_max_mb']
    out = {}
    for modelo in sorted({f['modelo'] for f in filas}):
        grupo = [f for f in filas if f['modelo'] == modelo]
        out[modelo] = {'n': len(grupo)}
        for k in claves:
            vals = [f[k] for f in grupo if f[k] is not None]
            out[modelo][k] = round(statistics.median(vals), 1) if vals else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('json', nargs='+', help='archivos rendimiento_P*.json (acepta comodines)')
    ap.add_argument('--csv', default='results/usabilidad/rendimiento_sesiones.csv')
    a = ap.parse_args()

    paths = sorted({p for pat in a.json for p in (glob.glob(pat) or [pat]) if Path(p).is_file()})
    if not paths:
        raise SystemExit('No se encontraron archivos de telemetría.')
    filas = sorted((fila(p) for p in paths), key=lambda f: f['participante'])
    repetidos = sorted({f['participante'] for f in filas if sum(g['participante'] == f['participante'] for g in filas) > 1})
    if repetidos:
        print(f'Aviso: hay más de un archivo para {", ".join(repetidos)}; deje solo el de la sesión válida.')

    Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(filas)
    print(f'{len(filas)} sesiones -> {a.csv}')
    print(json.dumps(resumen_por_modelo(filas), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
