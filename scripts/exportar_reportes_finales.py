"""
scripts/exportar_reportes_finales.py

Saca el reporte final de cada participante de los archivos de telemetría por sesión que
descarga la aplicación en el modo prueba con usuarios (http://localhost:8000/?prueba=P01).
El reporte es el mismo que ve el participante al terminar la entrevista: el resumen en
porcentajes de atención y emociones y la evaluación del LLM. No contiene imágenes, video,
audio ni la transcripción.

  python scripts/exportar_reportes_finales.py "usabilidad/rendimiento_sesiones/*.json" \
      [--salida usabilidad/reportes_finales]

Deja en la carpeta de salida un archivo reporte_final_P01_M1.md por participante y el índice
reportes_finales.csv, con una fila por participante.
"""
import argparse
import csv
import glob
import json
import re
from pathlib import Path

COLUMNAS = [
    'participante', 'modelo', 'fecha', 'atencion_pct', 'emocion_predominante', 'emocion_predominante_pct',
    'emociones', 'reporte_ok', 'simulacion', 'palabras_reporte', 'archivo_reporte', 'archivo_telemetria',
]

_RE_ATENCION = re.compile(r'miró a la pantalla el (\d+(?:\.\d+)?)%')
_RE_EMOCION = re.compile(r'([A-Za-zÁÉÍÓÚÜÑáéíóúüñ ]+?) \((\d+(?:\.\d+)?)%\)')


def leer_resumen(resumen):
    """Porcentaje de atención y emociones (nombre, %) del resumen biométrico del reporte."""
    m = _RE_ATENCION.search(resumen or '')
    atencion = float(m.group(1)) if m else None
    emociones = []
    if 'Desglose de emociones:' in (resumen or ''):
        parte = resumen.split('Desglose de emociones:', 1)[1]
        emociones = [(n.strip(' ,'), float(p)) for n, p in _RE_EMOCION.findall(parte)]
    emociones.sort(key=lambda e: -e[1])
    return atencion, emociones


def _num(v):
    return int(v) if v is not None and float(v).is_integer() else v


def exportar(path, salida):
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    if d.get('formato') != 1 or 'participante' not in d:
        raise ValueError(f'{path}: no es un archivo de telemetría por sesión (formato 1)')
    rep = d.get('reporte_final')
    if not rep:
        raise ValueError(f'{path}: no tiene reporte final (archivo de una versión anterior de la aplicación)')
    participante, modelo = d['participante'], d['model']['id']
    llm = d.get('llm') or {}
    fecha = (d.get('finished_at') or d.get('started_at') or '')[:10]
    atencion, emociones = leer_resumen(rep.get('resumen_biometrico'))
    texto = (rep.get('texto') or '').strip()

    nombre = f'reporte_final_{participante}_{modelo}.md'
    lineas = [
        f'# Reporte final de la sesión {participante}',
        '',
        f'- Participante: {participante}',
        f'- Modelo: {modelo}',
        f'- Fecha: {fecha}',
        f'- Reporte generado sin error: {"Sí" if llm.get("evaluate_ok") else "No"}',
        f'- Modo simulación (sin clave de Gemini): {"Sí" if llm.get("simulacion") else "No"}',
        f'- Archivo de telemetría: {Path(path).name}',
        '',
        '## Resumen de atención y emociones',
        '',
        rep.get('resumen_biometrico') or '(sin resumen)',
        '',
        '## Evaluación del agente',
        '',
        texto or '(sin texto)',
        '',
        '_Texto tal como lo mostró la aplicación al participante. No contiene imágenes, video, audio ni la '
        'transcripción de la entrevista._',
        '',
    ]
    Path(salida, nombre).write_text('\n'.join(lineas), encoding='utf-8')
    return {
        'participante': participante, 'modelo': modelo, 'fecha': fecha,
        'atencion_pct': _num(atencion),
        'emocion_predominante': emociones[0][0] if emociones else '',
        'emocion_predominante_pct': _num(emociones[0][1]) if emociones else '',
        'emociones': '; '.join(f'{n} {_num(p)}%' for n, p in emociones),
        'reporte_ok': bool(llm.get('evaluate_ok')), 'simulacion': bool(llm.get('simulacion')),
        'palabras_reporte': len(texto.split()), 'archivo_reporte': nombre, 'archivo_telemetria': Path(path).name,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('patron', nargs='+', help='archivos rendimiento_PNN_*.json (admite comodines)')
    ap.add_argument('--salida', default='usabilidad/reportes_finales')
    args = ap.parse_args()
    archivos = sorted({f for p in args.patron for f in (glob.glob(p) or [p])})
    Path(args.salida).mkdir(parents=True, exist_ok=True)
    # Si un participante tiene más de un archivo (sesión repetida), se usa el último.
    ultimo = {}
    for f in archivos:
        d = json.loads(Path(f).read_text(encoding='utf-8'))
        clave = d.get('participante')
        if clave in ultimo:
            print(f'aviso: {clave} tiene más de un archivo; se usa el de la sesión que terminó al último')
            if (d.get('finished_at') or '') < ultimo[clave][0]:
                continue
        ultimo[clave] = (d.get('finished_at') or '', f)
    filas = sorted((exportar(f, args.salida) for _, f in ultimo.values()), key=lambda f: f['participante'])
    with open(Path(args.salida, 'reportes_finales.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(filas)
    print(f'{len(filas)} reportes finales en {args.salida}')
    for f in filas:
        print(f"  {f['participante']} {f['modelo']}: atención {f['atencion_pct']}%, "
              f"predomina {f['emocion_predominante'] or '-'}, reporte {'ok' if f['reporte_ok'] else 'con error'}")


if __name__ == '__main__':
    main()
