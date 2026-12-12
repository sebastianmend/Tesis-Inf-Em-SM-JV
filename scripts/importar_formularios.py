"""
scripts/importar_formularios.py

Pasa las respuestas del formulario de Google de la prueba de usabilidad (creado con
usabilidad/formularios/crear_formulario.gs) a los CSV que usan la tabulación y los demás scripts.

Entrada, una de dos:
  - la hoja de cálculo de respuestas descargada como Excel (Archivo > Descargar > Microsoft Excel),
    con la pestaña «Respuestas»:
        python scripts/importar_formularios.py --xlsx respuestas.xlsx
  - la pestaña «Respuestas» descargada como CSV (Archivo > Descargar > Valores separados por comas):
        python scripts/importar_formularios.py --csv respuestas.csv

Salida (por defecto en usabilidad/):
  sesiones.csv           una fila por participante: computadora, modelo, perfil, archivo descargado y sesión válida
  registro_tareas.csv    una fila por participante y tarea (T1 a T3)
  tareas_tabla.csv       una fila por participante con resultado y tiempo de T1 a T3 (se pega en la hoja Tareas)
  sus_respuestas.csv     participante,q1..q10 (entrada de scripts/compute_sus.py)
  preguntas_finales.csv  las tres preguntas finales y el comentario

La computadora y el modelo salen del código (P01 a P05 en PC1 y P06 a P10 en PC2; impares M1 y pares M4).
Si un participante tiene más de una respuesta, se usa la última y se avisa.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

# Ficha de las computadoras.
FICHA = {
    'PC1': {'procesador': 'Apple M4', 'ram_gb': '16'},
    'PC2': {'procesador': 'Apple M1', 'ram_gb': '8'},
}
PESTANA = 'Respuestas'
TAREAS = [('T1', 'T1. Iniciar la entrevista (máximo 3 min): resultado', 'T1 tiempo (s)'),
          ('T2', 'T2. Responder la entrevista hablando hasta el aviso del minuto 10: resultado', None),
          ('T3', 'T3. Terminar y leer el reporte (máximo 2 min): resultado', 'T3 tiempo (s)')]
SESION = [('moderador', 'Moderador'), ('edad', 'Edad'), ('ocupacion', 'Ocupación'), ('usa_lentes', 'Usa lentes'),
          ('archivo_descargado', 'Se descargó el archivo de la sesión con el reporte final'),
          ('sesion_valida', 'Sesión válida'), ('notas', 'Notas del moderador (opcional)')]
FINALES = [('mas_dificil', '¿Qué le resultó más difícil?'),
           ('comodidad', '¿Qué tan cómodo se sintió con que la aplicación analizara su expresión?'),
           ('usaria', '¿Usaría una aplicación así en una entrevista de trabajo real?'),
           ('comentario', 'Comentario (opcional)')]
COL_SESION = ['participante', 'fecha', 'modelo', 'computadora', 'procesador', 'ram_gb'] + [c for c, _ in SESION]
COL_TAREAS = ['participante', 'fecha', 'modelo', 'computadora', 'procesador', 'ram_gb', 'usa_lentes', 'tarea',
              'resultado', 'tiempo_s']


def _texto(v):
    if v is None:
        return ''
    if hasattr(v, 'strftime'):  # fecha y hora que openpyxl devuelve como objeto
        return v.strftime('%d/%m/%Y %H:%M:%S')
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def leer_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as fh:
        return [{k.strip(): _texto(v) for k, v in fila.items() if k} for fila in csv.DictReader(fh)]


def leer_xlsx(path):
    from openpyxl import load_workbook
    wb = load_workbook(path, data_only=True, read_only=True)
    if PESTANA not in wb.sheetnames:
        raise SystemExit(f'{path}: falta la pestaña «{PESTANA}» (hay: {", ".join(wb.sheetnames)})')
    filas = list(wb[PESTANA].iter_rows(values_only=True))
    enc = [_texto(c) for c in filas[0]]
    return [{k: _texto(v) for k, v in zip(enc, f) if k} for f in filas[1:] if any(c not in (None, '') for c in f)]


def _col(fila, titulo):
    if titulo not in fila:
        raise SystemExit(f'falta la pregunta «{titulo}»; ¿se cambió el formulario?')
    return fila[titulo]


def asignacion(p):
    """Computadora y modelo que corresponden al código según el protocolo."""
    n = int(p[1:])
    return ('PC1' if n <= 5 else 'PC2'), ('M1' if n % 2 else 'M4')


def escribir(path, columnas, filas):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=columnas)
        w.writeheader()
        w.writerows(filas)


def importar(filas, salida):
    ultima = {}
    for f in filas:
        p = _col(f, 'Participante').upper()
        if not re.fullmatch(r'P\d{2}', p):
            raise SystemExit(f'código de participante no válido: {p!r}')
        if p in ultima:
            print(f'aviso: {p} tiene más de una respuesta; se usa la última', file=sys.stderr)
        ultima[p] = f

    sesiones, tareas, tabla, sus, finales = [], [], [], [], []
    for p in sorted(ultima):
        f = ultima[p]
        pc, modelo = asignacion(p)
        fecha = (f.get('Marca temporal') or f.get('Timestamp') or '').split(' ')[0]
        s = {'participante': p, 'fecha': fecha, 'modelo': modelo, 'computadora': pc, **FICHA.get(pc, {}),
             **{c: _col(f, t) for c, t in SESION}}
        sesiones.append(s)
        ancha = {'participante': p}
        for tid, t_res, t_tiempo in TAREAS:
            ancha[f'{tid}_resultado'] = _col(f, t_res)[:1]
            ancha[f'{tid}_tiempo_s'] = _col(f, t_tiempo) if t_tiempo else ''
            tareas.append({k: s[k] for k in ('participante', 'fecha', 'modelo', 'computadora', 'procesador', 'ram_gb',
                                             'usa_lentes')} |
                          {'tarea': tid, 'resultado': _col(f, t_res)[:1], 'tiempo_s': _col(f, t_tiempo) if t_tiempo else ''})
        tabla.append(ancha)
        frases = sorted((t for t in f if re.match(r'\d+\. ', t)), key=lambda t: int(t.split('.')[0]))
        if len(frases) != 10:
            raise SystemExit(f'se esperaban 10 frases del SUS y hay {len(frases)}')
        sus.append({'participante': p, **{f'q{i}': f[t] for i, t in enumerate(frases, start=1)}})
        finales.append({'participante': p, **{c: _col(f, t) for c, t in FINALES}})

    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    escribir(salida / 'sesiones.csv', COL_SESION, sesiones)
    escribir(salida / 'registro_tareas.csv', COL_TAREAS, tareas)
    escribir(salida / 'tareas_tabla.csv', ['participante'] + [f'{t}_{c}' for t, _, _ in TAREAS
                                                              for c in ('resultado', 'tiempo_s')], tabla)
    escribir(salida / 'sus_respuestas.csv', ['participante'] + [f'q{i}' for i in range(1, 11)], sus)
    escribir(salida / 'preguntas_finales.csv', ['participante'] + [c for c, _ in FINALES], finales)
    print(f'{len(sesiones)} participantes en {salida}')
    return sesiones, tareas, sus, finales


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--xlsx', help='hoja de cálculo de respuestas descargada como Excel')
    ap.add_argument('--csv', help='pestaña Respuestas descargada como CSV')
    ap.add_argument('--salida', default='usabilidad')
    a = ap.parse_args()
    if a.xlsx:
        filas = leer_xlsx(a.xlsx)
    elif a.csv:
        filas = leer_csv(a.csv)
    else:
        ap.error('use --xlsx o --csv')
    importar(filas, a.salida)


if __name__ == '__main__':
    main()
