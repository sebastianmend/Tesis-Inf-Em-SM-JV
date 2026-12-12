"""Prueba de la importación del formulario de Google de la prueba de usabilidad.

Arma la pestaña de respuestas con los mismos títulos de pregunta que crea
usabilidad/formularios/crear_formulario.gs y comprueba los CSV que deja el script.
Ejecutar: python -m pytest tests/test_importar_formularios.py -v
"""
import csv
import os
import subprocess
import sys

import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(RAIZ, 'scripts', 'importar_formularios.py')
GS = os.path.join(RAIZ, 'usabilidad', 'formularios', 'crear_formulario.gs')
SUS = ['Creo que me gustaría usar este sistema frecuentemente.', 'Encontré el sistema innecesariamente complejo.',
       'Pensé que el sistema era fácil de usar.',
       'Creo que necesitaría la ayuda de personal técnico para poder usar este sistema.',
       'Encontré que las diversas funciones de este sistema estaban bien integradas.',
       'Pensé que había demasiada inconsistencia en este sistema.',
       'Imagino que la mayoría de las personas podrían aprender a usar este sistema muy rápidamente.',
       'Encontré el sistema muy difícil de usar.', 'Me sentí muy seguro(a) usando el sistema.',
       'Necesité aprender muchas cosas antes de poder empezar a usar este sistema.']
MOD = ['Participante', 'Moderador', 'Edad', 'Ocupación', 'Usa lentes',
       'T1. Iniciar la entrevista (máximo 3 min): resultado', 'T1 tiempo (s)',
       'T2. Responder la entrevista hablando hasta el aviso del minuto 10: resultado',
       'T3. Terminar y leer el reporte (máximo 2 min): resultado', 'T3 tiempo (s)',
       'Se descargó el archivo de la sesión con el reporte final', 'Sesión válida', 'Notas del moderador (opcional)']
FIN = ['¿Qué le resultó más difícil?', '¿Qué tan cómodo se sintió con que la aplicación analizara su expresión?',
       '¿Usaría una aplicación así en una entrevista de trabajo real?', 'Comentario (opcional)']
ENC = ['Marca temporal'] + MOD + [f'{i}. {s}' for i, s in enumerate(SUS, start=1)] + FIN


def _fila(p, sus, notas=''):
    return (['15/12/2026 10:30:00', p, 'Jean', '18–24', 'Otro estudiante', 'Sí', 'E (sin ayuda)', '42',
             'A (con ayuda)', 'E (sin ayuda)', '35', 'Sí', 'Sí', notas] + [str(v) for v in sus] +
            ['Responder hablando', '4', 'Tal vez', ''])


def _csv(path, filas):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(ENC)
        w.writerows(filas)


def _leer(path):
    return list(csv.DictReader(open(path, encoding='utf-8')))


def test_titulos_iguales_al_script_de_google():
    gs = open(GS, encoding='utf-8').read()
    for t in MOD + FIN + SUS:
        assert t in gs, t


def test_importa_el_formulario(tmp_path):
    _csv(tmp_path / 'r.csv', [_fila('P06', [3] * 10), _fila('P01', [4, 2, 4, 1, 4, 2, 5, 1, 4, 2], 'Pidió repetir'),
                              _fila('P06', [5, 1, 5, 1, 5, 1, 5, 1, 5, 1])])
    out = tmp_path / 'out'
    r = subprocess.run([sys.executable, SCRIPT, '--csv', str(tmp_path / 'r.csv'), '--salida', str(out)],
                       capture_output=True, text=True, check=True)
    assert '2 participantes' in r.stdout and 'P06 tiene más de una respuesta' in r.stderr
    sus = _leer(out / 'sus_respuestas.csv')
    assert [s['participante'] for s in sus] == ['P01', 'P06']
    assert [sus[0][f'q{i}'] for i in range(1, 11)] == ['4', '2', '4', '1', '4', '2', '5', '1', '4', '2']
    assert sus[1]['q1'] == '5'  # se usa la última respuesta de P06
    s = _leer(out / 'sesiones.csv')
    assert [(x['participante'], x['computadora'], x['modelo'], x['procesador']) for x in s] == \
        [('P01', 'PC1', 'M1', 'Apple M4'), ('P06', 'PC2', 'M4', 'Apple M1')]
    assert s[0]['fecha'] == '15/12/2026' and s[0]['notas'] == 'Pidió repetir' and s[0]['archivo_descargado'] == 'Sí'
    t = _leer(out / 'registro_tareas.csv')
    assert [(x['tarea'], x['resultado'], x['tiempo_s']) for x in t[:3]] == [('T1', 'E', '42'), ('T2', 'A', ''),
                                                                           ('T3', 'E', '35')]
    assert _leer(out / 'tareas_tabla.csv')[0] == {'participante': 'P01', 'T1_resultado': 'E', 'T1_tiempo_s': '42',
                                                  'T2_resultado': 'A', 'T2_tiempo_s': '', 'T3_resultado': 'E',
                                                  'T3_tiempo_s': '35'}
    f = _leer(out / 'preguntas_finales.csv')
    assert (f[0]['mas_dificil'], f[0]['comodidad'], f[0]['usaria']) == ('Responder hablando', '4', 'Tal vez')


def test_lee_el_excel_descargado(tmp_path):
    openpyxl = pytest.importorskip('openpyxl')
    wb = openpyxl.Workbook()
    a = wb.active
    a.title = 'Respuestas'
    a.append(ENC)
    a.append(_fila('P03', [1, 5, 1, 5, 1, 5, 1, 5, 1, 5]))
    wb.save(tmp_path / 'r.xlsx')
    out = tmp_path / 'out'
    subprocess.run([sys.executable, SCRIPT, '--xlsx', str(tmp_path / 'r.xlsx'), '--salida', str(out)], check=True,
                   capture_output=True, text=True)
    assert _leer(out / 'sus_respuestas.csv') == [{'participante': 'P03', **{f'q{i}': ('1' if i % 2 else '5')
                                                                           for i in range(1, 11)}}]


def test_falla_si_cambio_una_pregunta(tmp_path):
    path = tmp_path / 'r.csv'
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow([h if h != 'Sesión válida' else 'Sesion valida' for h in ENC])
        w.writerow(_fila('P01', [3] * 10))
    r = subprocess.run([sys.executable, SCRIPT, '--csv', str(path), '--salida', str(tmp_path / 'o')],
                       capture_output=True, text=True)
    assert r.returncode != 0 and 'Sesión válida' in r.stderr


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
