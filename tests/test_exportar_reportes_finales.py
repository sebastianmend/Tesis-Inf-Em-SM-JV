"""Prueba de la exportación del reporte final por participante (modo prueba con usuarios).

Genera dos archivos de telemetría con el campo reporte_final que descarga templates/index.html
con ?prueba=PNN y comprueba que el script deja un reporte por participante y el índice CSV.
Ejecutar: python -m pytest tests/test_exportar_reportes_finales.py -v
"""
import csv
import json
import os
import subprocess
import sys

import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(RAIZ, 'scripts', 'exportar_reportes_finales.py')


def _sesion(participante, modelo, resumen, texto, ok=True):
    return {
        'formato': 1, 'participante': participante,
        'model': {'id': modelo, 'filename': 'm.onnx', 'input_size': 224},
        'started_at': '2026-12-15T15:00:00.000Z', 'finished_at': '2026-12-15T15:20:00.000Z',
        'llm': {'turnos': 3, 'simulacion': False, 'evaluate_ok': ok},
        'reporte_final': {'resumen_biometrico': resumen, 'html': '<p>x</p>', 'texto': texto},
        'cycles': [],
    }


def test_un_reporte_por_participante(tmp_path):
    entrada = tmp_path / 'json'
    entrada.mkdir()
    (entrada / 'rendimiento_P02_M4.json').write_text(json.dumps(_sesion(
        'P02', 'M4', 'El candidato miró a la pantalla el 88% del tiempo. Desglose de emociones: '
        'Neutral (30%), Feliz (55%), Sorpresa (15%).', 'Evaluación\nBuena comunicación.')), encoding='utf-8')
    (entrada / 'rendimiento_P01_M1.json').write_text(json.dumps(_sesion(
        'P01', 'M1', 'El candidato miró a la pantalla el 92% del tiempo. Desglose de emociones: Neutral (100%).',
        'Evaluación\nRespuestas claras y completas.')), encoding='utf-8')
    salida = tmp_path / 'reportes'
    r = subprocess.run([sys.executable, SCRIPT, str(entrada / '*.json'), '--salida', str(salida)],
                       capture_output=True, text=True, check=True)
    assert '2 reportes finales' in r.stdout
    filas = list(csv.DictReader(open(salida / 'reportes_finales.csv', encoding='utf-8')))
    assert [f['participante'] for f in filas] == ['P01', 'P02']
    p1, p2 = filas
    assert (p1['atencion_pct'], p1['emocion_predominante'], p1['emocion_predominante_pct']) == ('92', 'Neutral', '100')
    assert (p2['emocion_predominante'], p2['emociones']) == ('Feliz', 'Feliz 55%; Neutral 30%; Sorpresa 15%')
    assert p1['fecha'] == '2026-12-15' and p1['reporte_ok'] == 'True' and p1['palabras_reporte'] == '5'
    md = (salida / 'reporte_final_P02_M4.md').read_text(encoding='utf-8')
    assert '# Reporte final de la sesión P02' in md and 'Buena comunicación.' in md and 'Modelo: M4' in md


def test_falla_si_no_hay_reporte(tmp_path):
    d = _sesion('P03', 'M1', '', '')
    del d['reporte_final']
    (tmp_path / 'rendimiento_P03_M1.json').write_text(json.dumps(d), encoding='utf-8')
    r = subprocess.run([sys.executable, SCRIPT, str(tmp_path / '*.json'), '--salida', str(tmp_path / 'o')],
                       capture_output=True, text=True)
    assert r.returncode != 0 and 'no tiene reporte final' in r.stderr


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
