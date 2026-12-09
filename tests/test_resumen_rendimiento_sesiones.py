"""Prueba del resumen de la telemetría por sesión (modo prueba con usuarios).

Genera dos archivos con el mismo formato que descarga templates/index.html con ?prueba=PNN
y comprueba que el script deja una fila por participante con los valores esperados.
Ejecutar: python -m pytest tests/test_resumen_rendimiento_sesiones.py -v
"""
import csv
import json
import os
import subprocess
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(RAIZ, 'scripts', 'resumen_rendimiento_sesiones.py')
UA_CHROME = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) '
             'Chrome/157.0.0.0 Safari/537.36')


def _sesion(participante, modelo, total_ms, con_rostro, sin_rostro, chat_ms):
    st = lambda v: {'median': v, 'p95': v + 10, 'mean': v, 'min': v - 5, 'max': v + 15}  # noqa: E731
    total = con_rostro + sin_rostro
    return {
        'generated_by': 'templates/index.html (telemetría por sesión, prueba con usuarios)', 'formato': 1,
        'participante': participante, 'session_id': 'x',
        'model': {'id': modelo, 'filename': 'm.onnx', 'input_size': 224},
        'started_at': '2026-12-10T15:00:00.000Z', 'finished_at': '2026-12-10T15:20:00.000Z',
        'duracion_reloj_s': 1200.0, 'duracion_configurada_s': 1200, 'tiempo_respuestas_s': 640,
        'fin': 'boton', 'app_lista_ms': 5432.1,
        'environment': {'user_agent': UA_CHROME, 'logical_cores': 8, 'device_memory_gb': 8,
                        'ort_web': '1.14.0', 'wasm_threads': 4, 'cross_origin_isolated': False,
                        'video': '640x480', 'pantalla': '1920x1080', 'device_pixel_ratio': 1},
        'ciclos': {'total': total, 'con_rostro': con_rostro, 'sin_rostro': sin_rostro,
                   'tasa_deteccion_pct': round(100 * con_rostro / total, 1), 'omitidos': 0, 'errores': 0},
        'summary': {'mediapipe_ms': st(50.0), 'preprocess_ms': st(2.0), 'onnx_ms': st(total_ms - 52),
                    'total_ms': st(total_ms), 'interval_ms': st(500.0)},
        'ocupacion_500ms_pct': round(100 * total_ms / 500, 1),
        'llm': {'turnos': 2, 'respuestas_ok': 2, 'errores': 0, 'simulacion': False,
                'chat_ms': st(chat_ms), 'evaluate_ms': 9000.0, 'evaluate_ok': True, 'por_turno': []},
        'memoria_js_mb': {'muestras': 3, 'mediana': 40.0, 'max': 45.5},
        'cycles': [],
    }


def test_una_fila_por_participante(tmp_path):
    (tmp_path / 'rendimiento_P02_M4.json').write_text(
        json.dumps(_sesion('P02', 'M4', 157.0, 2300, 100, 2100.0)), encoding='utf-8')
    (tmp_path / 'rendimiento_P01_M1.json').write_text(
        json.dumps(_sesion('P01', 'M1', 118.0, 2400, 0, 1800.0)), encoding='utf-8')
    salida = tmp_path / 'resumen.csv'
    r = subprocess.run([sys.executable, SCRIPT, str(tmp_path / '*.json'), '--csv', str(salida)],
                       capture_output=True, text=True, check=True)
    assert '2 sesiones' in r.stdout
    filas = list(csv.DictReader(open(salida, encoding='utf-8')))
    assert [f['participante'] for f in filas] == ['P01', 'P02']
    p1, p2 = filas
    assert (p1['modelo'], p1['navegador'], p1['ciclo_mediana_ms'], p1['ocupacion_500ms_pct']) == \
        ('M1', 'Chrome 157', '118.0', '23.6')
    assert (p2['tasa_deteccion_pct'], p2['ciclo_p95_ms'], p2['llm_mediana_ms']) == ('95.8', '167.0', '2100')
    assert p1['duracion_reloj_min'] == '20.0' and p1['app_lista_s'] == '5.4'


def test_rechaza_telemetria_de_120_ciclos(tmp_path):
    (tmp_path / 'latencia_camara_M1.json').write_text(json.dumps({'model': {'id': 'M1'}, 'summary': {}}),
                                                      encoding='utf-8')
    r = subprocess.run([sys.executable, SCRIPT, str(tmp_path / '*.json'), '--csv', str(tmp_path / 'r.csv')],
                       capture_output=True, text=True)
    assert r.returncode != 0 and 'formato 1' in r.stderr
