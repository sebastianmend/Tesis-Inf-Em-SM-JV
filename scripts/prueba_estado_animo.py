"""Prueba de estados de ánimo contra el servidor en ejecución (con Gemini real).

Repite la misma entrevista guionada bajo dos perfiles afectivos (triste y
feliz), varias veces cada uno, y guarda las preguntas generadas y la huella del
prompt de cada turno. Como el LLM no es determinista, también se repite cada
perfil para medir la variación natural: si el estado de ánimo no influye, la
diferencia entre perfiles no debe superar la variación dentro de un perfil, y
las huellas del prompt deben coincidir entre perfiles.

Uso:
  uvicorn app:app            # con GEMINI_API_KEY definida
  python scripts/prueba_estado_animo.py --url http://localhost:8000 --reps 5
Salida: usabilidad/estado_animo/resultados_<fecha>.csv y resumen_<fecha>.json
"""
import argparse
import csv
import difflib
import glob
import itertools
import json
import os
import statistics
from datetime import datetime

import requests

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESPUESTAS = [
    "Trabajé dos años como desarrollador backend en una empresa de logística.",
    "Mi mayor logro fue reducir a la mitad el tiempo de respuesta de una API.",
    "Me cuesta delegar, pero estoy aprendiendo a confiar más en el equipo.",
]
PERFILES = {
    "triste": {"emotion": "Triste", "attention": "Fuera de pantalla"},
    "feliz": {"emotion": "Feliz", "attention": "Pantalla"},
}


def similitud(a, b):
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    sello = datetime.now().strftime("%Y%m%d_%H%M%S")
    filas = []
    for perfil, rep in itertools.product(PERFILES, range(1, args.reps + 1)):
        sid = f"animo-{perfil}-{rep}-{sello}"
        for turno, texto in enumerate(RESPUESTAS, 1):
            cuerpo = {"message": texto, "session_id": sid, "turn": turno, **PERFILES[perfil]}
            r = requests.post(f"{args.url}/api/chat", json=cuerpo, timeout=60).json()
            filas.append({"perfil": perfil, "rep": rep, "turno": turno, "session_id": sid,
                          "respuesta_candidato": texto, "pregunta_agente": r["reply"]})

    # Huellas del prompt desde la traza del servidor (mismo equipo)
    traza = {}
    for f in glob.glob(os.path.join(RAIZ, "logs", "agent_trace", "*.jsonl")):
        for l in open(f, encoding="utf-8"):
            e = json.loads(l)
            if e.get("endpoint") == "/api/chat":
                traza[(e["session_id"], e["turn"])] = e.get("prompt_sha256")
    for fila in filas:
        fila["prompt_sha256"] = traza.get((fila["session_id"], fila["turno"]))

    out = os.path.join(RAIZ, "usabilidad", "estado_animo")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"resultados_{sello}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader(); w.writerows(filas)

    resumen = {"fecha": sello, "reps": args.reps, "turnos": {}}
    for turno in range(1, len(RESPUESTAS) + 1):
        g = {p: [x["pregunta_agente"] for x in filas if x["perfil"] == p and x["turno"] == turno] for p in PERFILES}
        h = {p: {x["prompt_sha256"] for x in filas if x["perfil"] == p and x["turno"] == turno} for p in PERFILES}
        dentro = [similitud(a, b) for p in PERFILES for a, b in itertools.combinations(g[p], 2)]
        entre = [similitud(a, b) for a in g["triste"] for b in g["feliz"]]
        resumen["turnos"][turno] = {
            "prompt_identico_entre_perfiles": h["triste"] == h["feliz"] and None not in h["triste"],
            "similitud_media_dentro_de_perfil": round(statistics.mean(dentro), 3) if dentro else None,
            "similitud_media_entre_perfiles": round(statistics.mean(entre), 3),
        }
    with open(os.path.join(out, f"resumen_{sello}.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)
    print(json.dumps(resumen, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
