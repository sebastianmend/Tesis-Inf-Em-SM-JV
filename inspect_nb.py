import json

with open('notebooks/eda_comparativo_fer.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb.get('cells', [])

start_idx = -1
for i, c in enumerate(cells):
    if c['cell_type'] == 'markdown':
        source = "".join(c.get('source', []))
        if 'Muro de Rostros' in source:
            start_idx = i
            break

if start_idx == -1:
    start_idx = len(cells) - 3

for i in range(start_idx, len(cells)):
    c = cells[i]
    print(f"--- Cell {i} ({c['cell_type']}) ---")
    print("".join(c.get('source', [])))
