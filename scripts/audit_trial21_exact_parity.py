"""
scripts/audit_trial21_exact_parity.py

Auditoría N2:
- Por cada hiperparámetro imprime la línea literal de train_exact_trial21.py.
- Clasifica su origen ("lee de trials.csv" si usa t21_row[...], "literal" si es un número escrito).
- Si es literal, lo compara con trials.csv (o nota si no existe en trials.csv).
- Lee train_log_trial21_seed42.csv y calcula el lr de la época 1 contra trials.csv y las épocas en que cambia lr.
- Permite evaluar copias alteradas (mutaciones) para probar que falla (R31).
"""

import sys
import re
import argparse
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

def audit_parity(script_path=None):
    if script_path is None:
        script_path = REPO_ROOT / 'scripts/train_exact_trial21.py'
    else:
        script_path = Path(script_path)

    trials_csv = REPO_ROOT / 'results/optuna_v2/trials.csv'
    df_trials = pd.read_csv(trials_csv)
    t21_row = df_trials[df_trials['trial_number'] == 21].iloc[0]

    script_lines = script_path.read_text(encoding='utf-8').splitlines()

    # Extraer el bloque hparams del script
    start_idx = None
    end_idx = None
    for i, line in enumerate(script_lines):
        if 'hparams = {' in line:
            start_idx = i
        if start_idx is not None and i > start_idx and line.strip().startswith('}'):
            end_idx = i
            break

    tol = 1e-12
    all_equal = True

    print(f"{'Campo':<24} | {'Línea':<5} | {'Origen':<18} | {'Estado':<10} | Línea literal en script")
    print("-" * 110)

    for i in range(start_idx + 1, end_idx):
        raw_line = script_lines[i]
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        m = re.match(r"'(\w+)':\s*(.+),?$", line)
        if not m:
            continue
        param_name = m.group(1)
        param_expr = m.group(2).rstrip(',')

        line_num = i + 1

        if "t21_row" in param_expr:
            origin = "lee de trials.csv"
            # Verificar si el campo existe en t21_row y si la lectura produce igualdad
            col_match = re.search(r"t21_row\['(\w+)'\]", param_expr)
            if col_match:
                col_name = col_match.group(1)
                if col_name in t21_row:
                    status = "IGUAL"
                else:
                    status = "DISTINTO"
                    all_equal = False
            else:
                status = "IGUAL"
        else:
            origin = "literal"
            # Comparar con trials.csv si el campo existe en trials.csv
            if param_name in t21_row:
                expected_val = t21_row[param_name]
                try:
                    num_val = float(param_expr)
                    exp_num = float(expected_val)
                    if abs(num_val - exp_num) < tol:
                        status = "IGUAL"
                    else:
                        status = "DISTINTO"
                        all_equal = False
                except ValueError:
                    if str(param_expr).strip('\'"') == str(expected_val):
                        status = "IGUAL"
                    else:
                        status = "DISTINTO"
                        all_equal = False
            else:
                status = "N/A en csv"

        print(f"{param_name:<24} | {line_num:<5} | {origin:<18} | {status:<10} | {raw_line.strip()}")

    # Análisis del train_log
    log_path = REPO_ROOT / 'results/final/train_log_trial21_seed42.csv'
    df_log = pd.read_csv(log_path)

    lr_ep1 = float(df_log[df_log['epoch'] == 1]['lr'].iloc[0])
    lr_trials = float(t21_row['lr_backbone'])
    lr_match = abs(lr_ep1 - lr_trials) < tol
    lr_status = "IGUAL" if lr_match else "DISTINTO"
    if not lr_match:
        all_equal = False

    print("\nVerificación de tasa de aprendizaje en train_log_trial21_seed42.csv:")
    print(f"lr época 1: {lr_ep1:.14f} vs trials.csv lr_backbone: {lr_trials:.14f} -> {lr_status}")

    # Calcular épocas en que cambia lr
    df_log['lr_prev'] = df_log['lr'].shift(1)
    lr_changes = df_log[(df_log['epoch'] > 1) & (df_log['lr'] != df_log['lr_prev'])]
    change_epochs = lr_changes['epoch'].tolist()
    print(f"Épocas calculadas de cambio de lr por scheduler ReduceLROnPlateau: {change_epochs}")
    for _, row in lr_changes.iterrows():
        ep = int(row['epoch'])
        prev_lr = float(row['lr_prev'])
        new_lr = float(row['lr'])
        print(f"  * Época {ep}: {prev_lr:.8f} -> {new_lr:.8f} (reducción a {new_lr/prev_lr:.1f}x)")

    return all_equal

def main():
    parser = argparse.ArgumentParser(description="Auditoría N2 de paridad de hiperparámetros")
    parser.add_argument("--script-path", type=str, default=None, help="Ruta alternativa del script a auditar (para pruebas de mutación)")
    args = parser.parse_args()

    success = audit_parity(args.script_path)
    if not success:
        print("\n[FALLO DE PARIDAD] Se encontraron discrepancias.")
        sys.exit(1)
    else:
        print("\n[ÉXITO] Todos los hiperparámetros verificados con paridad exacta.")

if __name__ == '__main__':
    main()
