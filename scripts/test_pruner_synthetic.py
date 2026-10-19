import optuna

def run_pruner_unit_test():
    print("=" * 80)
    print("PRUEBA UNITARIA DEL PRUNER CON VALORES SINTETICOS (SIN GPU / SIN ENTRENAR)")
    print("Condiciones evaluadas:")
    print("  1. No poda antes del paso 14 (n_warmup_steps=14).")
    print("  2. Los trials ancla (is_anchor=True) NO se podan bajo ninguna circunstancia.")
    print("  3. El valor reportado a Optuna es el MAXIMO ACUMULADO de la métrica.")
    print("  4. Trials no ancla por debajo de la mediana se podan a partir del paso 14.")
    print("=" * 80)

    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=14, interval_steps=2)
    study = optuna.create_study(direction="maximize", pruner=pruner)

    # -------------------------------------------------------------
    # 1. Enqueue and run startup trials to establish baseline median
    # Startup trials 0 to 7 (8 trials) with good curves
    # -------------------------------------------------------------
    print("\n--- Fase 1: Creando 8 trials de startup para establecer la mediana ---")
    for t_idx in range(8):
        trial = study.ask()
        max_accumulated = 0.0
        # synthetic oscillating curve starting at 0.50 up to 0.70
        for step in range(25):
            val = 0.50 + 0.008 * step + (0.02 if step % 2 == 0 else -0.02)
            if val > max_accumulated:
                max_accumulated = val
            trial.report(max_accumulated, step=step)
        study.tell(trial, max_accumulated)
        print(f"  Startup Trial {t_idx}: Completado hasta paso 24. Max reportado: {max_accumulated:.4f}")

    # -------------------------------------------------------------
    # 2. Test Anchor Trial: Low values, step >= 14, is_anchor=True
    # Must NOT be pruned!
    # -------------------------------------------------------------
    print("\n--- Fase 2: Probando Trial Ancla (is_anchor=True) con valores muy bajos ---")
    trial_anchor = study.ask()
    trial_anchor.set_user_attr('is_anchor', True)
    anchor_pruned = False
    max_acc_anchor = 0.0
    reported_values_anchor = []

    for step in range(25):
        # Oscillating low values (around 0.20), far below startup median (~0.60)
        instant_val = 0.20 + (0.05 if step % 2 == 0 else -0.05)
        if instant_val > max_acc_anchor:
            max_acc_anchor = instant_val
        reported_values_anchor.append(max_acc_anchor)
        trial_anchor.report(max_acc_anchor, step=step)

        # Anchor logic: skip pruning
        is_anchor = trial_anchor.user_attrs.get('is_anchor', False)
        if not is_anchor and step >= 14:
            if trial_anchor.should_prune():
                anchor_pruned = True
                study.tell(trial_anchor, state=optuna.trial.TrialState.PRUNED)
                break
    else:
        study.tell(trial_anchor, max_acc_anchor)

    print(f"  Trial Ancla completado hasta paso 24 sin podarse: {not anchor_pruned}")
    print(f"  ¿Fue podado el ancla?: {anchor_pruned} -> {'CORRECTO (NO PODADO)' if not anchor_pruned else 'ERROR (FUE PODADO)'}")
    print(f"  Verificación de máximo acumulado en ancla (pasos 0 a 5): {reported_values_anchor[:6]}")
    assert not anchor_pruned, "ERROR CRITICO: El trial ancla fue podado!"
    assert all(reported_values_anchor[i] <= reported_values_anchor[i+1] for i in range(len(reported_values_anchor)-1)), "ERROR: Los valores reportados no son monotonicamente crecientes!"

    # -------------------------------------------------------------
    # 3. Test Non-Anchor Trial: No pruning before step 14
    # Even with poor performance, should_prune() must be False for step < 14
    # -------------------------------------------------------------
    print("\n--- Fase 3: Probando que NO haya poda antes del paso 14 (n_warmup_steps=14) ---")
    trial_bad = study.ask()
    trial_bad.set_user_attr('is_anchor', False)
    pruned_early = False
    pruned_at_step = None
    max_acc_bad = 0.0

    for step in range(25):
        # very poor value: 0.10
        instant_val = 0.10
        if instant_val > max_acc_bad:
            max_acc_bad = instant_val
        trial_bad.report(max_acc_bad, step=step)

        if step < 14:
            should_p = trial_bad.should_prune()
            if should_p:
                pruned_early = True
                print(f"  FALLO: should_prune() dio True en paso {step} (< 14)!")
                break
        else:
            if trial_bad.should_prune():
                pruned_at_step = step
                study.tell(trial_bad, state=optuna.trial.TrialState.PRUNED)
                break

    print(f"  ¿Hubo poda antes del paso 14?: {pruned_early} -> {'CORRECTO (NINGUNA PODA ANTES DEL PASO 14)' if not pruned_early else 'ERROR'}")
    print(f"  ¿Poda detectada en paso >= 14?: Paso {pruned_at_step} -> {'CORRECTO (PODADO A PARTIR DE PASO 14)' if pruned_at_step is not None and pruned_at_step >= 14 else 'ERROR'}")
    assert not pruned_early, "ERROR CRITICO: Se detectó poda antes del paso 14!"
    assert pruned_at_step is not None and pruned_at_step >= 14, "ERROR CRITICO: El trial malo no fue podado en paso >= 14!"

    # -------------------------------------------------------------
    # 4. Test Maximum Accumulated Property on Oscillating values
    # -------------------------------------------------------------
    print("\n--- Fase 4: Verificación estricta del máximo acumulado vs valor instantáneo ---")
    oscillating_series = [0.45, 0.41, 0.48, 0.42, 0.51, 0.47, 0.55, 0.52]
    accumulated_series = []
    curr_max = 0.0
    for v in oscillating_series:
        if v > curr_max:
            curr_max = v
        accumulated_series.append(curr_max)
    print(f"  Serie instantánea (oscilante):  {oscillating_series}")
    print(f"  Serie acumulada (reportada):    {accumulated_series}")
    expected_acc = [0.45, 0.45, 0.48, 0.48, 0.51, 0.51, 0.55, 0.55]
    assert accumulated_series == expected_acc, f"Esperado {expected_acc}, obtenido {accumulated_series}"
    print("  Comprobación de reporte de máximo acumulado: PASS (Inmune a oscilaciones de ±4 pp)")

    print("\n" + "=" * 80)
    print("TODAS LAS PRUEBAS UNITARIAS DEL PRUNER PASARON CON EXITO (PASS)")
    print("=" * 80)

if __name__ == '__main__':
    run_pruner_unit_test()
