import optuna

storage_url = 'sqlite:///optuna_fase_b.db'
study = optuna.load_study(study_name='fase_b_hpo', storage=storage_url)

print(f'Total trials: {len(study.trials)}')
print(f'Pareto Front Size: {len(study.best_trials)}')

print('| Trial | Val Acc | Disgust F1 | lr_backbone | lr_head | label_smoothing | loss_type | beta |')
print('|---|---|---|---|---|---|---|---|')

for t in study.best_trials:
    v_acc = t.values[0]
    v_f1 = t.values[1]
    p = t.params
    beta_str = str(p.get("beta", "N/A"))
    if beta_str != "N/A":
        beta_str = f"{p['beta']:.4f}"
    print(f"| {t.number} | {v_acc:.4f} | {v_f1:.4f} | {p['lr_backbone']:.2e} | {p['lr_head']:.2e} | {p['label_smoothing']:.4f} | {p['loss_type']} | {beta_str} |")
