import json
import math
import numpy as np
from scipy import stats

def compute_ci(data, confidence=0.95):
    n = len(data)
    m = np.mean(data)
    s = np.std(data, ddof=1)
    dof = n - 1
    t_crit = stats.t.ppf((1 + confidence) / 2, dof)
    margin = t_crit * (s / math.sqrt(n))
    return m, s, (m - margin, m + margin)

def analyze_cv():
    with open('results/cv/cv_summary.json', 'r', encoding='utf-8') as f:
        summary = json.load(f)
        
    configs = ['campeon', 'trial_21', 'trial_16']
    config_labels = {
        'campeon': 'Campeón Manual V2',
        'trial_21': 'Trial 21 (Campeón Optuna v2)',
        'trial_16': 'Trial 16 (Subcampeón Optuna v2)'
    }
    
    stats_by_config = {}
    
    for cfg in configs:
        folds = summary[cfg]
        val_accs = [f['val_metrics']['accuracy'] for f in folds]
        val_accs_max = [f['val_acc_max'] for f in folds]
        f1_macros = [f['val_metrics']['f1_macro'] for f in folds]
        bal_accs = [f['val_metrics']['balanced_accuracy'] for f in folds]
        f1_weighteds = [f['val_metrics']['f1_weighted'] for f in folds]
        roc_aucs = [f['val_metrics']['roc_auc_macro'] for f in folds]
        log_losses = [f['val_metrics']['log_loss'] for f in folds]
        train_accs = [f['train_metrics']['accuracy'] for f in folds]
        gaps_acc = [f['gaps']['delta_accuracy'] for f in folds]
        
        # Per class disgust & surprise
        disgust_f1 = [f['val_metrics']['per_class']['Disgust']['f1'] for f in folds]
        disgust_prec = [f['val_metrics']['per_class']['Disgust']['precision'] for f in folds]
        disgust_rec = [f['val_metrics']['per_class']['Disgust']['recall'] for f in folds]
        disgust_ratios = [f['val_metrics']['disgust_ratio_pred_real'] for f in folds]
        
        surprise_f1 = [f['val_metrics']['per_class']['Surprise']['f1'] for f in folds]
        surprise_prec = [f['val_metrics']['per_class']['Surprise']['precision'] for f in folds]
        surprise_rec = [f['val_metrics']['per_class']['Surprise']['recall'] for f in folds]
        surprise_ratios = [f['val_metrics']['surprise_ratio_pred_real'] for f in folds]
        
        rate_n_d = [f['val_metrics']['rate_neutral_to_disgust'] for f in folds]
        rate_n_s = [f['val_metrics']['rate_neutral_to_surprise'] for f in folds]
        
        best_epochs = [f['best_epoch'] for f in folds]
        total_epochs = [f['total_epochs'] for f in folds]
        
        stats_by_config[cfg] = {
            'val_acc': compute_ci(val_accs),
            'val_acc_raw': val_accs,
            'val_acc_max': compute_ci(val_accs_max),
            'val_acc_max_raw': val_accs_max,
            'f1_macro': compute_ci(f1_macros),
            'f1_macro_raw': f1_macros,
            'bal_acc': compute_ci(bal_accs),
            'bal_acc_raw': bal_accs,
            'f1_weighted': compute_ci(f1_weighteds),
            'roc_auc': compute_ci(roc_aucs),
            'log_loss': compute_ci(log_losses),
            'train_acc': compute_ci(train_accs),
            'gap_acc': compute_ci(gaps_acc),
            'gap_acc_raw': gaps_acc,
            'disgust_f1': compute_ci(disgust_f1),
            'disgust_prec': compute_ci(disgust_prec),
            'disgust_rec': compute_ci(disgust_rec),
            'disgust_ratio': compute_ci(disgust_ratios),
            'surprise_f1': compute_ci(surprise_f1),
            'surprise_prec': compute_ci(surprise_prec),
            'surprise_rec': compute_ci(surprise_rec),
            'surprise_ratio': compute_ci(surprise_ratios),
            'rate_n_d': compute_ci(rate_n_d),
            'rate_n_s': compute_ci(rate_n_s),
            'best_epochs': best_epochs,
            'total_epochs': total_epochs
        }
        
    # Statistical tests
    # Trial 21 vs Campeon
    t21_f1 = stats_by_config['trial_21']['f1_macro_raw']
    camp_f1 = stats_by_config['campeon']['f1_macro_raw']
    t16_f1 = stats_by_config['trial_16']['f1_macro_raw']
    
    t21_acc = stats_by_config['trial_21']['val_acc_raw']
    camp_acc = stats_by_config['campeon']['val_acc_raw']
    t16_acc = stats_by_config['trial_16']['val_acc_raw']
    
    paired_t_f1_t21_camp = stats.ttest_rel(t21_f1, camp_f1)
    wilcoxon_f1_t21_camp = stats.wilcoxon(np.array(t21_f1) - np.array(camp_f1))
    
    paired_t_acc_t21_camp = stats.ttest_rel(t21_acc, camp_acc)
    wilcoxon_acc_t21_camp = stats.wilcoxon(np.array(t21_acc) - np.array(camp_acc))
    
    paired_t_f1_t21_t16 = stats.ttest_rel(t21_f1, t16_f1)
    paired_t_acc_t21_t16 = stats.ttest_rel(t21_acc, t16_acc)
    
    print("=== SUMMARY METRICS ===")
    for cfg in configs:
        lbl = config_labels[cfg]
        st = stats_by_config[cfg]
        print(f"\n[{lbl}]")
        print(f"  F1-Macro: {st['f1_macro'][0]:.4f} +/- {st['f1_macro'][1]:.4f} (IC 95%: [{st['f1_macro'][2][0]:.4f}, {st['f1_macro'][2][1]:.4f}])")
        print(f"  Val Acc en mejor F1: {st['val_acc'][0]:.4f} +/- {st['val_acc'][1]:.4f} (IC 95%: [{st['val_acc'][2][0]:.4f}, {st['val_acc'][2][1]:.4f}])")
        print(f"  Val Acc Max: {st['val_acc_max'][0]:.4f} +/- {st['val_acc_max'][1]:.4f}")
        print(f"  Balanced Acc: {st['bal_acc'][0]:.4f} +/- {st['bal_acc'][1]:.4f}")
        print(f"  ROC-AUC Macro: {st['roc_auc'][0]:.4f} +/- {st['roc_auc'][1]:.4f}")
        print(f"  Log-Loss: {st['log_loss'][0]:.4f} +/- {st['log_loss'][1]:.4f}")
        print(f"  Train-Val Acc Gap: {st['gap_acc'][0]:.4f} +/- {st['gap_acc'][1]:.4f}")
        print(f"  Disgust F1: {st['disgust_f1'][0]:.4f} | Prec: {st['disgust_prec'][0]:.4f} | Rec: {st['disgust_rec'][0]:.4f} | Pred/Real: {st['disgust_ratio'][0]:.4f}")
        print(f"  Surprise F1: {st['surprise_f1'][0]:.4f} | Prec: {st['surprise_prec'][0]:.4f} | Rec: {st['surprise_rec'][0]:.4f} | Pred/Real: {st['surprise_ratio'][0]:.4f}")
        print(f"  Neutral->Disgust: {st['rate_n_d'][0]*100:.2f}% | Neutral->Surprise: {st['rate_n_s'][0]*100:.2f}%")
        print(f"  Folds F1 raw: {[round(x, 4) for x in st['f1_macro_raw']]}")
        print(f"  Folds Acc raw: {[round(x, 4) for x in st['val_acc_raw']]}")
        print(f"  Folds Gaps raw: {[round(x, 4) for x in st['gap_acc_raw']]}")

    print("\n=== COMPARISON TESTS ===")
    print(f"Trial 21 vs Campeon:")
    print(f"  Delta F1-Macro mean: {stats_by_config['trial_21']['f1_macro'][0] - stats_by_config['campeon']['f1_macro'][0]:+.4f}")
    print(f"  Paired t-test F1: t = {paired_t_f1_t21_camp.statistic:.4f}, p = {paired_t_f1_t21_camp.pvalue:.5f}")
    print(f"  Delta Val Acc mean: {stats_by_config['trial_21']['val_acc'][0] - stats_by_config['campeon']['val_acc'][0]:+.4f}")
    print(f"  Paired t-test Acc: t = {paired_t_acc_t21_camp.statistic:.4f}, p = {paired_t_acc_t21_camp.pvalue:.5f}")
    
    print(f"\nTrial 21 vs Trial 16:")
    print(f"  Delta F1-Macro mean: {stats_by_config['trial_21']['f1_macro'][0] - stats_by_config['trial_16']['f1_macro'][0]:+.4f}")
    print(f"  Paired t-test F1: t = {paired_t_f1_t21_t16.statistic:.4f}, p = {paired_t_f1_t21_t16.pvalue:.5f}")
    print(f"  Delta Val Acc mean: {stats_by_config['trial_21']['val_acc'][0] - stats_by_config['trial_16']['val_acc'][0]:+.4f}")
    print(f"  Paired t-test Acc: t = {paired_t_acc_t21_t16.statistic:.4f}, p = {paired_t_acc_t21_t16.pvalue:.5f}")

if __name__ == '__main__':
    analyze_cv()
