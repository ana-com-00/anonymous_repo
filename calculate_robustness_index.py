#!/usr/bin/env python
"""
Compute Robustness Index (RI) and Delta RI.

RI = A_Disease - (A_Hosp - A_Hosp_Random)
where A_Hosp_Random = 0.5 (random baseline for multi-class AUC)

Delta RI = RI_Adversarial - RI_MLP
where RI_MLP is the baseline RI at lambda=0.0
"""
import json
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

A_HOSP_RANDOM = 0.5  # random baseline for multi-class AUC

def load_baseline_from_summary(summary_file):
    """Load baseline (lambda=0.0) from summary file."""
    baseline = None
    if os.path.exists(summary_file):
        with open(summary_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                if '| 0.0 |' in line or '| 0 |' in line:
                    parts = [p.strip() for p in line.split('|') if p.strip()]
                    if len(parts) >= 7:
                        try:
                            baseline = {
                                'disease_acc': float(parts[1].split('±')[0]),
                                'disease_auc': float(parts[2].split('±')[0]),
                                'hospital_acc': float(parts[4].split('±')[0]),
                                'hospital_auc': float(parts[5].split('±')[0])
                            }
                            break
                        except:
                            continue
    return baseline

def calculate_ri(disease_score, hospital_score, metric='auc'):
    """
    Compute Robustness Index.

    Args:
        disease_score: disease classification accuracy or AUC
        hospital_score: hospital classification accuracy or AUC
        metric: 'acc' or 'auc'

    Returns:
        RI value
    """
    return disease_score - (hospital_score - A_HOSP_RANDOM)

def calculate_ri_with_std(disease_score, disease_std, hospital_score, hospital_std, metric='auc'):
    """
    Compute RI and its std via error propagation.

    RI = A_Disease - (A_Hosp - 0.5) = A_Disease - A_Hosp + 0.5
    std(RI) = sqrt(std(A_Disease)^2 + std(A_Hosp)^2)
    """
    ri_mean = calculate_ri(disease_score, hospital_score, metric)
    ri_std = np.sqrt(disease_std**2 + hospital_std**2)
    return ri_mean, ri_std

def process_model_results(results_dir="lambda_grl_analysis", metric='auc'):
    """
    Process all model results and compute RI and Delta RI.

    Args:
        results_dir: directory containing results
        metric: 'acc' or 'auc' for RI computation
    """
    json_files = sorted(glob.glob(os.path.join(results_dir, "lambda_grl_results_*.json")))

    all_results = {}

    for json_file in json_files:
        model_name = os.path.basename(json_file).replace("lambda_grl_results_", "").replace(".json", "")
        print(f"\nProcessing model: {model_name}")

        with open(json_file, 'r') as f:
            data = json.load(f)

        summary_file = os.path.join(results_dir, f"lambda_grl_summary_{model_name}.md")
        baseline = load_baseline_from_summary(summary_file)

        if baseline is None:
            print(f"  Warning: baseline (lambda=0.0) not found for {model_name}, skipping")
            continue

        if metric == 'auc':
            disease_scores = data['disease_auc']
            disease_stds = data['disease_auc_std']
            hospital_scores = data['hospital_auc']
            hospital_stds = data['hospital_auc_std']
            baseline_disease = baseline['disease_auc']
            baseline_hospital = baseline['hospital_auc']
        else:
            disease_scores = data['disease_acc']
            disease_stds = data['disease_acc_std']
            hospital_scores = data['hospital_acc']
            hospital_stds = data['hospital_acc_std']
            baseline_disease = baseline['disease_acc']
            baseline_hospital = baseline['hospital_acc']

        ri_baseline = calculate_ri(baseline_disease, baseline_hospital, metric)

        lambda_values = data['lambda_grl']
        ri_values = []
        ri_stds = []
        delta_ri_values = []
        delta_ri_stds = []

        for i, lambda_grl in enumerate(lambda_values):
            ri, ri_std = calculate_ri_with_std(
                disease_scores[i], disease_stds[i],
                hospital_scores[i], hospital_stds[i],
                metric
            )
            ri_values.append(ri)
            ri_stds.append(ri_std)

            delta_ri = ri - ri_baseline
            delta_ri_values.append(delta_ri)
            delta_ri_stds.append(ri_std)

        all_results[model_name] = {
            'lambda_grl': lambda_values,
            'ri': ri_values,
            'ri_std': ri_stds,
            'delta_ri': delta_ri_values,
            'delta_ri_std': delta_ri_stds,
            'ri_baseline': ri_baseline,
            'disease_scores': disease_scores,
            'hospital_scores': hospital_scores,
            'baseline_disease': baseline_disease,
            'baseline_hospital': baseline_hospital
        }

        best_idx = np.argmax(delta_ri_values)
        best_lambda = lambda_values[best_idx]
        best_delta_ri = delta_ri_values[best_idx]

        print(f"  Baseline RI ({metric.upper()}): {ri_baseline:.4f}")
        print(f"  Best lambda: {best_lambda}, Delta RI: {best_delta_ri:.4f}")
        print(f"  Best RI: {ri_values[best_idx]:.4f}")

    return all_results

def save_results(all_results, output_dir="lambda_grl_analysis", metric='auc'):
    """Save results to JSON and CSV."""
    os.makedirs(output_dir, exist_ok=True)

    json_file = os.path.join(output_dir, f"robustness_index_{metric}.json")
    with open(json_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {json_file}")

    rows = []
    for model_name, results in all_results.items():
        for i, lambda_grl in enumerate(results['lambda_grl']):
            rows.append({
                'model': model_name,
                'lambda_grl': lambda_grl,
                'ri': results['ri'][i],
                'ri_std': results['ri_std'][i],
                'delta_ri': results['delta_ri'][i],
                'delta_ri_std': results['delta_ri_std'][i],
                'disease_score': results['disease_scores'][i],
                'hospital_score': results['hospital_scores'][i]
            })

    df = pd.DataFrame(rows)
    csv_file = os.path.join(output_dir, f"robustness_index_{metric}.csv")
    df.to_csv(csv_file, index=False)
    print(f"CSV saved to: {csv_file}")

    return df

def create_visualizations(all_results, output_dir="lambda_grl_analysis", metric='auc'):
    """Create RI and Delta RI plots."""
    plt.style.use('seaborn-v0_8')
    plt.rcParams.update({
        'font.size': 14,
        'axes.titlesize': 16,
        'axes.labelsize': 14,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'figure.titlesize': 18
    })

    n_models = len(all_results)
    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()

    for idx, (model_name, results) in enumerate(sorted(all_results.items())):
        ax = axes[idx]

        lambda_values = results['lambda_grl']
        ri_values = results['ri']
        ri_stds = results['ri_std']
        delta_ri_values = results['delta_ri']
        delta_ri_stds = results['delta_ri_std']

        ax.errorbar(lambda_values, ri_values, yerr=ri_stds,
                   marker='o', linewidth=2, markersize=8, capsize=4,
                   label=f'RI ({metric.upper()})', color='blue', alpha=0.7)
        ax.errorbar(lambda_values, delta_ri_values, yerr=delta_ri_stds,
                   marker='s', linewidth=2, markersize=8, capsize=4,
                   label='Delta RI', color='green', alpha=0.7)

        ax.axhline(y=results['ri_baseline'], color='red', linestyle='--',
                  linewidth=1.5, label='Baseline RI', alpha=0.5)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.3)

        ax.set_xlabel('Lambda GRL', fontsize=14)
        ax.set_ylabel(f'RI / Delta RI ({metric.upper()})', fontsize=14)
        ax.set_title(f'{model_name}', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)

        best_idx = np.argmax(delta_ri_values)
        best_lambda = lambda_values[best_idx]
        best_delta_ri = delta_ri_values[best_idx]
        ax.plot(best_lambda, delta_ri_values[best_idx], 'r*', markersize=15)
        ax.annotate(f'lambda={best_lambda}\nDelta RI={best_delta_ri:.3f}',
                   xy=(best_lambda, best_delta_ri),
                   xytext=(10, 10), textcoords='offset points',
                   fontsize=9, bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

    for idx in range(n_models, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    output_file = os.path.join(output_dir, f"robustness_index_{metric}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plots saved to: {output_file}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    for model_name, results in sorted(all_results.items()):
        ax1.errorbar(results['lambda_grl'], results['ri'], yerr=results['ri_std'],
                     marker='o', linewidth=2, markersize=6, capsize=3, label=model_name, alpha=0.7)
    ax1.set_xlabel('Lambda GRL', fontsize=14)
    ax1.set_ylabel(f'RI ({metric.upper()})', fontsize=14)
    ax1.set_title('Robustness Index (RI) Across Models', fontsize=16, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10, ncol=2)

    for model_name, results in sorted(all_results.items()):
        ax2.errorbar(results['lambda_grl'], results['delta_ri'], yerr=results['delta_ri_std'],
                     marker='s', linewidth=2, markersize=6, capsize=3, label=model_name, alpha=0.7)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.3)
    ax2.set_xlabel('Lambda GRL', fontsize=14)
    ax2.set_ylabel('Delta RI', fontsize=14)
    ax2.set_title('Delta RI (Improvement over Baseline) Across Models', fontsize=16, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10, ncol=2)

    plt.tight_layout()
    output_file = os.path.join(output_dir, f"robustness_index_summary_{metric}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Summary plot saved to: {output_file}")

def generate_summary_report(all_results, output_dir="lambda_grl_analysis", metric='auc'):
    """Write summary report."""
    report_file = os.path.join(output_dir, f"robustness_index_summary_{metric}.md")

    with open(report_file, 'w') as f:
        f.write(f"# Robustness Index (RI) Analysis Summary\n\n")
        f.write(f"Metric: {metric.upper()}\n\n")
        f.write(f"## Formula\n\n")
        f.write(f"$$\\text{{RI}} = \\mathcal{{A}}_{{\\text{{Disease}}}} - (\\mathcal{{A}}_{{\\text{{Hosp}}}} - \\mathcal{{A}}_{{\\text{{Hosp, Random}}}})$$\n\n")
        f.write(f"where $\\mathcal{{A}}_{{\\text{{Hosp, Random}}}} = 0.5$ (random baseline for multi-class AUC)\n\n")
        f.write(f"$$\\Delta\\text{{RI}} = \\text{{RI}}_{{\\text{{Adversarial}}}} - \\text{{RI}}_{{\\text{{MLP}}}}$$\n\n")
        f.write(f"## Results Summary\n\n")

        f.write("| Model | Baseline RI | Best lambda | Best Delta RI | Best RI | Disease Score | Hospital Score |\n")
        f.write("|-------|-------------|--------|----------|---------|---------------|----------------|\n")

        for model_name in sorted(all_results.keys()):
            results = all_results[model_name]
            best_idx = np.argmax(results['delta_ri'])
            best_lambda = results['lambda_grl'][best_idx]
            best_delta_ri = results['delta_ri'][best_idx]
            best_ri = results['ri'][best_idx]

            f.write(f"| {model_name} | "
                   f"{results['ri_baseline']:.4f} | "
                   f"{best_lambda} | "
                   f"{best_delta_ri:.4f} | "
                   f"{best_ri:.4f} | "
                   f"{results['disease_scores'][best_idx]:.4f} | "
                   f"{results['hospital_scores'][best_idx]:.4f} |\n")

        f.write("\n## Detailed Results by Model\n\n")

        for model_name in sorted(all_results.keys()):
            results = all_results[model_name]
            f.write(f"### {model_name}\n\n")
            f.write(f"**Baseline RI**: {results['ri_baseline']:.4f}\n\n")
            f.write(f"| lambda | RI | RI_std | Delta RI | Delta RI_std | Disease | Hospital |\n")
            f.write(f"|---|----|----|----|----|----|----|\n")

            for i, lambda_grl in enumerate(results['lambda_grl']):
                f.write(f"| {lambda_grl} | "
                       f"{results['ri'][i]:.4f} | "
                       f"{results['ri_std'][i]:.4f} | "
                       f"{results['delta_ri'][i]:.4f} | "
                       f"{results['delta_ri_std'][i]:.4f} | "
                       f"{results['disease_scores'][i]:.4f} | "
                       f"{results['hospital_scores'][i]:.4f} |\n")
            f.write("\n")

    print(f"Report saved to: {report_file}")

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Compute Robustness Index (RI) and Delta RI')
    parser.add_argument('--results_dir', type=str, default='lambda_grl_analysis',
                       help='Results directory')
    parser.add_argument('--metric', type=str, default='auc', choices=['acc', 'auc'],
                       help='Metric to use: acc or auc')

    args = parser.parse_args()

    print("="*80)
    print("Robustness Index (RI) and Delta RI")
    print("="*80)
    print(f"Metric: {args.metric.upper()}")
    print(f"Random baseline A_Hosp_Random: {A_HOSP_RANDOM}")
    print("="*80)

    all_results = process_model_results(args.results_dir, args.metric)

    if not all_results:
        print("Error: no result data found")
        return

    df = save_results(all_results, args.results_dir, args.metric)
    create_visualizations(all_results, args.results_dir, args.metric)
    generate_summary_report(all_results, args.results_dir, args.metric)

    print("\n" + "="*80)
    print("Done.")
    print("="*80)

if __name__ == "__main__":
    main()
