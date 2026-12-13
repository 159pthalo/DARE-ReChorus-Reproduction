# -*- coding: UTF-8 -*-
"""
Generate publication-grade, overlap-free figures for the final DARE course report
strictly from rigorous_results.csv and clean GPU latency benchmarks.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['font.size'] = 10

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../figures'))
CSV_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../rigorous_results.csv'))
EXTRA_CSV_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../extra_baselines_results.csv'))
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)
if os.path.exists(EXTRA_CSV_PATH):
    df = pd.concat([df, pd.read_csv(EXTRA_CSV_PATH)], ignore_index=True)


def plot_main_comparison():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.7))

    # Panel A: ML_1MCTR (emb=16 3-seed mean+-std vs emb=64)
    models_ml = ['DeepFM', 'DCNv2', 'FinalMLP', 'CAN', 'DIEN', 'DIN', 'TWIN', 'DARE', 'DARE_TI']
    labels_ml = ['DeepFM', 'DCNv2', 'FinalMLP', 'CAN', 'DIEN', 'DIN', 'TWIN', 'DARE', 'DARE-TI']
    sub_ml = df[df['dataset'] == 'ML_1MCTR']
    m16_mean, m16_std, m64_val = [], [], []
    for m in models_ml:
        g16 = sub_ml[(sub_ml['suite'] == 'main16') & (sub_ml['model'] == m)]['test_AUC']
        g64 = sub_ml[(sub_ml['suite'] == 'main64') & (sub_ml['model'] == m)]['test_AUC']
        m16_mean.append(g16.mean())
        m16_std.append(g16.std(ddof=1) if len(g16) > 1 else 0.0)
        m64_val.append(g64.iloc[0])

    x = np.arange(len(models_ml))
    w = 0.36
    b1 = ax1.bar(x - w/2, m16_mean, width=w, yerr=m16_std, capsize=2.5, color='#5B84B1', edgecolor='#2c3e50', linewidth=0.7, label='emb=16 (3-seed)')
    b2 = ax1.bar(x + w/2, m64_val, width=w, color='#FC766A', edgecolor='#2c3e50', linewidth=0.7, label='emb=64 (seed=0)')
    ax1.axvline(2.5, color='#7f8c8d', linestyle='--', linewidth=1.0, alpha=0.8)
    ax1.text(1.0, 0.7975, 'Context-CTR', ha='center', va='top', fontsize=8.3, color='#555555', fontweight='bold')
    ax1.text(5.5, 0.7975, 'Sequential / Long-Sequence CTR', ha='center', va='top', fontsize=8.3, color='#555555', fontweight='bold')
    ax1.set_ylim(0.762, 0.799)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_ml, rotation=24, ha='right', fontsize=9.0)
    ax1.set_ylabel('Test AUC')
    ax1.set_title('(a) ML_1MCTR (Long Movie Sequences)', fontsize=11, fontweight='bold')
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    ax1.legend(loc='lower right', fontsize=8.4, framealpha=0.92)
    for bar, val in zip(b2, m64_val):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 0.0007, f'{val:.4f}', ha='center', va='bottom', fontsize=6.6, fontweight='bold', color='#a93226', rotation=90)

    # Panel B: MINDCTR (emb=16 3-seed/1-seed vs emb=64)
    models_md = ['DeepFM', 'DCNv2', 'FinalMLP', 'CAN', 'DIN', 'DIEN', 'TWIN', 'DARE', 'DARE_TI']
    labels_md = ['DeepFM', 'DCNv2', 'FinalMLP', 'CAN', 'DIN', 'DIEN', 'TWIN', 'DARE', 'DARE-TI']
    sub_md = df[df['dataset'] == 'MINDCTR']
    md16_mean, md16_std, md64_val = [], [], []
    for m in models_md:
        g16 = sub_md[(sub_md['suite'] == 'main16') & (sub_md['model'] == m)]['test_AUC']
        g64 = sub_md[(sub_md['suite'] == 'main64') & (sub_md['model'] == m)]['test_AUC']
        md16_mean.append(g16.mean())
        md16_std.append(g16.std(ddof=1) if len(g16) > 1 else 0.0)
        md64_val.append(g64.iloc[0] if len(g64) > 0 else np.nan)

    x2 = np.arange(len(models_md))
    b3 = ax2.bar(x2 - w/2, md16_mean, width=w, yerr=md16_std, capsize=2.5, color='#5B84B1', edgecolor='#2c3e50', linewidth=0.7, label='emb=16 (3-seed*)')
    valid_64 = [i for i, v in enumerate(md64_val) if not np.isnan(v)]
    b4 = ax2.bar([x2[i] + w/2 for i in valid_64], [md64_val[i] for i in valid_64], width=w, color='#2ECC71', edgecolor='#2c3e50', linewidth=0.7, label='emb=64 (seed=0)')
    best_eff = sub_md[(sub_md['suite'] == 'efficiency') & (sub_md['model'] == 'DARE_r64_a16')]['test_AUC'].iloc[0]
    ax2.axhline(best_eff, color='#1b7837', linestyle=':', linewidth=1.5, label=f'DARE (64/16) = {best_eff:.4f}')
    ax2.axvline(2.5, color='#7f8c8d', linestyle='--', linewidth=1.0, alpha=0.8)
    ax2.text(1.0, 0.6788, 'Context-CTR', ha='center', va='top', fontsize=8.3, color='#555555', fontweight='bold')
    ax2.text(5.5, 0.6788, 'Sequential / Long-Sequence CTR', ha='center', va='top', fontsize=8.3, color='#555555', fontweight='bold')
    ax2.set_ylim(0.635, 0.6805)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_md, rotation=24, ha='right', fontsize=9.0)
    ax2.set_ylabel('Test AUC')
    ax2.set_title('(b) MINDCTR (Real News Impressions)', fontsize=11, fontweight='bold')
    ax2.grid(axis='y', linestyle='--', alpha=0.35)
    ax2.legend(loc='lower right', fontsize=8.1, framealpha=0.92)
    for idx, (bar, val, err) in enumerate(zip(b3, md16_mean, md16_std)):
        ax2.text(bar.get_x() + bar.get_width()/2, val + err + 0.0009, f'{val:.4f}', ha='center', va='bottom', fontsize=6.5, color='#1f4e79', rotation=90, bbox=dict(facecolor='white', edgecolor='none', pad=0.5, alpha=0.82))

    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig2_main_comparison.png')
    fig.savefig(out, dpi=240)
    plt.close(fig)
    print('Saved', out)


def plot_innovation_and_decay():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2))

    # Panel A: Innovation Control & Sub-Component Ablation on ML_1MCTR (emb=16 & emb=64)
    sub_ml = df[df['dataset'] == 'ML_1MCTR']
    cats = ['TWIN\n(emb=64)', 'TWIN-TI\n(emb=64)', 'DARE\n(emb=64)', 'DARE-TI\n(emb=64)',
            'DARE\n(emb=16)', 'DARE-TI\nEmbOnly', 'DARE-TI\nDecayOnly']
    vals = [
        sub_ml[(sub_ml['suite'] == 'main64') & (sub_ml['model'] == 'TWIN')]['test_AUC'].iloc[0],
        sub_ml[(sub_ml['suite'] == 'main64') & (sub_ml['model'] == 'TWIN_TI')]['test_AUC'].iloc[0],
        sub_ml[(sub_ml['suite'] == 'main64') & (sub_ml['model'] == 'DARE')]['test_AUC'].iloc[0],
        sub_ml[(sub_ml['suite'] == 'main64') & (sub_ml['model'] == 'DARE_TI')]['test_AUC'].iloc[0],
        sub_ml[(sub_ml['suite'] == 'main16') & (sub_ml['model'] == 'DARE') & (sub_ml['seed'] == 0)]['test_AUC'].iloc[0],
        sub_ml[(sub_ml['suite'] == 'ablation') & (sub_ml['model'] == 'DARE_TI_EmbOnly')]['test_AUC'].iloc[0],
        sub_ml[(sub_ml['suite'] == 'ablation') & (sub_ml['model'] == 'DARE_TI_DecayOnly')]['test_AUC'].iloc[0],
    ]
    colors = ['#e74c3c', '#f39c12', '#2ecc71', '#1b7837', '#5dade2', '#85c1e9', '#1f618d']
    bars = ax1.bar(cats, vals, color=colors, width=0.58, edgecolor='#2c3e50', linewidth=0.7)
    ax1.axvline(3.5, color='gray', linestyle='--', linewidth=1.0)
    ax1.set_ylim(0.773, 0.796)
    ax1.set_ylabel('Test AUC (ML_1MCTR)')
    ax1.set_title('(a) Innovation Control & Component Ablation', fontsize=11, fontweight='bold')
    ax1.tick_params(axis='x', labelsize=8.2)
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.0005, f'{v:.4f}', ha='center', va='bottom', fontsize=7.8, fontweight='bold')

    # Panel B: Learned Physical Time-Decay Kernels: exp(-alpha * log(1 + dt_hours))
    # Actual learned alpha from rigorous_results.csv:
    alpha_ml = sub_ml[(sub_ml['suite'] == 'main16') & (sub_ml['model'] == 'DARE_TI')]['ti_alpha'].mean()
    sub_md = df[df['dataset'] == 'MINDCTR']
    alpha_md = sub_md[(sub_md['suite'] == 'main16') & (sub_md['model'] == 'DARE_TI')]['ti_alpha'].mean()

    dt_hours = np.logspace(-2, 2.5, 200)  # 0.6 min to ~316 hours (~13 days)
    w_ml = np.exp(-alpha_ml * np.log1p(dt_hours))
    w_md = np.exp(-alpha_md * np.log1p(dt_hours))

    ax2.plot(dt_hours, w_ml, linewidth=2.4, color='#2980b9', label=f'ML_1MCTR Movies (learned α = {alpha_ml:.2f})')
    ax2.plot(dt_hours, w_md, linewidth=2.4, color='#d35400', label=f'MINDCTR News (learned α = {alpha_md:.2f})')
    ax2.set_xscale('log')
    ax2.set_xticks([0.0167, 0.25, 1, 6, 24, 168])
    ax2.set_xticklabels(['1m', '15m', '1h', '6h', '1d', '7d'])
    ax2.set_xlabel('Elapsed Time Since Historical Behavior (Δt)')
    ax2.set_ylabel('Relative Attention Weight Factor')
    ax2.set_title('(b) Learned Physical Time-Decay Curves', fontsize=11, fontweight='bold')
    ax2.grid(True, which='both', linestyle='--', alpha=0.3)
    ax2.legend(loc='upper right', fontsize=8.8)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig3_innovation_decay.png')
    fig.savefig(out, dpi=240)
    plt.close(fig)
    print('Saved', out, f'(alpha_ml={alpha_ml:.3f}, alpha_md={alpha_md:.3f})')


def plot_efficiency_tradeoff():
    # Clean zero-spill GPU latency (ms per 1024-batch, L=200) paired with SAME-DATASET Test AUC
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2))

    # ML_1MCTR
    sub_ml = df[df['dataset'] == 'ML_1MCTR']
    dare_ml_auc = [
        sub_ml[(sub_ml['suite'] == 'main64') & (sub_ml['model'] == 'DARE')]['test_AUC'].iloc[0],
        sub_ml[(sub_ml['suite'] == 'efficiency') & (sub_ml['model'] == 'DARE_r64_a32')]['test_AUC'].iloc[0],
        sub_ml[(sub_ml['suite'] == 'efficiency') & (sub_ml['model'] == 'DARE_r64_a16')]['test_AUC'].iloc[0],
        sub_ml[(sub_ml['suite'] == 'efficiency') & (sub_ml['model'] == 'DARE_r64_a8')]['test_AUC'].iloc[0],
    ]
    dare_ml_lat = [24.250, 19.924, 17.834, 16.526]
    twin_ml_auc = [
        sub_ml[(sub_ml['suite'] == 'main64') & (sub_ml['model'] == 'TWIN')]['test_AUC'].iloc[0],
        sub_ml[(sub_ml['suite'] == 'efficiency') & (sub_ml['model'] == 'TWIN_d32')]['test_AUC'].iloc[0],
        sub_ml[(sub_ml['suite'] == 'main16') & (sub_ml['model'] == 'TWIN') & (sub_ml['seed'] == 0)]['test_AUC'].iloc[0],
        sub_ml[(sub_ml['suite'] == 'efficiency') & (sub_ml['model'] == 'TWIN_d8')]['test_AUC'].iloc[0],
    ]
    twin_ml_lat = [20.785, 11.235, 6.798, 4.221]

    # MINDCTR
    sub_md = df[df['dataset'] == 'MINDCTR']
    dare_md_auc = [
        sub_md[(sub_md['suite'] == 'main64') & (sub_md['model'] == 'DARE')]['test_AUC'].iloc[0],
        sub_md[(sub_md['suite'] == 'efficiency') & (sub_md['model'] == 'DARE_r64_a32')]['test_AUC'].iloc[0],
        sub_md[(sub_md['suite'] == 'efficiency') & (sub_md['model'] == 'DARE_r64_a16')]['test_AUC'].iloc[0],
        sub_md[(sub_md['suite'] == 'efficiency') & (sub_md['model'] == 'DARE_r64_a8')]['test_AUC'].iloc[0],
    ]
    dare_md_lat = [24.302, 19.971, 17.628, 16.632]
    twin_md_auc = [
        sub_md[(sub_md['suite'] == 'main64') & (sub_md['model'] == 'TWIN')]['test_AUC'].iloc[0],
        sub_md[(sub_md['suite'] == 'efficiency') & (sub_md['model'] == 'TWIN_d32')]['test_AUC'].iloc[0],
        sub_md[(sub_md['suite'] == 'main16') & (sub_md['model'] == 'TWIN') & (sub_md['seed'] == 0)]['test_AUC'].iloc[0],
        sub_md[(sub_md['suite'] == 'efficiency') & (sub_md['model'] == 'TWIN_d8')]['test_AUC'].iloc[0],
    ]
    twin_md_lat = [21.122, 11.210, 6.831, 4.191]

    d_labels = ['d_Att=64', '32', '16', '8']
    for ax, d_lat, d_auc, t_lat, t_auc, title in [
        (ax1, dare_ml_lat, dare_ml_auc, twin_ml_lat, twin_ml_auc, '(a) ML_1MCTR: Latency vs. Test AUC'),
        (ax2, dare_md_lat, dare_md_auc, twin_md_lat, twin_md_auc, '(b) MINDCTR: Latency vs. Test AUC'),
    ]:
        ax.plot(d_lat, d_auc, marker='o', linewidth=2.2, markersize=7, color='#2ecc71', label='DARE (d_Repr=64, varying d_Att)')
        ax.plot(t_lat, t_auc, marker='s', linewidth=2.0, markersize=6.5, linestyle='--', color='#e74c3c', label='TWIN (shared d = 64, 32, 16, 8)')
        for lx, ly, dl in zip(d_lat, d_auc, d_labels):
            ax.annotate(dl, (lx, ly), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=8, color='#1b7837', fontweight='bold')
        for lx, ly, dl in zip(t_lat, t_auc, ['64', '32', '16', '8']):
            ax.annotate(dl, (lx, ly), textcoords='offset points', xytext=(0, -13), ha='center', fontsize=8, color='#c0392b')
        ax.set_xlabel('GPU Inference Latency (ms / 1024-batch, L=200)')
        ax.set_ylabel('Test AUC (Same Dataset)')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.35)
        ax.legend(loc='upper right' if ax is ax1 else 'lower right', fontsize=8.3)

    ax1.set_ylim(0.775, 0.798)
    ax2.set_ylim(0.654, 0.672)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig5_efficiency_tradeoff.png')
    fig.savefig(out, dpi=240)
    plt.close(fig)
    print('Saved', out)


def plot_sensitivity_k():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.0))
    ks = [5, 10, 20, 50, 100]

    for ax, ds, title in [
        (ax1, 'ML_1MCTR', '(a) ML_1MCTR (L=200, Median Hist=321)'),
        (ax2, 'MINDCTR', '(b) MINDCTR (L=200, Median Hist=223)'),
    ]:
        sub = df[df['dataset'] == ds]
        t_vals, d_vals = [], []
        for k in ks:
            if k == 20:
                t_vals.append(sub[(sub['suite'] == 'main16') & (sub['model'] == 'TWIN') & (sub['seed'] == 0)]['test_AUC'].iloc[0])
                d_vals.append(sub[(sub['suite'] == 'main16') & (sub['model'] == 'DARE') & (sub['seed'] == 0)]['test_AUC'].iloc[0])
            else:
                t_vals.append(sub[(sub['suite'] == 'sens_k') & (sub['model'] == f'TWIN_k{k}')]['test_AUC'].iloc[0])
                d_vals.append(sub[(sub['suite'] == 'sens_k') & (sub['model'] == f'DARE_k{k}')]['test_AUC'].iloc[0])
        ax.plot(ks, t_vals, marker='s', linewidth=2.0, markersize=6.5, color='#e74c3c', label='TWIN (Shared)')
        ax.plot(ks, d_vals, marker='o', linewidth=2.2, markersize=6.8, color='#2ecc71', label='DARE (Decoupled)')
        ax.set_xticks(ks)
        ax.set_xlabel('Retrieve Number K (out of 200)')
        ax.set_ylabel('Test AUC')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.35)
        ax.legend(loc='lower right', fontsize=8.8)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig6_sensitivity_k.png')
    fig.savefig(out, dpi=240)
    plt.close(fig)
    print('Saved', out)


if __name__ == '__main__':
    plot_main_comparison()
    plot_innovation_and_decay()
    plot_efficiency_tradeoff()
    plot_sensitivity_k()
