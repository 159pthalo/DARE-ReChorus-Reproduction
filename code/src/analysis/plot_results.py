# -*- coding: UTF-8 -*-
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../figures'))
os.makedirs(out_dir, exist_ok=True)

# 1. GroceryCTR Ablation & Model Comparison Bar Chart
models = ['TWIN\nw/o TR', 'DARE\nw/o TR', 'DIEN', 'DIN', 'TWIN\nw/ proj.', 'TWIN', 'TWIN-4E', 'DARE', 'DARE\nTimeAware']
aucs = [0.7005, 0.7035, 0.7018, 0.7047, 0.7105, 0.7113, 0.7121, 0.7241, 0.7460]
colors = ['#95a5a6', '#7f8c8d', '#5dade2', '#3498db', '#e67e22', '#e74c3c', '#c0392b', '#2ecc71', '#27ae60']

fig, ax = plt.subplots(figsize=(9.5, 4.2))
bars = ax.bar(models, aucs, color=colors, width=0.6)
ax.set_ylim(0.69, 0.755)
ax.set_ylabel('Test AUC')
ax.set_title('Model & Ablation Comparison on GroceryCTR (emb_size=16)')
ax.grid(axis='y', linestyle='--', alpha=0.4)
for b, v in zip(bars, aucs):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.0012, f'{v:.4f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'grocery_ablation.png'), dpi=200)
plt.close(fig)

# 2. Efficiency: d_Att reduction vs Latency & AUC
dims = ['100%\n(d_Att=d)', '50%\n(d_Att=d/2)', '25%\n(d_Att=d/4)']
latencies = [586.16, 425.46, 377.35]  # ML_1MCTR (d_Repr=64, 6 batches)
g_aucs = [0.7241, 0.7188, 0.7191]     # GroceryCTR (d_Repr=16)

fig, ax1 = plt.subplots(figsize=(5.8, 4.0))
x = np.arange(len(dims))
w = 0.35
b1 = ax1.bar(x - w/2, latencies, width=w, color='#4C72B0', label='Inference Latency (ms)')
ax1.set_ylabel('Latency (ms / 6 batches)', color='#4C72B0')
ax1.tick_params(axis='y', labelcolor='#4C72B0')
ax1.set_xticks(x)
ax1.set_xticklabels(dims)
ax1.set_ylim(0, 700)
for b, v in zip(b1, latencies):
    ax1.text(b.get_x() + b.get_width()/2, v + 12, f'{v:.1f}', ha='center', va='bottom', fontsize=8.5, color='#4C72B0')

ax2 = ax1.twinx()
l2 = ax2.plot(x + w/2, g_aucs, color='#DD8452', marker='o', linewidth=2.2, markersize=7, label='GroceryCTR AUC')
ax2.set_ylabel('Test AUC (GroceryCTR)', color='#DD8452')
ax2.tick_params(axis='y', labelcolor='#DD8452')
ax2.set_ylim(0.705, 0.735)
for xi, v in zip(x + w/2, g_aucs):
    ax2.text(xi, v + 0.0015, f'{v:.4f}', ha='center', va='bottom', fontsize=8.5, color='#DD8452', fontweight='bold')

ax1.set_title('Efficiency vs. AUC when Reducing d_Att')
h1, lab1 = ax1.get_legend_handles_labels()
h2, lab2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, lab1 + lab2, loc='upper right', fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'efficiency_curve.png'), dpi=220)
plt.close(fig)

# 3. Sensitivity to Retrieve Number K on GroceryCTR (emb_size=16)
ks = [1, 5, 10, 20, 50]
twin_k = [0.7033, 0.7109, 0.7104, 0.7113, 0.7195]
dare_k = [0.7015, 0.7194, 0.7213, 0.7241, 0.7257]

fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.plot(ks, twin_k, marker='s', linewidth=2.0, markersize=6.5, color='#e74c3c', label='TWIN (Shared)')
ax.plot(ks, dare_k, marker='o', linewidth=2.2, markersize=7.0, color='#2ecc71', label='DARE (Decoupled)')
for k_val, t_val, d_val in zip(ks, twin_k, dare_k):
    if d_val >= t_val:
        ax.text(k_val, d_val + 0.0012, f'{d_val:.4f}', ha='center', va='bottom', fontsize=8, color='#27ae60', fontweight='bold')
        ax.text(k_val, t_val - 0.0018, f'{t_val:.4f}', ha='center', va='top', fontsize=8, color='#c0392b')
    else:
        ax.text(k_val + 0.8, t_val + 0.0008, f'{t_val:.4f}', ha='left', va='bottom', fontsize=8, color='#c0392b')
        ax.text(k_val + 0.8, d_val - 0.0012, f'{d_val:.4f}', ha='left', va='top', fontsize=8, color='#27ae60', fontweight='bold')
ax.set_xlabel('Retrieve Number K')
ax.set_ylabel('Test AUC')
ax.set_title('Sensitivity to Retrieve Number K (GroceryCTR)')
ax.set_xticks(ks)
ax.set_ylim(0.696, 0.731)
ax.grid(True, linestyle='--', alpha=0.35)
ax.legend(loc='lower right', fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'sensitivity_k.png'), dpi=220)
plt.close(fig)
print('Saved grocery_ablation.png, efficiency_curve.png, and sensitivity_k.png to', out_dir)
