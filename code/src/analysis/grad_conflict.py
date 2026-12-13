# -*- coding: UTF-8 -*-
"""
Exact row-level category embedding gradient domination & conflict analysis
matching official DARE_ref (observe_attn_repr_grad on shared TWIN trajectory).
Reproduces Paper Fig. 2 & Fig. 3.
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from helpers.ContextSeqReader import ContextSeqReader
from models.context_seq.DARE import DARECTR
from utils import utils


def sync_twin_weights(model):
    with torch.no_grad():
        for f in model.seq_features:
            model.attn_emb_dict[f].weight.copy_(model.repr_emb_dict[f].weight)
        if model.use_pos_emb:
            model.attn_pos_emb.weight.copy_(model.repr_pos_emb.weight)


def merge_twin_grads(model):
    with torch.no_grad():
        for f in model.seq_features:
            if model.attn_emb_dict[f].weight.grad is not None:
                if model.repr_emb_dict[f].weight.grad is None:
                    model.repr_emb_dict[f].weight.grad = model.attn_emb_dict[f].weight.grad.clone()
                else:
                    model.repr_emb_dict[f].weight.grad.add_(model.attn_emb_dict[f].weight.grad)
        if model.use_pos_emb and model.attn_pos_emb.weight.grad is not None:
            if model.repr_pos_emb.weight.grad is None:
                model.repr_pos_emb.weight.grad = model.attn_pos_emb.weight.grad.clone()
            else:
                model.repr_pos_emb.weight.grad.add_(model.attn_pos_emb.weight.grad)


def analyze_gradients(dataset_name='ML_1MCTR', emb_size=16, batch_size=2048,
                      warmup_steps=50, measure_steps=200, out_dir='../../figures'):
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data'))

    parser = argparse.ArgumentParser()
    parser = ContextSeqReader.parse_data_args(parser)
    parser = DARECTR.parse_model_args(parser)
    args, _ = parser.parse_known_args([
        '--dataset', dataset_name,
        '--path', data_path,
        '--emb_size', str(emb_size),
        '--decouple', '1',  # Separate tables synchronized at each step = exact TWIN grad observer
        '--use_tr', '1',
        '--use_pos_emb', '1',
        '--use_aux_loss', '1',
        '--history_max', '200',
        '--retrieve_k', '20',
        '--include_item_features', '1',
        '--include_situation_features', '1',
        '--loss_n', 'BCE',
    ])
    args.device = device
    args.num_neg = 0
    args.dropout = 0.0
    args.l2 = 1e-6

    torch.manual_seed(0)
    np.random.seed(0)
    corpus = ContextSeqReader(args)
    cat_feat = [c for c in corpus.item_feature_names if 'genre' in c or 'category' in c][0]

    model = DARECTR(args, corpus).to(device)
    sync_twin_weights(model)

    ds = DARECTR.Dataset(model, corpus, 'train')
    ds.model = model
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=ds.collate_batch)

    # Optimize only repr & other params; attn params are synced from repr before every step
    attn_param_ids = {id(p) for p in model.attn_emb_dict.parameters()}
    if model.use_pos_emb:
        attn_param_ids.add(id(model.attn_pos_emb.weight))
    opt_params = [p for p in model.parameters() if id(p) not in attn_param_ids]
    optimizer = torch.optim.Adam(opt_params, lr=2e-3, weight_decay=1e-6)

    step_attn_norms, step_repr_norms, all_cos = [], [], []
    step = 0
    model.train()
    while step < warmup_steps + measure_steps:
        for batch in dl:
            if step >= warmup_steps + measure_steps:
                break
            sync_twin_weights(model)
            optimizer.zero_grad()
            for p in model.attn_emb_dict.parameters():
                if p.grad is not None:
                    p.grad.zero_()
            if model.use_pos_emb and model.attn_pos_emb.weight.grad is not None:
                model.attn_pos_emb.weight.grad.zero_()

            batch = utils.batch_to_gpu(batch, device)
            out = model(batch)
            loss = model.loss(out)
            loss.backward()

            if step >= warmup_steps:
                g_att = model.attn_emb_dict[cat_feat].weight.grad[1:]  # skip padding_idx=0
                g_rep = model.repr_emb_dict[cat_feat].weight.grad[1:]
                n_att = g_att.norm(dim=-1)
                n_rep = g_rep.norm(dim=-1)
                active = (n_att > 1e-10) & (n_rep > 1e-10)
                if active.any():
                    step_attn_norms.append(n_att[active].mean().item())
                    step_repr_norms.append(n_rep[active].mean().item())
                    cos = F.cosine_similarity(g_att[active], g_rep[active], dim=-1)
                    all_cos.extend(cos.detach().cpu().tolist())

            merge_twin_grads(model)
            optimizer.step()
            step += 1

    mean_att = float(np.mean(step_attn_norms))
    mean_rep = float(np.mean(step_repr_norms))
    ratio = mean_rep / max(mean_att, 1e-12)
    cos_arr = np.array(all_cos)
    neg_pct = float((cos_arr < 0).mean() * 100.0)
    pos_pct = 100.0 - neg_pct

    print(f'[{dataset_name} | {cat_feat}] Mean row ||g_attn|| = {mean_att:.6e}, Mean row ||g_repr|| = {mean_rep:.6e}, Domination Ratio = {ratio:.2f}x')
    print(f'[{dataset_name} | {cat_feat}] Conflicting (cos < 0): {neg_pct:.2f}%, Consistent (cos >= 0): {pos_pct:.2f}% (N={len(cos_arr)} row-steps)')

    # Combined 2-panel Figure (Fig 2 + Fig 3 side-by-side to save figure quota & look publication-grade!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={'width_ratios': [1.0, 1.45]})

    vals = [mean_att, mean_rep]
    bars = ax1.bar(['Attention\nModule', 'Representation\nModule'], vals, color=['#4C72B0', '#DD8452'], width=0.48, edgecolor='#2c3e50', linewidth=0.8)
    if ratio > 25:
        ax1.set_yscale('log')
        ax1.set_ylim(min(vals) * 0.25, max(vals) * 4.5)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v * 1.25, f'{v:.2e}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax1.set_ylabel('Avg. Row Gradient L2 Norm (log)')
    else:
        ax1.set_ylim(0, max(vals) * 1.25)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.03, f'{v:.2e}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax1.set_ylabel('Avg. Row Gradient L2 Norm')
    ax1.set_title(f'(a) Gradient Domination ({ratio:.1f}x)', fontsize=11, fontweight='bold')
    ax1.grid(axis='y', linestyle='--', alpha=0.35)

    bins = np.linspace(-1.0, 1.0, 31)
    neg_v = cos_arr[cos_arr < 0]
    pos_v = cos_arr[cos_arr >= 0]
    ax2.axvspan(-1.0, 0.0, color='#e74c3c', alpha=0.07)
    ax2.axvspan(0.0, 1.0, color='#2ecc71', alpha=0.07)
    ax2.hist(neg_v, bins=bins, weights=np.ones_like(neg_v) / len(cos_arr) * 100, color='#DD8452', edgecolor='white', linewidth=0.5, label=f'Conflicting ({neg_pct:.1f}%)')
    ax2.hist(pos_v, bins=bins, weights=np.ones_like(pos_v) / len(cos_arr) * 100, color='#4C72B0', edgecolor='white', linewidth=0.5, label=f'Consistent ({pos_pct:.1f}%)')
    ax2.axvline(0, color='#c0392b', linestyle='--', linewidth=1.3)
    ax2.set_xlim(-1.0, 1.0)
    ax2.set_xlabel('Cosine Similarity of Row Gradients')
    ax2.set_ylabel('Proportion (%)')
    ax2.set_title(f'(b) Gradient Direction Conflict ({dataset_name})', fontsize=11, fontweight='bold')
    ax2.grid(axis='y', linestyle='--', alpha=0.35)
    ax2.legend(loc='upper right', fontsize=9)

    fig.tight_layout()
    out_file = os.path.join(out_dir, f'grad_analysis_{dataset_name}.png')
    fig.savefig(out_file, dpi=240)
    plt.close(fig)
    print('Saved', out_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='ML_1MCTR')
    parser.add_argument('--emb_size', type=int, default=16)
    a = parser.parse_args()
    analyze_gradients(a.dataset, emb_size=a.emb_size)
