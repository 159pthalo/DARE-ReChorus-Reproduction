# -*- coding: UTF-8 -*-
"""
Reproduce Paper Fig. 8: Category-wise Target-aware Correlation Heatmap
(Ground Truth Mutual Information vs TWIN vs DARE).
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from helpers.ContextSeqReader import ContextSeqReader
from models.context_seq.DARE import DARECTR
from utils import utils


def binary_mi(x, y):
    """Mutual information between binary indicator x and binary label y."""
    n = len(y)
    if n == 0:
        return 0.0
    mi = 0.0
    for xv in (0, 1):
        px = (x == xv).mean()
        if px == 0:
            continue
        for yv in (0, 1):
            py = (y == yv).mean()
            pxy = ((x == xv) & (y == yv)).mean()
            if pxy > 0 and py > 0:
                mi += pxy * np.log(pxy / (px * py) + 1e-12)
    return float(mi)


def compute_heatmaps(dataset_name='ML_1MCTR', emb_size=64, max_rel_pos=10, top_k_cats=8,
                     twin_ckpt=None, dare_ckpt=None, out_dir='../../figures'):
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
        '--history_max', '200',
        '--retrieve_k', '20',
        '--include_item_features', '1',
        '--include_situation_features', '1',
        '--loss_n', 'BCE',
    ])
    args.device = device
    args.num_neg = 0
    args.dropout = 0.0
    args.l2 = 0.0

    corpus = ContextSeqReader(args)
    # Find category feature name
    cat_feat = [c for c in corpus.item_feature_names if 'genre' in c or 'category' in c][0]

    # Pick most frequent target category in test set
    args.decouple = 0
    twin = DARECTR(args, corpus).to(device)
    if twin_ckpt and os.path.exists(twin_ckpt):
        twin.load_state_dict(torch.load(twin_ckpt, map_location=device))
    twin.eval()

    args.decouple = 1
    dare = DARECTR(args, corpus).to(device)
    if dare_ckpt and os.path.exists(dare_ckpt):
        dare.load_state_dict(torch.load(dare_ckpt, map_location=device))
    dare.eval()

    ds = DARECTR.Dataset(dare, corpus, 'test')
    ds.model = dare
    ds.prepare()
    dl = DataLoader(ds, batch_size=512, shuffle=False, num_workers=0, collate_fn=ds.collate_batch)

    all_tgt_cat, all_labels, all_hist_cat, all_lens = [], [], [], []
    twin_scores_all, dare_scores_all = [], []

    with torch.no_grad():
        for batch in dl:
            batch = utils.batch_to_gpu(batch, device)
            out_t = twin(batch, return_analysis=True)
            out_d = dare(batch, return_analysis=True)

            B, _, L = out_t['scores'].shape
            h_cat = batch['history_' + cat_feat].cpu().numpy()
            t_cat = batch[cat_feat].squeeze(-1).cpu().numpy()
            labels = batch['label'].squeeze(-1).cpu().numpy()
            lens = batch['lengths'].cpu().numpy()

            # Softmax over valid history positions for visualization
            s_t = torch.softmax(out_t['scores'].squeeze(1), dim=-1).cpu().numpy()
            s_d = torch.softmax(out_d['scores'].squeeze(1), dim=-1).cpu().numpy()

            all_tgt_cat.append(t_cat)
            all_labels.append(labels)
            all_hist_cat.append(h_cat)
            all_lens.append(lens)
            twin_scores_all.append(s_t)
            dare_scores_all.append(s_d)

    tgt_cat = np.concatenate(all_tgt_cat)
    labels = np.concatenate(all_labels)
    lens = np.concatenate(all_lens)

    # Choose most frequent target category
    vals, counts = np.unique(tgt_cat, return_counts=True)
    target_c = vals[np.argmax(counts)]
    mask_tc = tgt_cat == target_c

    # Extract last `max_rel_pos` positions for samples with target_c
    hist_cats_rel = []
    twin_rel = []
    dare_rel = []
    y_rel = []
    idx_global = 0
    for b_hc, b_st, b_sd, b_tc, b_y, b_l in zip(all_hist_cat, twin_scores_all, dare_scores_all, all_tgt_cat, all_labels, all_lens):
        for i in range(len(b_tc)):
            if b_tc[i] == target_c and b_l[i] >= max_rel_pos:
                L_i = int(b_l[i])
                # rel pos 1 = most recent (L_i - 1), rel pos 10 = L_i - 10
                idxs = [L_i - 1 - r for r in range(max_rel_pos)]
                hist_cats_rel.append(b_hc[i, idxs])
                twin_rel.append(b_st[i, idxs])
                dare_rel.append(b_sd[i, idxs])
                y_rel.append(b_y[i])

    hist_cats_rel = np.array(hist_cats_rel)  # [M, max_rel_pos]
    twin_rel = np.array(twin_rel)
    dare_rel = np.array(dare_rel)
    y_rel = np.array(y_rel)

    # Top categories appearing in these histories (ensure target_c is included)
    u_cats, c_counts = np.unique(hist_cats_rel, return_counts=True)
    top_cats = list(u_cats[np.argsort(-c_counts)][:top_k_cats])
    if target_c not in top_cats:
        top_cats[-1] = target_c

    gt_mat = np.zeros((len(top_cats), max_rel_pos))
    twin_mat = np.zeros((len(top_cats), max_rel_pos))
    dare_mat = np.zeros((len(top_cats), max_rel_pos))

    for r_idx, c in enumerate(top_cats):
        for p_idx in range(max_rel_pos):
            ind = (hist_cats_rel[:, p_idx] == c).astype(int)
            gt_mat[r_idx, p_idx] = binary_mi(ind, y_rel)
            if ind.sum() > 0:
                twin_mat[r_idx, p_idx] = twin_rel[ind == 1, p_idx].mean()
                dare_mat[r_idx, p_idx] = dare_rel[ind == 1, p_idx].mean()

    # Normalize each matrix to [0, 1] by max value for visual comparison
    for m in (gt_mat, twin_mat, dare_mat):
        mx = m.max()
        if mx > 0:
            m /= mx

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), sharey=True, constrained_layout=True)
    titles = [f'GT Mutual Info (Target Cat={target_c})', 'TWIN Attention', 'DARE Attention']
    for ax, mat, title in zip(axes, [gt_mat, twin_mat, dare_mat], titles):
        im = ax.imshow(mat, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Target-relative Position')
        ax.set_xticks(range(max_rel_pos))
        ax.set_xticklabels(range(1, max_rel_pos + 1))
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f'{mat[i, j]:.2f}', ha='center', va='center',
                        color='white' if mat[i, j] > 0.55 else 'black', fontsize=7.5)
    axes[0].set_ylabel('Top Appeared Categories')
    axes[0].set_yticks(range(len(top_cats)))
    axes[0].set_yticklabels([f'{c}*' if c == target_c else str(c) for c in top_cats])
    fig.colorbar(im, ax=axes, shrink=0.88, pad=0.02, label='Normalized Correlation')
    out_file = os.path.join(out_dir, f'attn_heatmap_{dataset_name}.png')
    fig.savefig(out_file, dpi=220)
    plt.close(fig)
    print('Saved heatmap to', out_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='ML_1MCTR')
    parser.add_argument('--emb_size', type=int, default=16)
    parser.add_argument('--twin_ckpt', default=None)
    parser.add_argument('--dare_ckpt', default=None)
    args = parser.parse_args()
    compute_heatmaps(args.dataset, emb_size=args.emb_size, twin_ckpt=args.twin_ckpt, dare_ckpt=args.dare_ckpt)
