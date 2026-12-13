# -*- coding: UTF-8 -*-
"""
Quantitative GSU Retrieval Accuracy (NDCG@K, Paper Fig. 9a) +
Category-Position Attention Correlation Heatmap (Paper Fig. 8).
"""
import os
import sys
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from helpers.ContextSeqReader import ContextSeqReader
from models.context_seq.DARE import DARECTR
from models.context_seq.DIN import DINCTR
from utils import utils


def pos_to_bucket(rel_pos):
    # rel_pos >= 1 (1 = most recent)
    if rel_pos <= 15:
        return rel_pos - 1  # 0..14
    elif rel_pos <= 30:
        return 15
    elif rel_pos <= 60:
        return 16
    elif rel_pos <= 100:
        return 17
    else:
        return 18


def estimate_gt_mi_table(corpus, cat_feat, n_cats, max_samples=250000):
    """Estimate MI(I[hist_cat == c_h at bucket b], Y | target_cat == c_t) from train data."""
    df = corpus.data_df['train']
    if len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)

    n_buckets = 19
    # Counts per target_cat: total_n[ct], total_y1[ct]
    total_n = np.zeros(n_cats, dtype=np.float64)
    total_y1 = np.zeros((n_cats, n_buckets), dtype=np.float64)
    total_b = np.zeros((n_cats, n_buckets), dtype=np.float64)
    # Counts where (ct, b, ch) appears: c_n[ct, b, ch], c_y1[ct, b, ch]
    c_n = np.zeros((n_cats, n_buckets, n_cats), dtype=np.float64)
    c_y1 = np.zeros((n_cats, n_buckets, n_cats), dtype=np.float64)

    item_cat_arr = np.zeros(corpus.n_items + 1, dtype=np.int64)
    for iid, fd in corpus.item_features.items():
        item_cat_arr[iid] = fd[cat_feat]

    his_items_map = {uid: np.array([x[0] for x in seq], dtype=np.int64) for uid, seq in corpus.user_his.items()}

    uids = df['user_id'].to_numpy()
    iids = df['item_id'].to_numpy()
    labels = df['label'].to_numpy()
    positions = df['position'].to_numpy()

    for uid, iid, y, pos in zip(uids, iids, labels, positions):
        if pos <= 0:
            continue
        ct = item_cat_arr[iid]
        start = max(0, pos - 200)
        h_iids = his_items_map[uid][start:pos]
        h_cats = item_cat_arr[h_iids]
        L = len(h_cats)
        total_n[ct] += 1
        for idx in range(L):
            rel_p = L - idx
            b = pos_to_bucket(rel_p)
            ch = h_cats[idx]
            total_b[ct, b] += 1
            c_n[ct, b, ch] += 1
            if y == 1:
                total_y1[ct, b] += 1
                c_y1[ct, b, ch] += 1

    # Compute binary MI for each (ct, b, ch)
    mi_table = np.zeros((n_cats, n_buckets, n_cats), dtype=np.float64)
    eps = 1e-12
    for ct in range(1, n_cats):
        for b in range(n_buckets):
            N = total_b[ct, b]
            if N < 20:
                continue
            py1 = total_y1[ct, b] / N
            py0 = 1.0 - py1
            if py1 < eps or py0 < eps:
                continue
            px1 = c_n[ct, b, :] / N
            px0 = 1.0 - px1
            p11 = c_y1[ct, b, :] / N
            p10 = px1 - p11
            p01 = py1 - p11
            p00 = px0 - p01

            mi = np.zeros(n_cats, dtype=np.float64)
            for pxy, px, py in [(p11, px1, py1), (p10, px1, py0), (p01, px0, py1), (p00, px0, py0)]:
                valid = (pxy > eps) & (px > eps) & (py > eps)
                mi[valid] += pxy[valid] * np.log(pxy[valid] / (px[valid] * py) + eps)
            mi_table[ct, b, :] = np.maximum(mi, 0.0)
    return mi_table


def calc_ndcg_at_k(rel_sorted, ideal_sorted, k):
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = np.sum(rel_sorted[:k] * discounts)
    idcg = np.sum(ideal_sorted[:k] * discounts)
    return float(dcg / idcg) if idcg > 1e-12 else None


def get_din_scores(din_model, batch):
    hislens = batch['lengths']
    history_emb, current_emb, _ = din_model.get_all_embedding(batch)
    B, item_num, feats_emb = current_emb.shape
    _, max_len, his_emb = history_emb.shape
    q = current_emb.view(-1, 1, feats_emb).repeat(1, max_len, 1)
    k = history_emb.view(-1, max_len, his_emb)
    inp = torch.cat([q, k, q - k, q * k], dim=-1)
    s = din_model.att_mlp_layers(inp).squeeze(-1)  # [B, L]
    mask = torch.arange(max_len, device=s.device).unsqueeze(0) >= hislens.unsqueeze(1)
    s = s.masked_fill(mask, -1e9)
    return s


def run_retrieval_eval(dataset_name='ML_1MCTR', emb_size=16, ckpt_map=None, out_dir='../../figures'):
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data'))

    parser = argparse.ArgumentParser()
    parser = ContextSeqReader.parse_data_args(parser)
    parser = DARECTR.parse_model_args(parser)
    base_args, _ = parser.parse_known_args([
        '--dataset', dataset_name,
        '--path', data_path,
        '--emb_size', str(emb_size),
        '--history_max', '200',
        '--retrieve_k', '20',
        '--include_item_features', '1',
        '--include_situation_features', '1',
        '--loss_n', 'BCE',
    ])
    base_args.device = device
    base_args.num_neg = 0
    base_args.dropout = 0.0
    base_args.l2 = 1e-6

    corpus = ContextSeqReader(base_args)
    cat_feat = [c for c in corpus.item_feature_names if 'genre' in c or 'category' in c][0]
    n_cats = corpus.feature_max[cat_feat]

    print(f'Estimating Ground-Truth MI table on {dataset_name} ({cat_feat}, {n_cats} cats)...')
    mi_table = estimate_gt_mi_table(corpus, cat_feat, n_cats)

    # Load models
    models = {}
    for label, (mtype, cfg, ckpt) in ckpt_map.items():
        if not os.path.exists(ckpt):
            print(f'Skipping {label}: checkpoint not found ({ckpt})')
            continue
        if mtype == 'DIN':
            p_din = argparse.ArgumentParser()
            p_din = ContextSeqReader.parse_data_args(p_din)
            p_din = DINCTR.parse_model_args(p_din)
            da, _ = p_din.parse_known_args([
                '--dataset', dataset_name, '--path', data_path, '--emb_size', str(emb_size),
                '--history_max', '200', '--include_item_features', '1', '--include_situation_features', '1',
                '--att_layers', cfg.get('att_layers', '[64]'), '--dnn_layers', cfg.get('dnn_layers', '[64]'),
                '--loss_n', 'BCE'
            ])
            da.device = device
            da.num_neg = 0
            da.dropout = 0.2 if dataset_name == 'ML_1MCTR' else 0.0
            da.l2 = 1e-6
            m = DINCTR(da, corpus).to(device)
        else:
            p_d = argparse.ArgumentParser()
            p_d = ContextSeqReader.parse_data_args(p_d)
            p_d = DARECTR.parse_model_args(p_d)
            cli = [
                '--dataset', dataset_name, '--path', data_path, '--emb_size', str(emb_size),
                '--history_max', '200', '--retrieve_k', '20',
                '--include_item_features', '1', '--include_situation_features', '1', '--loss_n', 'BCE'
            ] + cfg
            da, _ = p_d.parse_known_args(cli)
            da.device = device
            da.num_neg = 0
            da.dropout = 0.2 if dataset_name == 'ML_1MCTR' else 0.0
            da.l2 = 1e-6
            m = DARECTR(da, corpus).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device))
        m.eval()
        models[label] = (mtype, m)

    ref_model = next(iter(models.values()))[1]
    ds = DARECTR.Dataset(ref_model, corpus, 'test')
    ds.model = ref_model
    ds.prepare()
    dl = DataLoader(ds, batch_size=512, shuffle=False, num_workers=0, collate_fn=ds.collate_batch)

    ks = [5, 10, 15, 20]
    ndcg_records = {label: {k: [] for k in ks} for label in models}

    # Also collect data for Fig. 8 heatmap on most frequent target category
    max_rel_pos = 10
    heat_records = {label: [] for label in models if label in ('TWIN', 'DARE', 'DARE-TI')}
    heat_gt_cats, heat_tgt_cats, heat_y = [], [], []

    n_eval = 0
    with torch.no_grad():
        for batch in dl:
            if n_eval >= 20000:
                break
            batch = utils.batch_to_gpu(batch, device)
            h_cats = batch['history_' + cat_feat].cpu().numpy()
            t_cats = batch[cat_feat].squeeze(-1).cpu().numpy()
            lens = batch['lengths'].cpu().numpy()
            ys = batch['label'].squeeze(-1).cpu().numpy()
            n_eval += len(lens)

            batch_scores = {}
            for label, (mtype, m) in models.items():
                if mtype == 'DIN':
                    s = get_din_scores(m, batch)
                else:
                    s = m(batch, return_analysis=True)['scores'].squeeze(1)
                batch_scores[label] = s.cpu().numpy()

            for i in range(len(lens)):
                L = int(lens[i])
                if L < 25:
                    continue
                ct = int(t_cats[i])
                hc = h_cats[i, :L]
                rels = np.array([mi_table[ct, pos_to_bucket(L - idx), int(hc[idx])] for idx in range(L)])
                ideal = np.sort(rels)[::-1]
                if ideal[0] <= 1e-12:
                    continue
                for label, s_mat in batch_scores.items():
                    s_vec = s_mat[i, :L]
                    order = np.argsort(-s_vec)
                    ranked_rel = rels[order]
                    for k in ks:
                        val = calc_ndcg_at_k(ranked_rel, ideal, k)
                        if val is not None:
                            ndcg_records[label][k].append(val)

                if L >= max_rel_pos:
                    idxs = [L - 1 - r for r in range(max_rel_pos)]
                    heat_gt_cats.append(h_cats[i, idxs])
                    heat_tgt_cats.append(ct)
                    heat_y.append(ys[i])
                    for label in heat_records:
                        probs = np.exp(batch_scores[label][i, :L] - np.max(batch_scores[label][i, :L]))
                        probs /= (probs.sum() + 1e-12)
                        heat_records[label].append(probs[idxs])

    print(f'\n=== Retrieval NDCG@K on {dataset_name} ===')
    for label in models:
        row_str = ', '.join(f'NDCG@{k}={np.mean(ndcg_records[label][k]):.4f}' for k in ks)
        print(f'  {label:15s}: {row_str}')

    # Plot Retrieval NDCG@K curve (Paper Fig. 9a)
    palette = {
        'DARE-TI': ('#1b7837', 'D', '-'),
        'DARE': ('#2ecc71', 'o', '-'),
        'DIN': ('#3498db', '^', '--'),
        'TWIN': ('#e74c3c', 's', '-'),
        'TWIN-4E': ('#9b59b6', 'v', '-.'),
        'TWIN w/ proj.': ('#e67e22', 'x', ':'),
    }
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    for label in models:
        vals = [float(np.mean(ndcg_records[label][k])) for k in ks]
        c, mk, ls = palette.get(label, ('#34495e', 'o', '-'))
        ax.plot(ks, vals, marker=mk, linestyle=ls, linewidth=2.1, markersize=6.5, color=c, label=label)
    ax.set_xticks(ks)
    ax.set_xlabel('Number of Retrieved Behaviors (K)')
    ax.set_ylabel('Retrieval NDCG@K')
    ax.set_title(f'Search-Stage Retrieval Quality ({dataset_name})', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(fontsize=8.5, loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    fig.tight_layout()
    ndcg_file = os.path.join(out_dir, f'retrieval_ndcg_{dataset_name}.png')
    fig.savefig(ndcg_file, dpi=240)
    plt.close(fig)
    print('Saved', ndcg_file)

    # Plot Heatmap if both TWIN and DARE are present
    if 'TWIN' in heat_records and 'DARE' in heat_records and len(heat_tgt_cats) > 0:
        heat_tgt_cats = np.array(heat_tgt_cats)
        heat_gt_cats = np.array(heat_gt_cats)
        vals, counts = np.unique(heat_tgt_cats, return_counts=True)
        target_c = int(vals[np.argmax(counts)])
        sel = heat_tgt_cats == target_c
        hc_sel = heat_gt_cats[sel]

        u_cats, c_cnt = np.unique(hc_sel, return_counts=True)
        top_cats = [int(x) for x in u_cats[np.argsort(-c_cnt)][:8]]
        if target_c not in top_cats:
            top_cats[0] = target_c
        else:
            top_cats.remove(target_c)
            top_cats = [target_c] + top_cats[:7]

        gt_mat = np.zeros((len(top_cats), max_rel_pos))
        twin_mat = np.zeros((len(top_cats), max_rel_pos))
        dare_mat = np.zeros((len(top_cats), max_rel_pos))
        t_arr = np.array(heat_records['TWIN'])[sel]
        d_arr = np.array(heat_records['DARE'])[sel]

        for r_i, c in enumerate(top_cats):
            for p_i in range(max_rel_pos):
                gt_mat[r_i, p_i] = mi_table[target_c, pos_to_bucket(p_i + 1), c]
                m_ind = hc_sel[:, p_i] == c
                if m_ind.sum() > 0:
                    twin_mat[r_i, p_i] = t_arr[m_ind, p_i].mean()
                    dare_mat[r_i, p_i] = d_arr[m_ind, p_i].mean()

        for m in (gt_mat, twin_mat, dare_mat):
            if m.max() > 0:
                m /= m.max()

        fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), sharey=True, constrained_layout=True)
        for ax, mat, ttl in zip(axes, [gt_mat, twin_mat, dare_mat],
                                [f'GT Mutual Info (Target={target_c}*)', 'TWIN Learned Attn', 'DARE Learned Attn']):
            im = ax.imshow(mat, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
            ax.set_title(ttl, fontsize=11, fontweight='bold')
            ax.set_xlabel('Target-relative Position')
            ax.set_xticks(range(max_rel_pos))
            ax.set_xticklabels(range(1, max_rel_pos + 1))
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    ax.text(j, i, f'{mat[i, j]:.2f}', ha='center', va='center',
                            color='white' if mat[i, j] > 0.55 else 'black', fontsize=7.5)
        axes[0].set_ylabel('Category ID')
        axes[0].set_yticks(range(len(top_cats)))
        axes[0].set_yticklabels([f'{c}*' if c == target_c else str(c) for c in top_cats])
        fig.colorbar(im, ax=axes, shrink=0.88, pad=0.02, label='Normalized Score')
        hm_file = os.path.join(out_dir, f'attn_heatmap_{dataset_name}.png')
        fig.savefig(hm_file, dpi=240)
        plt.close(fig)
        print('Saved', hm_file)
