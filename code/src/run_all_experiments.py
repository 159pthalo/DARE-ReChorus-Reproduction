# -*- coding: UTF-8 -*-
"""
Batch experiment runner for DARE reproduction in ReChorus.
Runs main comparison, ablations, efficiency, and sensitivity experiments,
parses AUC / LOG_LOSS from ReChorus output, and saves a summary CSV.
"""
import os
import re
import sys
import csv
import time
import subprocess
import argparse


SRC_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SRC_DIR, '..', 'data'))
RESULTS_CSV = os.path.abspath(os.path.join(SRC_DIR, '..', 'experiment_results.csv'))


def run_single(cmd_args, tag=''):
    cmd = [sys.executable, 'main.py'] + cmd_args
    print(f'\n>>> [{tag}] Running: {" ".join(cmd)}')
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=SRC_DIR, capture_output=True, text=True, encoding='utf-8', errors='replace')
    elapsed = time.time() - t0
    out = proc.stdout + '\n' + proc.stderr

    # Parse Test After Training: (AUC:0.xxxx,LOG_LOSS:0.xxxx)
    m = re.search(r'Test After Training:\s*\(([^)]+)\)', out)
    metrics = {}
    if m:
        for kv in m.group(1).split(','):
            if ':' in kv:
                k, v = kv.split(':', 1)
                metrics[k.strip().split('@')[0]] = float(v.strip())
    else:
        print(f'!!! [{tag}] Failed or no test metric found (rc={proc.returncode}). Last 15 lines:')
        print('\n'.join(out.splitlines()[-15:]))
    print(f'<<< [{tag}] Done in {elapsed:.1f}s -> {metrics}')
    return metrics, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', type=str, default='quick',
                        choices=['quick', 'main', 'ablation', 'efficiency', 'sensitivity', 'all'])
    parser.add_argument('--seeds', type=str, default='0,1,2')
    parser.add_argument('--epochs', type=int, default=5)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(',')]
    common = [
        '--path', DATA_DIR,
        '--num_neg', '0',
        '--batch_size', '2048',
        '--eval_batch_size', '2048',
        '--metric', 'AUC,LOG_LOSS',
        '--include_item_features', '1',
        '--include_situation_features', '1',
        '--model_mode', 'CTR',
        '--loss_n', 'BCE',
        '--num_workers', '0',
        '--epoch', str(args.epochs),
        '--early_stop', '3',
    ]

    jobs = []

    if args.suite in ('quick',):
        # Fast sanity check on ML_1MCTR
        for model_tag, extra in [
            ('DIN', ['--model_name', 'DIN', '--emb_size', '16', '--history_max', '200', '--lr', '1e-3', '--l2', '1e-6']),
            ('TWIN', ['--model_name', 'DARE', '--emb_size', '16', '--decouple', '0', '--use_tr', '1', '--history_max', '200', '--retrieve_k', '20', '--lr', '5e-3', '--l2', '1e-6']),
            ('DARE', ['--model_name', 'DARE', '--emb_size', '16', '--decouple', '1', '--use_tr', '1', '--history_max', '200', '--retrieve_k', '20', '--lr', '5e-3', '--l2', '1e-6']),
            ('DARE_Time', ['--model_name', 'DARE', '--emb_size', '16', '--decouple', '1', '--use_tr', '1', '--time_aware_att', '1', '--history_max', '200', '--retrieve_k', '20', '--lr', '5e-3', '--l2', '1e-6']),
        ]:
            jobs.append(('quick', 'ML_1MCTR', 16, model_tag, 0, extra + ['--dataset', 'ML_1MCTR', '--random_seed', '0']))

    if args.suite in ('main', 'all'):
        for ds, hmax in [('ML_1MCTR', '200'), ('GroceryCTR', '50')]:
            for emb in (16, 64):
                for seed in seeds:
                    s_str = str(seed)
                    jobs.append(('main', ds, emb, 'DIN', seed, [
                        '--model_name', 'DIN', '--dataset', ds, '--emb_size', str(emb),
                        '--history_max', hmax, '--lr', '1e-3', '--l2', '1e-5', '--dropout', '0.2', '--random_seed', s_str
                    ]))
                    jobs.append(('main', ds, emb, 'DIEN', seed, [
                        '--model_name', 'DIEN', '--dataset', ds, '--emb_size', str(emb),
                        '--history_max', hmax, '--lr', '1e-3', '--l2', '1e-6', '--dropout', '0.2', '--random_seed', s_str
                    ]))
                    jobs.append(('main', ds, emb, 'ETA', seed, [
                        '--model_name', 'ETA', '--dataset', ds, '--emb_size', str(emb),
                        '--history_max', hmax, '--lr', '1e-3', '--l2', '1e-6', '--random_seed', s_str
                    ]))
                    jobs.append(('main', ds, emb, 'TWIN', seed, [
                        '--model_name', 'DARE', '--dataset', ds, '--emb_size', str(emb),
                        '--decouple', '0', '--use_tr', '1', '--history_max', hmax,
                        '--retrieve_k', '20', '--lr', '5e-3', '--l2', '1e-6', '--random_seed', s_str
                    ]))
                    jobs.append(('main', ds, emb, 'DARE', seed, [
                        '--model_name', 'DARE', '--dataset', ds, '--emb_size', str(emb),
                        '--decouple', '1', '--use_tr', '1', '--history_max', hmax,
                        '--retrieve_k', '20', '--lr', '5e-3', '--l2', '1e-6', '--random_seed', s_str
                    ]))
                    jobs.append(('main', ds, emb, 'DARE_TimeAware', seed, [
                        '--model_name', 'DARE', '--dataset', ds, '--emb_size', str(emb),
                        '--decouple', '1', '--use_tr', '1', '--time_aware_att', '1', '--history_max', hmax,
                        '--retrieve_k', '20', '--lr', '5e-3', '--l2', '1e-6', '--random_seed', s_str
                    ]))

    if args.suite in ('ablation', 'all'):
        for ds, hmax in [('ML_1MCTR', '200'), ('GroceryCTR', '50')]:
            for seed in seeds:
                s_str = str(seed)
                variants = [
                    ('TWIN_wo_TR', ['--decouple', '0', '--use_tr', '0', '--proj', '0', '--four_emb', '0']),
                    ('TWIN_proj', ['--decouple', '0', '--use_tr', '1', '--proj', '1', '--four_emb', '0']),
                    ('TWIN_4E', ['--decouple', '1', '--use_tr', '1', '--proj', '0', '--four_emb', '1']),
                    ('DARE_wo_TR', ['--decouple', '1', '--use_tr', '0', '--proj', '0', '--four_emb', '0']),
                ]
                for vname, vflags in variants:
                    jobs.append(('ablation', ds, 64, vname, seed, [
                        '--model_name', 'DARE', '--dataset', ds, '--emb_size', '64',
                        '--history_max', hmax, '--retrieve_k', '20', '--lr', '5e-3', '--l2', '1e-6',
                        '--random_seed', s_str
                    ] + vflags))

    if args.suite in ('efficiency', 'all'):
        for d_att in (64, 32, 16):
            for seed in seeds:
                jobs.append(('efficiency', 'ML_1MCTR', 64, f'DARE_att{d_att}', seed, [
                    '--model_name', 'DARE', '--dataset', 'ML_1MCTR', '--emb_size', '64',
                    '--attn_emb_size', str(d_att), '--decouple', '1', '--use_tr', '1',
                    '--history_max', '200', '--retrieve_k', '20', '--lr', '5e-3', '--l2', '1e-6',
                    '--random_seed', str(seed)
                ]))

    if args.suite in ('sensitivity', 'all'):
        for k in (1, 5, 10, 20, 50):
            for dec, mname in [(0, 'TWIN'), (1, 'DARE')]:
                jobs.append(('sensitivity_k', 'ML_1MCTR', 64, f'{mname}_k{k}', 0, [
                    '--model_name', 'DARE', '--dataset', 'ML_1MCTR', '--emb_size', '64',
                    '--decouple', str(dec), '--use_tr', '1', '--history_max', '200',
                    '--retrieve_k', str(k), '--lr', '5e-3', '--l2', '1e-6', '--random_seed', '0'
                ]))
        for hmax in (20, 50, 100, 200):
            for dec, mname in [(0, 'TWIN'), (1, 'DARE')]:
                jobs.append(('sensitivity_len', 'ML_1MCTR', 64, f'{mname}_len{hmax}', 0, [
                    '--model_name', 'DARE', '--dataset', 'ML_1MCTR', '--emb_size', '64',
                    '--decouple', str(dec), '--use_tr', '1', '--history_max', str(hmax),
                    '--retrieve_k', '20', '--lr', '5e-3', '--l2', '1e-6', '--random_seed', '0'
                ]))

    file_exists = os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['suite', 'dataset', 'emb_size', 'model', 'seed', 'AUC', 'LOG_LOSS', 'elapsed_s'])
        for suite, ds, emb, model_tag, seed, extra in jobs:
            metrics, elapsed = run_single(common + extra, tag=f'{suite}/{ds}/{model_tag}/s{seed}')
            writer.writerow([
                suite, ds, emb, model_tag, seed,
                metrics.get('AUC', ''), metrics.get('LOG_LOSS', ''), f'{elapsed:.1f}'
            ])
            f.flush()

    print(f'\nAll done! Results saved to {RESULTS_CSV}')


if __name__ == '__main__':
    main()
