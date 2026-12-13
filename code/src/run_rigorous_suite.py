# -*- coding: UTF-8 -*-
"""
In-memory GPU benchmark runner for rigorous DARE reproduction in ReChorus 2.0.
Loads each official dataset (ML_1MCTR, MINDCTR) once into RAM, runs all peer baselines,
multi-seed comparisons, controlled ablations, efficiency (latency + AUC on same dataset),
and K-sensitivity experiments on GPU, saving checkpoints and exact metrics to CSV.
"""
import os
import gc
import csv
import sys
import time
import pickle
import logging
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from helpers.ContextSeqReader import ContextSeqReader
from helpers.CTRRunner import CTRRunner
from models.context_seq.DIN import DINCTR
from models.context_seq.DIEN import DIENCTR
from models.context_seq.CAN import CANCTR
from models.context_seq.DARE import DARECTR
from main import parse_global_args
from utils import utils


SRC_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SRC_DIR, '..', 'data'))
CKPT_DIR = os.path.abspath(os.path.join(SRC_DIR, '..', 'model', 'rigorous'))
OUT_CSV = os.path.abspath(os.path.join(SRC_DIR, '..', 'rigorous_results.csv'))
os.makedirs(CKPT_DIR, exist_ok=True)

MODEL_CLASSES = {
    'DIN': DINCTR,
    'DIEN': DIENCTR,
    'CAN': CANCTR,
    'DARE': DARECTR,
}


def load_corpus_cached(dataset_name):
    pkl_path = os.path.join(DATA_DIR, dataset_name, 'ContextSeqReader_context101.pkl')
    if os.path.exists(pkl_path):
        print(f'[Corpus] Loading cached {pkl_path} ...', flush=True)
        with open(pkl_path, 'rb') as f:
            corpus = pickle.load(f)
    else:
        p = argparse.ArgumentParser()
        p = ContextSeqReader.parse_data_args(p)
        a, _ = p.parse_known_args(['--dataset', dataset_name, '--path', DATA_DIR])
        a.include_item_features = 1
        a.include_situation_features = 1
        a.include_user_features = 0
        print(f'[Corpus] Building {dataset_name} from CSVs ...', flush=True)
        corpus = ContextSeqReader(a)
        with open(pkl_path, 'wb') as f:
            pickle.dump(corpus, f)
    return corpus


def measure_gpu_latency_ms(model, test_dataset, device, batch_size=2048, n_batches=15):
    model.eval()
    dl = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=test_dataset.collate_batch)
    batches = []
    for i, b in enumerate(dl):
        batches.append(utils.batch_to_gpu(b, device))
        if i + 1 >= n_batches:
            break
    if not batches:
        return 0.0
    with torch.no_grad():
        for _ in range(3):
            model(batches[0])
    torch.cuda.synchronize()
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    reps = 8
    starter.record()
    with torch.no_grad():
        for _ in range(reps):
            for b in batches:
                model(b)
    ender.record()
    torch.cuda.synchronize()
    total_ms = starter.elapsed_time(ender)
    return total_ms / (reps * len(batches))  # ms per 2048-sample batch


def run_job(corpus, dataset_name, suite, tag, emb_size, seed, model_key, extra_cli, epochs=8, early_stop=2):
    utils.init_seed(seed)
    cls = MODEL_CLASSES[model_key]
    parser = argparse.ArgumentParser()
    parser = parse_global_args(parser)
    parser = ContextSeqReader.parse_data_args(parser)
    parser = CTRRunner.parse_runner_args(parser)
    parser = cls.parse_model_args(parser)

    base_cli = [
        '--dataset', dataset_name,
        '--path', DATA_DIR,
        '--num_neg', '0',
        '--batch_size', '2048',
        '--eval_batch_size', '4096',
        '--metric', 'AUC,LOG_LOSS',
        '--main_metric', 'AUC',
        '--epoch', str(epochs),
        '--early_stop', str(early_stop),
        '--num_workers', '0',
        '--gpu', '0',
        '--random_seed', str(seed),
        '--loss_n', 'BCE',
        '--emb_size', str(emb_size),
    ]
    args, _ = parser.parse_known_args(base_cli + extra_cli)
    args.include_item_features = 1
    args.include_situation_features = 1
    args.include_user_features = 0
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_path = os.path.join(CKPT_DIR, f'{dataset_name}__{suite}__{tag}__emb{emb_size}__s{seed}.pt')
    args.model_path = ckpt_path
    args.log_file = os.path.join(CKPT_DIR, 'runner.log')

    model = cls(args, corpus).to(args.device)
    data_dict = {}
    for phase in ['train', 'dev', 'test']:
        data_dict[phase] = cls.Dataset(model, corpus, phase)
        data_dict[phase].prepare()

    runner = CTRRunner(args)
    t0 = time.time()
    runner.train(data_dict)
    train_s = time.time() - t0

    # Reload best dev checkpoint (already done inside runner.train, verify)
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=args.device))

    dev_res = runner.evaluate(data_dict['dev'], runner.topk, runner.metrics)
    test_res = runner.evaluate(data_dict['test'], runner.topk, runner.metrics)
    lat_ms = measure_gpu_latency_ms(model, data_dict['test'], args.device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    alpha_val = float(torch.nn.functional.softplus(model.ti_decay_alpha).item()) if hasattr(model, 'ti_decay_alpha') else -1.0

    del model, data_dict, runner
    gc.collect()
    torch.cuda.empty_cache()

    return {
        'suite': suite,
        'dataset': dataset_name,
        'emb_size': emb_size,
        'model': tag,
        'seed': seed,
        'dev_AUC': round(dev_res['AUC'], 5),
        'dev_LOG_LOSS': round(dev_res['LOG_LOSS'], 5),
        'test_AUC': round(test_res['AUC'], 5),
        'test_LOG_LOSS': round(test_res['LOG_LOSS'], 5),
        'train_s': round(train_s, 2),
        'infer_ms_per_batch': round(lat_ms, 3),
        'n_params': n_params,
        'ti_alpha': round(alpha_val, 5) if alpha_val >= 0 else '',
        'ckpt': ckpt_path,
    }


def build_jobs_for_dataset(ds):
    is_ml = (ds == 'ML_1MCTR')
    dare_reg = ['--lr', '1e-3', '--l2', '1e-4', '--dropout', '0.2'] if is_ml else ['--lr', '1e-3', '--l2', '1e-6', '--dropout', '0.0']
    din_cfg = (['--history_max', '20', '--lr', '1e-3', '--l2', '1e-4', '--dnn_layers', '[256,64]', '--att_layers', '[64]', '--dropout', '0.2']
               if is_ml else
               ['--history_max', '40', '--lr', '1e-3', '--l2', '1e-6', '--dnn_layers', '[64]', '--att_layers', '[64,64]', '--dropout', '0.0'])
    din200_cfg = (['--history_max', '200', '--lr', '1e-3', '--l2', '1e-4', '--dnn_layers', '[256,64]', '--att_layers', '[64]', '--dropout', '0.2']
                  if is_ml else
                  ['--history_max', '200', '--lr', '1e-3', '--l2', '1e-6', '--dnn_layers', '[64]', '--att_layers', '[64,64]', '--dropout', '0.0'])
    dien_cfg = (['--history_max', '20', '--lr', '1e-3', '--l2', '1e-5', '--alpha_aux', '0.5', '--aux_hidden_layers', '[64,64]', '--fcn_hidden_layers', '[256,64]', '--evolving_gru_type', 'AIGRU', '--dropout', '0.2']
                if is_ml else
                ['--history_max', '30', '--lr', '1e-3', '--l2', '1e-6', '--alpha_aux', '0.1', '--aux_hidden_layers', '[64]', '--fcn_hidden_layers', '[64]', '--evolving_gru_type', 'AIGRU', '--dropout', '0.0'])
    can_cfg = (['--history_max', '30', '--lr', '1e-3', '--l2', '1e-4', '--co_action_layers', '[4,4]', '--orders', '1', '--induce_vec_size', '512', '--alpha_aux', '0.1', '--aux_hidden_layers', '[64,64]', '--fcn_hidden_layers', '[256,64]', '--evolving_gru_type', 'AIGRU', '--dropout', '0.2']
               if is_ml else
               ['--history_max', '20', '--lr', '1e-3', '--l2', '1e-6', '--co_action_layers', '[4,4]', '--orders', '1', '--induce_vec_size', '512', '--alpha_aux', '0.1', '--aux_hidden_layers', '[64]', '--fcn_hidden_layers', '[64]', '--evolving_gru_type', 'AGRU', '--dropout', '0.0'])

    jobs = []
    # 1. Multi-seed main comparison (emb_size=16, seeds 0, 1, 2)
    for seed in (0, 1, 2):
        jobs.append(('main16', 'DIN', 16, seed, 'DIN', din_cfg))
        if is_ml or seed == 0:
            jobs.append(('main16', 'DIN_200', 16, seed, 'DIN', din200_cfg))
            jobs.append(('main16', 'DIEN', 16, seed, 'DIEN', dien_cfg))
            jobs.append(('main16', 'CAN', 16, seed, 'CAN', can_cfg))
        jobs.append(('main16', 'TWIN', 16, seed, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '0', '--time_interval_mode', '0'] + dare_reg))
        jobs.append(('main16', 'TWIN_TI', 16, seed, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '0', '--time_interval_mode', '1'] + dare_reg))
        jobs.append(('main16', 'DARE', 16, seed, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '1', '--time_interval_mode', '0'] + dare_reg))
        jobs.append(('main16', 'DARE_TI', 16, seed, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '1', '--time_interval_mode', '1'] + dare_reg))

    # 2. emb_size=64 main comparison (seed 0)
    jobs.append(('main64', 'DIN', 64, 0, 'DIN', din_cfg))
    if is_ml:
        jobs.append(('main64', 'DIEN', 64, 0, 'DIEN', dien_cfg))
        jobs.append(('main64', 'CAN', 64, 0, 'CAN', can_cfg))
    jobs.append(('main64', 'TWIN', 64, 0, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '0', '--time_interval_mode', '0'] + dare_reg))
    jobs.append(('main64', 'TWIN_TI', 64, 0, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '0', '--time_interval_mode', '1'] + dare_reg))
    jobs.append(('main64', 'DARE', 64, 0, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '1', '--time_interval_mode', '0'] + dare_reg))
    jobs.append(('main64', 'DARE_TI', 64, 0, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '1', '--time_interval_mode', '1'] + dare_reg))

    # 3. Ablation + Innovation sub-ablations (emb_size=16, seed=0)
    jobs.append(('ablation', 'TWIN_wo_TR', 16, 0, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '0', '--use_tr', '0'] + dare_reg))
    jobs.append(('ablation', 'DARE_wo_TR', 16, 0, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '1', '--use_tr', '0'] + dare_reg))
    jobs.append(('ablation', 'TWIN_proj', 16, 0, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '0', '--proj', '1'] + dare_reg))
    jobs.append(('ablation', 'TWIN_4E', 16, 0, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '1', '--four_emb', '1'] + dare_reg))
    jobs.append(('ablation', 'DARE_wo_Aux', 16, 0, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '1', '--use_aux_loss', '0'] + dare_reg))
    jobs.append(('ablation', 'DARE_TI_EmbOnly', 16, 0, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '1', '--time_interval_mode', '2'] + dare_reg))
    jobs.append(('ablation', 'DARE_TI_DecayOnly', 16, 0, 'DARE', ['--history_max', '200', '--retrieve_k', '20', '--decouple', '1', '--time_interval_mode', '3'] + dare_reg))

    # 4. Efficiency (d_Repr=64, d_Att in {64, 32, 16, 8} vs TWIN at d in {32, 8}; d=64 and d=16 already in main64/main16)
    for d_att in (32, 16, 8):
        jobs.append(('efficiency', f'DARE_r64_a{d_att}', 64, 0, 'DARE',
                     ['--history_max', '200', '--retrieve_k', '20', '--decouple', '1', '--attn_emb_size', str(d_att)] + dare_reg))
    for d_sh in (32, 8):
        jobs.append(('efficiency', f'TWIN_d{d_sh}', d_sh, 0, 'DARE',
                     ['--history_max', '200', '--retrieve_k', '20', '--decouple', '0'] + dare_reg))

    # 5. Sensitivity to Retrieve K in {5, 10, 50, 100} (K=20 already in main16)
    for k in (5, 10, 50, 100):
        jobs.append(('sens_k', f'TWIN_k{k}', 16, 0, 'DARE', ['--history_max', '200', '--retrieve_k', str(k), '--decouple', '0'] + dare_reg))
        jobs.append(('sens_k', f'DARE_k{k}', 16, 0, 'DARE', ['--history_max', '200', '--retrieve_k', str(k), '--decouple', '1'] + dare_reg))

    return jobs


def main():
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', type=str, default='ML_1MCTR,MINDCTR')
    a = parser.parse_args()

    done_keys = set()
    fieldnames = [
        'suite', 'dataset', 'emb_size', 'model', 'seed',
        'dev_AUC', 'dev_LOG_LOSS', 'test_AUC', 'test_LOG_LOSS',
        'train_s', 'infer_ms_per_batch', 'n_params', 'ti_alpha', 'ckpt'
    ]
    if os.path.exists(OUT_CSV):
        with open(OUT_CSV, 'r', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                done_keys.add((r['dataset'], r['suite'], r['model'], int(r['emb_size']), int(r['seed'])))

    write_header = not os.path.exists(OUT_CSV)
    with open(OUT_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
            f.flush()

        for ds in a.datasets.split(','):
            ds = ds.strip()
            corpus = load_corpus_cached(ds)
            jobs = build_jobs_for_dataset(ds)
            print(f'=== Dataset {ds}: {len(jobs)} total jobs ===', flush=True)
            for idx, (suite, tag, emb, seed, mkey, cli) in enumerate(jobs, 1):
                key = (ds, suite, tag, emb, seed)
                if key in done_keys:
                    print(f'[{idx}/{len(jobs)}] SKIP (already done): {key}', flush=True)
                    continue
                res = run_job(corpus, ds, suite, tag, emb, seed, mkey, cli)
                writer.writerow(res)
                f.flush()
                print(
                    f'[{idx}/{len(jobs)}] {ds} | {suite} | {tag} (emb={emb}, s={seed}) -> '
                    f'test AUC={res["test_AUC"]:.4f}, LL={res["test_LOG_LOSS"]:.4f}, '
                    f'lat={res["infer_ms_per_batch"]:.2f}ms, train={res["train_s"]:.1f}s',
                    flush=True
                )
            del corpus
            gc.collect()

    print('ALL RIGOROUS BENCHMARK JOBS COMPLETE!', flush=True)


if __name__ == '__main__':
    main()
