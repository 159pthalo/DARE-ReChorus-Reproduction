# -*- coding: UTF-8 -*-
"""
Measure inference latency of the search stage across d_Att in {64, 32, 16}
to reproduce Paper Fig. 11c (Efficiency vs AUC).
"""
import os
import sys
import time
import argparse
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from helpers.ContextSeqReader import ContextSeqReader
from models.context_seq.DARE import DARECTR
from utils import utils


def benchmark_latency(dataset_name='ML_1MCTR', repr_dim=64, attn_dims=(64, 32, 16), batch_size=1024, n_batches=50):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data'))

    parser = argparse.ArgumentParser()
    parser = ContextSeqReader.parse_data_args(parser)
    parser = DARECTR.parse_model_args(parser)
    args, _ = parser.parse_known_args([
        '--dataset', dataset_name,
        '--path', data_path,
        '--emb_size', str(repr_dim),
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

    for d_att in attn_dims:
        args.attn_emb_size = d_att
        args.decouple = 1
        model = DARECTR(args, corpus).to(device)
        model.eval()
        ds = DARECTR.Dataset(model, corpus, 'test')
        ds.model = model
        ds.prepare()
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=ds.collate_batch)

        batches = []
        for idx, b in enumerate(dl):
            batches.append(utils.batch_to_gpu(b, device))
            if idx + 1 >= n_batches:
                break

        # Warmup
        with torch.no_grad():
            for _ in range(5):
                model(batches[0])
        if device.type == 'cuda':
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(10):
                for b in batches:
                    model(b)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) / 10.0
        print(f'd_Repr={repr_dim}, d_Att={d_att}: {elapsed * 1000:.2f} ms / {len(batches)} batches')


if __name__ == '__main__':
    benchmark_latency()
