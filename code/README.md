# DARE Reproduction & Improvement in ReChorus 2.0 (ICLR 2025)

> **课程提交版说明**：本目录是 ReChorus 2.0 的代码副本 + 我们的 DARE 实现与实验脚本。
> 中文总说明、结果汇总、数据准备与运行步骤见仓库根目录 [`README.md`](../README.md)。
> 实验报告随课程作业压缩包提交，不在本仓库内。

Reproducing **Long-Sequence Recommendation Models Need Decoupled Embeddings (DARE)** (Feng et al., ICLR 2025) within the **ReChorus 2.0** framework on its two official CTR long-sequence benchmarks (**`ML_1MCTR`** and **`MINDCTR`**), compared against **8 ReChorus built-in CTR baselines** (**`DeepFM`**, **`DCNv2`**, **`FinalMLP`**, **`DIN`**, **`DIEN`**, **`CAN`**, plus audited **`ETA`** and **`SDIM`**) and **`TWIN`**, together with a **Physical Time-Interval & Adaptive Decay Decoupled Attention (`DARE-TI`)** improvement (134 GPU runs total).

<p align="center">
  <img src="figures/fig_arch_dare_ti.png" alt="Architecture Comparison: TWIN vs DARE vs DARE-TI" width="96%"/>
</p>

## 1. Key Added / Modified Files
- `src/models/context_seq/DARE.py`: Faithful implementation of `DAREBase`, `DARECTR`, and `DARETopK` (including target-relative position embedding `use_pos_emb`, pre-search dense auxiliary loss `use_aux_loss`, full-history mean pooling, target-aware representation `use_tr`, and all ablation/innovation switches: `--decouple`, `--use_tr`, `--proj`, `--four_emb`, `--use_aux_loss`, `--attn_emb_size`, `--time_interval_mode`).
- `src/models/BaseContextModel.py`: Added lossless NumPy batch indexing (`__getitems__`) for `ContextSeqCTRModel.Dataset` (bit-for-bit identical to ReChorus's original `collate_batch`, accelerating DataLoader throughput ~80x on GPU) and exposed target timestamp `time` alongside `history_times`.
- `src/run_rigorous_suite.py`: In-memory GPU benchmark runner executing all 94 experiments across `ML_1MCTR` (51 runs) and `MINDCTR` (43 runs) with resumable CSV logging (`rigorous_results.csv`).
- `src/analysis/grad_conflict.py`: Exact row-level category embedding gradient domination & cosine conflict observer (Paper Fig. 2 & 3).
- `src/analysis/retrieval_ndcg.py`: Quantitative search-stage retrieval accuracy `NDCG@K` against Ground-Truth Mutual Information (Paper Fig. 9a).
- `src/analysis/plot_final_figures.py`: Generates camera-ready figures in `figures/`.

## 2. Environment & Reproduction Commands
```bash
# PyTorch with CUDA 12.6 + dependencies
pip install torch numpy pandas scikit-learn scipy matplotlib tqdm pyyaml

# Run full rigorous GPU benchmark suite (from ReChorus/src/)
python run_rigorous_suite.py --datasets ML_1MCTR,MINDCTR

# Run gradient domination & conflict analysis (from ReChorus/src/analysis/)
python grad_conflict.py --dataset ML_1MCTR --emb_size 16
python grad_conflict.py --dataset MINDCTR --emb_size 16

# Regenerate all report figures
python plot_final_figures.py
```

## 3. Summary of Observed GPU Results (`rigorous_results.csv` + `extra_baselines_results.csv`, 134 runs)

| Model | `ML_1MCTR` (`emb=16`, 3-seed) | `ML_1MCTR` (`emb=64`) | `MINDCTR` (`emb=16`, 3-seed*) | `MINDCTR` (`emb=64`) |
|---|---|---|---|---|
| DeepFM (Context-CTR) | 0.7793 ± 0.0045 | 0.7800 | **0.6698 ± 0.0021** | 0.6640 |
| DCNv2 (Context-CTR) | 0.7715 ± 0.0076 | 0.7829 | 0.6492 ± 0.0037 | 0.6614 |
| FinalMLP (Context-CTR) | 0.7786 ± 0.0082 | 0.7854 | 0.6691 ± 0.0035 | 0.6587 |
| ETA (Audited, L=200) | 0.5000 ± 0.0000 | 0.5000 | 0.5420 ± 0.0727 | 0.6324 |
| SDIM (Audited, L=200) | 0.5152 ± 0.0103 | 0.5123 | 0.6217 ± 0.0099 | 0.6130 |
| CAN | 0.7794 ± 0.0034 | 0.7836 | 0.6424* | — |
| DIEN | 0.7818 ± 0.0016 | 0.7881 | 0.6567* | — |
| DIN | 0.7867 ± 0.0042 | 0.7833 | 0.6475 ± 0.0014 | 0.6536 |
| DIN_200 | **0.7898 ± 0.0031** | — | 0.6479* | — |
| TWIN (Shared) | 0.7886 ± 0.0043 | 0.7786 | 0.6572 ± 0.0039 | 0.6629 |
| TWIN-TI (Control) | 0.7844 ± 0.0013 | 0.7806 | 0.6569 ± 0.0018 | 0.6641 |
| **DARE (Decoupled)** | 0.7872 ± 0.0006 | 0.7870 | 0.6602 ± 0.0042 | 0.6638 |
| **DARE-TI (Ours)** | 0.7856 ± 0.0020 | **0.7913** | 0.6589 ± 0.0049 | 0.6586 |
| **DARE (d_Repr=64, d_Att=16)** | — | 0.7852 | — | **0.6686** |

- **Gradient Conflict (`ML_1MCTR` `i_genre_c`)**: 65.63% conflicting ($\cos < 0$), matching original paper's 64.31%.
- **Retrieval NDCG@20**: `ML_1MCTR` TWIN `0.2233` → DARE `0.2666` (+19.4%) → DARE-TI `0.3500` (+56.7%); `MINDCTR` TWIN `0.2363` → DARE `0.5573` (+135.8%) → DARE-TI `0.5666` (+139.8%).

<p align="center">
  <img src="figures/fig2_main_comparison.png" alt="Main Comparison across 9 Core Models on ML_1MCTR and MINDCTR" width="96%"/>
</p>
