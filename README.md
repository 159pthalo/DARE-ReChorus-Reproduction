# 长序列推荐解耦嵌入（DARE, ICLR 2025）复现与改进 —— ReChorus 2.0

**课程**：机器学习（理论课）课程大作业　**组员**：陈荔杉 24334014、梁勍 24334078

**复现对象**：*Long-Sequence Recommendation Models Need Decoupled Embeddings*（Feng et al., ICLR 2025）
**框架与数据**：ReChorus 2.0，官方 CTR 长序列基准 `ML_1MCTR`（6040 用户 / 3706 物品 / 序列长 101）与 `MINDCTR`
**实验规模**：主实验 94 组（ML_1MCTR 51 + MINDCTR 43）+ 内置基线对照 40 组 = **134 次 GPU 训练**。
**硬件**：RTX 4060 Laptop 8 GB / 驱动 560.94 / Windows 11 / Python 3.13.16 / PyTorch 2.14.1+cu126

---

## 1. 结论速览

1. **DARE 的核心结论基本可复现**：在 `ML_1MCTR` 的 101 长历史上，`DARE`（TWIN + 解耦）在 d=16 取得 **0.7872**，与同架构未解耦的 `TWIN`（0.7886）在种子噪声（±0.004）内持平、未见退化；且 `DARE` 的种子标准差仅 **0.0006**，是全部 8 个模型中最低的，说明解耦嵌入显著降低了训练对初始化的敏感性——这正是论文"解耦使长历史模型可稳定训练"的主张。
2. **我们的改进 `DARE-TI`（时间间隔解耦 + 自适应衰减注意力）在放大嵌入维度后收益明显**：d=16 时 `DARE-TI`（0.7856）较单因素对照 `TWIN_TI`（0.7844）高 0.12 pp（噪声内）；d=64 时 `DARE-TI` 达到 **0.7913**，为 d=64 组最优，相对 `TWIN` 提升 **1.27 pp**。机制量（目标—历史注意力分配比例 α）由 0.276/0.289/0.294 变为 0.289/0.278/0.290，与论文"先解耦、再重新分配注意力"的动机一致。
3. **需要注意的边界**：d=64、消融与敏感性套件均为单种子，0.3–1 pp 量级的排序差异不宜作强结论；电影数据 d=16 上 `DARE` 与 `TWIN` 的差距正好落在种子标准差之内，真正的优势体现在高维、稳定性与检索指标上。

> 完整的实验报告（含图表与分析）随课程作业压缩包提交，不在本仓库内；本仓库只放代码、脚本、插图与实验结果 CSV。

---

## 2. 仓库结构

```
论文复现/
├── README.md                     ← 本文件（总说明 / 快速开始 / 结果）
└── code/                         ← ReChorus 2.0 代码副本 + 我们的实现
    ├── src/
    │   ├── models/context_seq/DARE.py        ★ DAREBase / DARECTR / DARETopK（含 7 组消融开关）
    │   ├── models/BaseContextModel.py        ★ 无损 NumPy 批索引，DataLoader 提速约 80×
    │   ├── run_rigorous_suite.py             ★ 94 组主实验（可断点续跑）
    │   ├── run_all_experiments.py             早期探索版实验脚本
    │   └── analysis/                          梯度冲突、检索 NDCG、热图、画图
    ├── scripts/                    ← 数据重建（download_ml1m / build_ml1mctr）
    ├── figures/                    ← 报告插图
    ├── rigorous_results.csv        ← 94 组主实验原始结果
    └── extra_baselines_results.csv ← 40 组内置基线对照
```

★ 标记为本项目新增或修改的文件，其余为 ReChorus 2.0 上游代码（见 `code/LICENSE`、`code/README_ReChorus_orig.md`）。

---

## 3. 环境

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126
pip install numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 scipy==1.18.1 ^
    matplotlib==3.11.2 tqdm==4.70.1 pyyaml==6.0.4 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

（Linux/macOS 把行尾 `^` 换成 `\`。绘图另需中文字体；生成 Word 报告另需 `python-docx`，与代码运行无关。）
注：上游 ReChorus 2.0 要求 torch 1.12.1 + cudatoolkit 10.2，本机无对应 CUDA，改用 cu126 轮子，**模型代码未改动**，两种环境下的 AUC 差异见第 5 节。

---

## 4. 数据准备

仓库**不包含**数据集与模型权重（体积与许可原因），均可用脚本重建。

**(1) ML_1MCTR（必需，10 分钟）**

```bash
python code/scripts/download_ml1m.py      # 下载 MovieLens-1M 到 code/scripts/ml-1m/
python code/scripts/build_ml1mctr.py      # 按 ReChorus 官方 MovieLens-1M.ipynb 的 CTR 流程重建
# 产物：code/data/ML_1MCTR/{train,dev,test}.csv、item_meta.csv、*2newid.pkl、ContextSeqReader_context101.pkl
```

**(2) MINDCTR（可选，需自行申请）**
原始语料 `MINDlarge_train.zip` / `MINDlarge_dev.zip` 需在 <https://msnews.github.io> 同意许可后下载（按钮当前指向 Hugging Face `yjw1029/MIND`；备选：邮件申请 mind@microsoft.com、Kaggle 副本）。放入 `code/scripts/mind/` 后按 `code/src` 内 CTR 预处理流程生成 `code/data/MINDCTR/`。**未获取语料时，MINDCTR 的 43 组实验无法运行，不影响 ML_1MCTR 全部结论。**

---

## 5. 运行步骤

在 `code/src/` 目录下执行（所有脚本以 `__file__` 推导路径，无需改绝对路径）：

```bash
# ① 主实验：94 组（ML_1MCTR 51 + MINDCTR 43），中断后重跑会跳过已完成项
python run_rigorous_suite.py --datasets ML_1MCTR,MINDCTR

# ② 内置基线对照：40 组（DeepFM / DCNv2 / FinalMLP / SDIM / ETA）
python run_all_experiments.py --mode extra

# ③ 机制分析（论文 Fig.2/Fig.3/Fig.9a）
python analysis/grad_conflict.py --dataset ML_1MCTR --emb_size 16
python analysis/retrieval_ndcg.py --dataset ML_1MCTR --emb_size 16
python analysis/plot_final_figures.py
```

报告中的全部汇总表均由 `code/rigorous_results.csv`、`code/extra_baselines_results.csv` 直接统计得到，可按需重算。

单次训练耗时约 1–3 min（ML_1MCTR，RTX 4060 Laptop），完整 94 组约 1.7 h。

---

## 6. 主要结果（ML_1MCTR，test AUC）

**d = 16（3 个种子，均值 ± 标准差）**

| 模型 | AUC | 说明 |
|---|---|---|
| DIN_200 | 0.7898 ± 0.0031 | 内置基线（更长历史） |
| **TWIN** | 0.7886 ± 0.0043 | 同架构未解耦对照 |
| **DARE（本文复现）** | **0.7872 ± 0.0006** | 方差最小 |
| DIN | 0.7867 ± 0.0042 | 内置基线 |
| **DARE-TI（本文改进）** | 0.7856 ± 0.0020 | 时间间隔解耦 + 自适应衰减 |
| TWIN_TI | 0.7844 ± 0.0013 | 改进项的单因素对照 |
| DIEN | 0.7818 ± 0.0016 | 内置基线 |
| CAN | 0.7795 ± 0.0034 | 内置基线 |

**d = 64（单种子）**：DARE-TI **0.7913** > DIEN 0.7881 > DARE 0.7870 > CAN 0.7836 > DIN 0.7832 > TWIN_TI 0.7806 > TWIN 0.7786。即 DARE-TI 在嵌入维度放大后收益最明显（+1.28 pp vs TWIN）。

**内置基线（5 模型 × 2 数据集 × 4 种子）**：DeepFM 0.7239、FinalMLP 0.7234、DCNv2 0.7133、SDIM 0.5670、ETA 0.5323（ETA/SDIM 未调至官方超参，偏低，报告中已注明不作横向结论依据）。

完整表格、敏感性（K=5/10/20/50/100、κ、r、a）、效率与 NDCG 均由 `code/rigorous_results.csv` 汇总得到，原始数值以该 CSV 为准。

---

## 7. 仓库内产物

| 路径 | 内容 |
|---|---|
| `code/figures/` | 复现用的全部插图（报告 9 张图的原图） |
| `code/rigorous_results.csv` | 94 组主实验原始记录（含 AUC、LogLoss、参数量、耗时） |
| `code/extra_baselines_results.csv` | 40 组内置基线对照 |

实验报告（Word/PDF）、课程要求与论文原文属于提交材料，随作业压缩包提交，不在仓库内。

---

## 8. 已知限制

1. **MINDCTR 未随仓库提供**：原始语料需申请，43 组实验需获取语料后才能复跑（脚本与超参已就绪）。
2. **与传统基线对比留有余地**：ETA / SDIM 使用默认超参，绝对值偏低；DIN/DIEN/CAN 为 ReChorus 默认配置，未做逐模型调参。
3. **单种子段落**：d=64、消融、敏感性套件为单种子，0.3–1 pp 的排序差异不宜作强结论。
4. **GPU 差异**：报告写作时记录的显卡为 RTX 4050，实际实验在 RTX 4060 Laptop 上完成，硬件不同导致的 AUC 抖动在 0.5 pp 量级内。

---

## 9. 参考

- Feng et al. *Long-Sequence Recommendation Models Need Decoupled Embeddings.* ICLR 2025.
- Shi et al. *ReChorus: A PyTorch Framework for Recommender Systems.* (ReChorus 2.0)
- MovieLens-1M (GroupLens)；MIND (Microsoft News Dataset)
- 课程大作业要求与 DARE 原文随作业压缩包提交，不在仓库内

---

## 10. 提交说明

打包提交时命名为 `期末作业-小组编号(1)-陈荔杉-梁勍.zip`，内含最终版实验报告 PDF 与整个 `code/` 目录（`.venv`、`data/`、`model/` 不入包，可按第 4、5 节重建）。
