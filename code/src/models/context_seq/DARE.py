# -*- coding: UTF-8 -*-
"""
Reference:
    'Long-Sequence Recommendation Models Need Decoupled Embeddings',
    Ningya Feng, Junwei Pan, Jialong Wu, et al., ICLR 2025.
    Official repo: https://github.com/thuml/DARE
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseContextModel import ContextSeqModel, ContextSeqCTRModel
from utils.layers import MLP_Block


class DAREBase(object):
    @staticmethod
    def parse_model_args_dare(parser):
        parser.add_argument('--emb_size', type=int, default=64,
                            help='Representation embedding dimension (d_Repr).')
        parser.add_argument('--attn_emb_size', type=int, default=-1,
                            help='Attention embedding dimension (d_Att). -1 means equal to emb_size.')
        parser.add_argument('--retrieve_k', type=int, default=20,
                            help='Number of top-K behaviors retrieved in the search stage.')
        parser.add_argument('--decouple', type=int, default=1,
                            help='1: decoupled E_Att and E_Repr (DARE); 0: shared embeddings (TWIN).')
        parser.add_argument('--use_tr', type=int, default=1,
                            help='1: target-aware representation (e_i * v_t); 0: weighted sum only.')
        parser.add_argument('--proj', type=int, default=0,
                            help='1: apply Q/K/V linear projections on shared embeddings (TWIN w/ proj.).')
        parser.add_argument('--four_emb', type=int, default=0,
                            help='1: further decouple target and history embeddings (TWIN-4E).')
        parser.add_argument('--use_pos_emb', type=int, default=1,
                            help='1: include target-relative position embedding (official DARE/TWIN setup).')
        parser.add_argument('--use_aux_loss', type=int, default=1,
                            help='1: include pre-search full-sequence auxiliary BCE loss (official DARE/TWIN setup).')
        parser.add_argument('--aux_weight', type=float, default=1.0,
                            help='Weight of pre-search auxiliary BCE loss.')
        parser.add_argument('--dnn_layers', type=str, default='[200,80]',
                            help='Hidden layer sizes of the prediction MLP.')
        parser.add_argument('--time_interval_mode', type=int, default=0,
                            help='Innovation (DARE-TI): 0=off, 1=interval_emb+decay, 2=interval_emb_only, 3=decay_only.')
        return parser

    def _define_init(self, args, corpus):
        self.user_context = ['user_id'] + corpus.user_feature_names
        self.item_context = ['item_id'] + corpus.item_feature_names
        self.situation_context = corpus.situation_feature_names
        self.item_feature_num = len(self.item_context)
        self.user_feature_num = len(self.user_context)
        self.situation_feature_num = len(self.situation_context) if self.add_historical_situations else 0

        self.repr_dim = args.emb_size
        self.attn_dim = args.attn_emb_size if args.attn_emb_size > 0 else args.emb_size
        self.retrieve_k = args.retrieve_k
        self.decouple = bool(args.decouple)
        self.use_tr = bool(args.use_tr)
        self.use_proj = bool(args.proj)
        self.four_emb = bool(args.four_emb)
        self.use_pos_emb = bool(args.use_pos_emb)
        self.use_aux_loss = bool(args.use_aux_loss)
        self.aux_weight = args.aux_weight
        self.time_interval_mode = args.time_interval_mode
        self.dnn_layers = eval(args.dnn_layers) if isinstance(args.dnn_layers, str) else args.dnn_layers

        if not self.decouple and self.attn_dim != self.repr_dim:
            self.attn_dim = self.repr_dim

        self._define_params_dare()
        self.apply(self.init_weights)
        if hasattr(self, 'ti_decay_alpha'):
            nn.init.constant_(self.ti_decay_alpha, -1.0)  # softplus(-1.0) ~= 0.31

    def _build_emb_table(self, features, dim):
        table = nn.ModuleDict()
        for f in features:
            if f.endswith('_c') or f.endswith('_id'):
                table[f] = nn.Embedding(self.feature_max[f], dim, padding_idx=0 if f.endswith('_id') or f.endswith('_c') else None)
            else:
                table[f] = nn.Linear(1, dim, bias=False)
        return table

    def _define_params_dare(self):
        seq_features = list(self.item_context)
        if self.add_historical_situations:
            seq_features += list(self.situation_context)
        self.seq_features = seq_features
        self.seq_feat_num = len(seq_features)

        non_seq_features = list(self.user_context) + [
            f for f in self.situation_context if f not in seq_features
        ]
        self.ctx_emb_dict = self._build_emb_table(non_seq_features, self.repr_dim)

        # Semantic sequence embeddings (item_id + category/genre + ...)
        self.repr_emb_dict = self._build_emb_table(seq_features, self.repr_dim)
        self.attn_emb_dict = self._build_emb_table(seq_features, self.attn_dim) if self.decouple else self.repr_emb_dict

        if self.four_emb:
            self.repr_tgt_emb_dict = self._build_emb_table(seq_features, self.repr_dim)
            self.attn_tgt_emb_dict = self._build_emb_table(seq_features, self.attn_dim)
        else:
            self.repr_tgt_emb_dict = self.repr_emb_dict
            self.attn_tgt_emb_dict = self.attn_emb_dict

        # Target-relative discrete position embeddings (tid=0 for target, 1..max_pos for history)
        max_pos = max(self.history_max, 250) + 4
        if self.use_pos_emb:
            self.repr_pos_emb = nn.Embedding(max_pos, self.repr_dim)
            self.attn_pos_emb = nn.Embedding(max_pos, self.attn_dim) if self.decouple else self.repr_pos_emb
            if self.four_emb:
                self.repr_tgt_pos_emb = nn.Embedding(max_pos, self.repr_dim)
                self.attn_tgt_pos_emb = nn.Embedding(max_pos, self.attn_dim)
            else:
                self.repr_tgt_pos_emb = self.repr_pos_emb
                self.attn_tgt_pos_emb = self.attn_pos_emb

        # Innovation: Log-bucketed physical time-interval embedding + monotone decay kernel
        self.num_ti_buckets = 32  # bucket 0 for target / <1min, 1..31 for log2(dt_min + 1)
        self.has_ti_emb = self.time_interval_mode in (1, 2)
        self.has_ti_decay = self.time_interval_mode in (1, 3)
        if self.has_ti_emb:
            if self.decouple:
                self.attn_ti_emb = nn.Embedding(self.num_ti_buckets, self.attn_dim)
                self.repr_ti_emb = None  # Purely in E_Att when decoupled!
            else:
                # Control experiment (TWIN-TI): shared between attention and representation
                self.repr_ti_emb = nn.Embedding(self.num_ti_buckets, self.repr_dim)
                self.attn_ti_emb = self.repr_ti_emb
        if self.has_ti_decay:
            self.ti_decay_alpha = nn.Parameter(torch.tensor(-1.0))

        # Total dimensions per behavior in E_Att and E_Repr
        extra_repr_slots = (1 if self.use_pos_emb else 0) + (1 if (self.has_ti_emb and not self.decouple) else 0)
        extra_attn_slots = (1 if self.use_pos_emb else 0) + (1 if self.has_ti_emb else 0)
        self.att_total_dim = (self.seq_feat_num + extra_attn_slots) * self.attn_dim
        self.rep_total_dim = (self.seq_feat_num + extra_repr_slots) * self.repr_dim

        if self.use_proj:
            self.proj_q = nn.Linear(self.att_total_dim, self.att_total_dim, bias=False)
            self.proj_k = nn.Linear(self.att_total_dim, self.att_total_dim, bias=False)
            self.proj_v = nn.Linear(self.rep_total_dim, self.rep_total_dim, bias=False)

        # Auxiliary MLP on pre-search full-sequence aggregation (official DARE_ref setup)
        if self.use_aux_loss:
            aux_in_dim = self.rep_total_dim * (3 if self.use_tr else 2)
            self.aux_mlp = MLP_Block(
                input_dim=aux_in_dim,
                hidden_units=[100, 50],
                output_dim=1,
                hidden_activations='ReLU',
                dropout_rates=0.0,
                batch_norm=False
            )

        # Main MLP input: [tgt_rep, h_topk, h_avg, (tgt_rep*h_topk, tgt_rep*h_avg if use_tr), ctx]
        num_seq_blocks = 5 if self.use_tr else 3
        ctx_total = (len(self.user_context) + (0 if self.add_historical_situations else len(self.situation_context))) * self.repr_dim
        mlp_in_dim = self.rep_total_dim * num_seq_blocks + ctx_total

        self.dnn_mlp_layers = MLP_Block(
            input_dim=mlp_in_dim,
            hidden_units=self.dnn_layers,
            output_dim=1,
            hidden_activations='ReLU',
            dropout_rates=self.dropout,
            batch_norm=False
        )

    def _lookup_features(self, table, features, feed_dict, prefix=''):
        embs = []
        for f in features:
            key = prefix + f
            x = feed_dict[key]
            if f.endswith('_c') or f.endswith('_id'):
                embs.append(table[f](x))
            else:
                embs.append(table[f](x.float().unsqueeze(-1)))
        return torch.stack(embs, dim=-2)

    def forward(self, feed_dict, return_analysis=False):
        hislens = feed_dict['lengths']  # [B]
        batch_size = hislens.shape[0]
        item_num = feed_dict['item_id'].shape[1]
        max_len = feed_dict['history_item_id'].shape[1]
        BN = batch_size * item_num

        pos_idx = torch.arange(max_len, device=self.device).unsqueeze(0)  # [1, L]
        hislens_2d = hislens.unsqueeze(1).repeat(1, item_num).view(BN, 1)  # [BN, 1]
        valid_mask = pos_idx < hislens_2d  # [BN, L]

        # 1. Semantic history & target embeddings
        hist_sem_att = self._lookup_features(self.attn_emb_dict, self.seq_features, feed_dict, prefix='history_').flatten(start_dim=-2)
        hist_sem_rep = self._lookup_features(self.repr_emb_dict, self.seq_features, feed_dict, prefix='history_').flatten(start_dim=-2) if (self.decouple or self.four_emb) else hist_sem_att

        tgt_att_list, tgt_rep_list = [], []
        for f in self.seq_features:
            x = feed_dict[f]
            if f in self.situation_context:
                x = x.unsqueeze(1).repeat(1, item_num)
            if f.endswith('_c') or f.endswith('_id'):
                tgt_att_list.append(self.attn_tgt_emb_dict[f](x))
                if self.decouple or self.four_emb:
                    tgt_rep_list.append(self.repr_tgt_emb_dict[f](x))
            else:
                xf = x.float().unsqueeze(-1)
                tgt_att_list.append(self.attn_tgt_emb_dict[f](xf))
                if self.decouple or self.four_emb:
                    tgt_rep_list.append(self.repr_tgt_emb_dict[f](xf))
        tgt_sem_att = torch.stack(tgt_att_list, dim=-2).flatten(start_dim=-2)
        tgt_sem_rep = torch.stack(tgt_rep_list, dim=-2).flatten(start_dim=-2) if (self.decouple or self.four_emb) else tgt_sem_att

        # Reshape semantic embeddings to [BN, ...]
        sem_att_dim = tgt_sem_att.shape[-1]
        sem_rep_dim = tgt_sem_rep.shape[-1]
        tgt_sem_att_2d = tgt_sem_att.view(BN, 1, sem_att_dim)
        hist_sem_att_2d = hist_sem_att.unsqueeze(1).repeat(1, item_num, 1, 1).view(BN, max_len, sem_att_dim)
        tgt_sem_rep_2d = tgt_sem_rep.view(BN, 1, sem_rep_dim)
        hist_sem_rep_2d = hist_sem_rep.unsqueeze(1).repeat(1, item_num, 1, 1).view(BN, max_len, sem_rep_dim)

        att_tgt_parts = [tgt_sem_att_2d]
        att_hist_parts = [hist_sem_att_2d]
        rep_tgt_parts = [tgt_sem_rep_2d]
        rep_hist_parts = [hist_sem_rep_2d]

        # 2. Target-relative discrete position (tid=0 for target, 1..L for history)
        if self.use_pos_emb:
            max_p = self.repr_pos_emb.num_embeddings - 1
            hist_pos_id = (hislens_2d - pos_idx).clamp(min=1, max=max_p)  # 1 = most recent, 2 = 2nd most recent...
            tgt_pos_id = torch.zeros((BN, 1), dtype=torch.long, device=self.device)
            att_tgt_parts.append(self.attn_tgt_pos_emb(tgt_pos_id))
            att_hist_parts.append(self.attn_pos_emb(hist_pos_id))
            rep_tgt_parts.append(self.repr_tgt_pos_emb(tgt_pos_id))
            rep_hist_parts.append(self.repr_pos_emb(hist_pos_id))

        # 3. Innovation: Physical time-interval log-bucketing & monotone decay
        dt_sec = None
        if (self.has_ti_emb or self.has_ti_decay) and ('time' in feed_dict and 'history_times' in feed_dict):
            t_now = feed_dict['time'].float().view(batch_size, 1).repeat(1, item_num).view(BN, 1)
            t_his = feed_dict['history_times'].float().unsqueeze(1).repeat(1, item_num, 1).view(BN, max_len)
            dt_sec = (t_now - t_his).clamp(min=0.0)

        if self.has_ti_emb:
            if dt_sec is not None:
                dt_min = dt_sec / 60.0
                hist_ti_id = torch.log2(dt_min + 1.0).long().clamp(min=1, max=self.num_ti_buckets - 1)
            else:
                hist_ti_id = (hislens_2d - pos_idx).clamp(min=1, max=self.num_ti_buckets - 1)
            tgt_ti_id = torch.zeros((BN, 1), dtype=torch.long, device=self.device)
            att_tgt_parts.append(self.attn_ti_emb(tgt_ti_id))
            att_hist_parts.append(self.attn_ti_emb(hist_ti_id))
            if not self.decouple:
                # Shared control (TWIN-TI): also enters representation
                rep_tgt_parts.append(self.repr_ti_emb(tgt_ti_id))
                rep_hist_parts.append(self.repr_ti_emb(hist_ti_id))

        tgt_att_full = torch.cat(att_tgt_parts, dim=-1)    # [BN, 1, att_total_dim]
        hist_att_full = torch.cat(att_hist_parts, dim=-1)  # [BN, L, att_total_dim]
        tgt_rep_full = torch.cat(rep_tgt_parts, dim=-1)    # [BN, 1, rep_total_dim]
        hist_rep_full = torch.cat(rep_hist_parts, dim=-1)  # [BN, L, rep_total_dim]

        if self.use_proj:
            tgt_att_full = self.proj_q(tgt_att_full)
            hist_att_full = self.proj_k(hist_att_full)
            hist_rep_full = self.proj_v(hist_rep_full)
            scores = torch.bmm(tgt_att_full, hist_att_full.transpose(1, 2)).squeeze(1) / math.sqrt(float(self.att_total_dim))
        else:
            # Separate scaled dot-product per modality (semantics + pos + ti), matching DARE_ref attention_pytorch.py
            scores = torch.bmm(att_tgt_parts[0], att_hist_parts[0].transpose(1, 2)).squeeze(1) / math.sqrt(float(sem_att_dim))
            for qt, kh in zip(att_tgt_parts[1:], att_hist_parts[1:]):
                scores = scores + torch.bmm(qt, kh.transpose(1, 2)).squeeze(1) / math.sqrt(float(qt.shape[-1]))

        if self.has_ti_decay and dt_sec is not None:
            decay = F.softplus(self.ti_decay_alpha) * torch.log1p(dt_sec / 3600.0)
            scores = scores - decay

        scores = scores.masked_fill(~valid_mask, -1e9)

        # 4. Pre-search full-sequence aggregation for Auxiliary Loss (training dense E_Att)
        aux_pred = None
        if self.use_aux_loss and self.training:
            full_weights = F.softmax(scores, dim=1)  # [BN, L]
            h_full = torch.bmm(full_weights.unsqueeze(1), hist_rep_full).squeeze(1)  # [BN, rep_total_dim]
            tgt_flat = tgt_rep_full.squeeze(1)
            aux_in = torch.cat([tgt_flat, h_full, tgt_flat * h_full], dim=-1) if self.use_tr else torch.cat([tgt_flat, h_full], dim=-1)
            aux_pred = self.aux_mlp(aux_in).view(-1).sigmoid()

        # 5. Top-K Search & Exact Sequence Modeling Stage
        k = min(self.retrieve_k, max_len) if self.retrieve_k > 0 else max_len
        topk_scores, topk_idx = torch.topk(scores, k=k, dim=1)  # [BN, K]
        attn_weights = F.softmax(topk_scores, dim=1)  # [BN, K]

        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, self.rep_total_dim)
        retrieved_rep = torch.gather(hist_rep_full, dim=1, index=gather_idx)  # [BN, K, rep_total_dim]
        h_topk = torch.bmm(attn_weights.unsqueeze(1), retrieved_rep).squeeze(1)  # [BN, rep_total_dim]

        # Full-history mean pooling (matching DARE_ref use_long_seq_average=True)
        mask_f = valid_mask.unsqueeze(-1).float()
        h_avg = (hist_rep_full * mask_f).sum(dim=1) / (mask_f.sum(dim=1) + 1.0)
        tgt_flat = tgt_rep_full.squeeze(1)

        if self.use_tr:
            seq_parts = [tgt_flat, h_topk, h_avg, tgt_flat * h_topk, tgt_flat * h_avg]
        else:
            seq_parts = [tgt_flat, h_topk, h_avg]

        # 6. User & situation context features
        ctx_parts = []
        for f in self.user_context:
            e = self.ctx_emb_dict[f](feed_dict[f]) if (f.endswith('_c') or f.endswith('_id')) \
                else self.ctx_emb_dict[f](feed_dict[f].float().unsqueeze(-1))
            ctx_parts.append(e.unsqueeze(1).repeat(1, item_num, 1).view(BN, -1))
        if not self.add_historical_situations:
            for f in self.situation_context:
                e = self.ctx_emb_dict[f](feed_dict[f]) if (f.endswith('_c') or f.endswith('_id')) \
                    else self.ctx_emb_dict[f](feed_dict[f].float().unsqueeze(-1))
                ctx_parts.append(e.unsqueeze(1).repeat(1, item_num, 1).view(BN, -1))

        mlp_in = torch.cat(seq_parts + ctx_parts, dim=-1)
        pred = self.dnn_mlp_layers(mlp_in).squeeze(-1).view(batch_size, item_num)

        out = {'prediction': pred}
        if aux_pred is not None:
            out['aux_prediction'] = aux_pred
        if return_analysis:
            out['scores'] = scores.view(batch_size, item_num, max_len)
            out['topk_idx'] = topk_idx.view(batch_size, item_num, k)
            out['attn_weights'] = attn_weights.view(batch_size, item_num, k)
            out['hist_agg'] = (tgt_flat * h_topk if self.use_tr else h_topk).view(batch_size, item_num, self.rep_total_dim)
        return out


class DARECTR(ContextSeqCTRModel, DAREBase):
    reader = 'ContextSeqReader'
    runner = 'CTRRunner'
    extra_log_args = [
        'emb_size', 'attn_emb_size', 'retrieve_k', 'decouple',
        'use_tr', 'proj', 'four_emb', 'use_pos_emb', 'use_aux_loss', 'time_interval_mode'
    ]

    @staticmethod
    def parse_model_args(parser):
        parser = DAREBase.parse_model_args_dare(parser)
        return ContextSeqCTRModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        ContextSeqCTRModel.__init__(self, args, corpus)
        self._define_init(args, corpus)

    def forward(self, feed_dict, return_analysis=False):
        out_dict = DAREBase.forward(self, feed_dict, return_analysis=return_analysis)
        out_dict['prediction'] = out_dict['prediction'].view(-1).sigmoid()
        out_dict['label'] = feed_dict['label'].view(-1)
        return out_dict

    def loss(self, out_dict: dict) -> torch.Tensor:
        main_loss = super().loss(out_dict)
        if 'aux_prediction' in out_dict and self.use_aux_loss:
            aux_loss = self.loss_fn(out_dict['aux_prediction'], out_dict['label'].float())
            return main_loss + self.aux_weight * aux_loss
        return main_loss


class DARETopK(ContextSeqModel, DAREBase):
    reader = 'ContextSeqReader'
    runner = 'BaseRunner'
    extra_log_args = [
        'emb_size', 'attn_emb_size', 'retrieve_k', 'decouple',
        'use_tr', 'proj', 'four_emb', 'use_pos_emb', 'use_aux_loss', 'time_interval_mode'
    ]

    @staticmethod
    def parse_model_args(parser):
        parser = DAREBase.parse_model_args_dare(parser)
        return ContextSeqModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        ContextSeqModel.__init__(self, args, corpus)
        self._define_init(args, corpus)

    def forward(self, feed_dict, return_analysis=False):
        return DAREBase.forward(self, feed_dict, return_analysis=return_analysis)
