# -*- coding: UTF-8 -*-

import torch
import logging
import numpy as np
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from typing import List

from utils import utils
from models.BaseModel import *

def get_context_feature(feed_dict, index, corpus, data):
	"""
	Get context features for the feed_dict, including user, item, and situation context
 	"""
	for c in corpus.user_feature_names:
		feed_dict[c] = corpus.user_features[feed_dict['user_id']][c]
	for c in corpus.situation_feature_names:
		feed_dict[c] = data[c][index]
	for c in corpus.item_feature_names:
		if type(feed_dict['item_id']) in [int, np.int32, np.int64]: # for a single item
			feed_dict[c] = corpus.item_features[feed_dict['item_id']][c]
		else: # for item list
			feed_dict[c] = np.array([corpus.item_features[iid][c] for iid in feed_dict['item_id']])
	return feed_dict

class ContextModel(GeneralModel):
	# context model for top-k recommendation tasks
	reader = 'ContextReader'
	
	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--loss_n',type=str,default='BPR',
							help='Type of loss functions.')
		return GeneralModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.loss_n = args.loss_n
		self.context_features = corpus.user_feature_names + corpus.item_feature_names + corpus.situation_feature_names\
					+ ['user_id','item_id']
		self.feature_max = corpus.feature_max
	
	def loss(self, out_dict: dict):
		"""
		utilize BPR loss (same as general models) or BCE loss (same as CTR tasks)
		"""
		if self.loss_n == 'BPR':
			loss = super().loss(out_dict)
		elif self.loss_n == 'BCE':
			predictions = out_dict['prediction'].sigmoid()
			pos_pred, neg_pred = predictions[:, 0], predictions[:, 1:]
			loss = - (pos_pred.log() + (1-neg_pred).log().sum(dim=1)).mean()
		else:
			raise ValueError('Undefined loss function: {}'.format(self.loss_n))
		if torch.isnan(loss) or torch.isinf(loss):
			print('Error!')
		return loss
	
	class Dataset(GeneralModel.Dataset):
		def __init__(self, model, corpus, phase):
			super().__init__(model, corpus, phase)

		def _get_feed_dict(self, index):
			feed_dict = super()._get_feed_dict(index)
			feed_dict = get_context_feature(feed_dict, index, self.corpus, self.data)
			return feed_dict


class ContextCTRModel(CTRModel):
	# context model for CTR prediction tasks
	reader = 'ContextReader'

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.context_features = corpus.user_feature_names + corpus.item_feature_names + corpus.situation_feature_names\
					+ ['user_id','item_id']
		self.feature_max = corpus.feature_max

	class Dataset(CTRModel.Dataset):
		def _get_feed_dict(self, index):
			feed_dict = super()._get_feed_dict(index)
			feed_dict = get_context_feature(feed_dict, index, self.corpus, self.data)
			return feed_dict

class ContextSeqModel(ContextModel):
	reader='ContextSeqReader'
	
	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--history_max', type=int, default=20,
							help='Maximum length of history.')
		parser.add_argument('--add_historical_situations',type=int,default=0,
					  		help='Whether to add historical situation context as sequence.')
		return ContextModel.parse_model_args(parser)
	
	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.history_max = args.history_max
		self.add_historical_situations = args.add_historical_situations

	class Dataset(SequentialModel.Dataset):
		def __init__(self, model, corpus, phase):
			super().__init__(model, corpus, phase)
		
		def _get_feed_dict(self, index):
			# get item features, user features, and context features separately
			feed_dict = super()._get_feed_dict(index)
			pos = self.data['position'][index]
			user_seq = self.corpus.user_his[feed_dict['user_id']][:pos]
			if self.model.history_max > 0:
				user_seq = user_seq[-self.model.history_max:]
			feed_dict = get_context_feature(feed_dict, index, self.corpus, self.data)
			for c in self.corpus.item_feature_names: # get historical item context features
				feed_dict['history_'+c] = np.array([self.corpus.item_features[iid][c] for iid in feed_dict['history_items']])
			if self.model.add_historical_situations: # get historical situation context features
				for idx,c in enumerate(self.corpus.situation_feature_names):
					feed_dict['history_'+c] = np.array([inter[-1][idx] for inter in user_seq])
			feed_dict['history_item_id'] = feed_dict['history_items']
			feed_dict.pop('history_items')
			return feed_dict

class ContextSeqCTRModel(ContextCTRModel):
	reader = 'ContextSeqReader'
	
	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--history_max', type=int, default=20,
							help='Maximum length of history.')
		parser.add_argument('--add_historical_situations',type=int,default=0,
					  		help='Whether to add historical situation context as sequence.')
		return ContextCTRModel.parse_model_args(parser)
	
	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.history_max = args.history_max
		self.add_historical_situations = args.add_historical_situations

	class Dataset(ContextCTRModel.Dataset):
		def __init__(self, model, corpus, phase):
			super().__init__(model, corpus, phase)
			idx_select = np.array(self.data['position']) > 0  # history length must be non-zero
			for key in self.data:
				self.data[key] = np.array(self.data[key])[idx_select]
			# Pre-build lossless NumPy lookup arrays on corpus for fast DataLoader slicing
			if not hasattr(corpus, '_fast_his_items'):
				corpus._fast_his_items = {
					uid: np.array([x[0] for x in seq], dtype=np.int64)
					for uid, seq in corpus.user_his.items()
				}
				corpus._fast_his_times = {
					uid: np.array([x[1] for x in seq])
					for uid, seq in corpus.user_his.items()
				}
				corpus._fast_item_feats = {}
				for c in corpus.item_feature_names:
					sample_val = next(iter(corpus.item_features.values()))[c]
					arr = np.zeros(corpus.n_items + 1, dtype=np.array(sample_val).dtype)
					for iid, fdict in corpus.item_features.items():
						arr[iid] = fdict[c]
					corpus._fast_item_feats[c] = arr

		def _get_feed_dict(self, index):
			feed_dict = super()._get_feed_dict(index)
			pos = self.data['position'][index]
			uid = feed_dict['user_id']
			start = max(0, pos - self.model.history_max) if self.model.history_max > 0 else 0
			h_items = self.corpus._fast_his_items[uid][start:pos]
			h_times = self.corpus._fast_his_times[uid][start:pos]
			feed_dict['time'] = self.data['time'][index]
			feed_dict['history_item_id'] = h_items
			feed_dict['history_times'] = h_times
			feed_dict['lengths'] = len(h_items)
			for c in self.corpus.item_feature_names:
				feed_dict['history_'+c] = self.corpus._fast_item_feats[c][h_items]
			if self.model.add_historical_situations:
				user_seq = self.corpus.user_his[uid][start:pos]
				for idx,c in enumerate(self.corpus.situation_feature_names):
					feed_dict['history_'+c] = np.array([inter[-1][idx] for inter in user_seq])
			return feed_dict

		def __getitems__(self, indices: List[int]):
			if type(self) is not ContextSeqCTRModel.Dataset:
				return [self[i] for i in indices]
			if self.model.buffer and self.phase != 'train' and len(self.buffer_dict) > 0:
				return [self.buffer_dict[i] for i in indices]
			idx = np.asarray(indices, dtype=np.int64)
			B = len(idx)
			uids = self.data['user_id'][idx]
			iids = self.data['item_id'][idx]
			poss = self.data['position'][idx]
			hmax = self.model.history_max

			feed_dict = {
				'user_id': torch.from_numpy(uids),
				'item_id': torch.from_numpy(iids[:, None]),
				'label': torch.from_numpy(self.data['label'][idx][:, None]),
				'time': torch.from_numpy(self.data['time'][idx]),
			}
			for c in self.corpus.user_feature_names:
				feed_dict[c] = torch.from_numpy(np.array([self.corpus.user_features[u][c] for u in uids]))
			for c in self.corpus.situation_feature_names:
				feed_dict[c] = torch.from_numpy(self.data[c][idx])
			for c in self.corpus.item_feature_names:
				feed_dict[c] = torch.from_numpy(self.corpus._fast_item_feats[c][iids][:, None])

			starts = np.maximum(0, poss - hmax) if hmax > 0 else np.zeros_like(poss)
			lens = poss - starts
			max_len = int(lens.max()) if B > 0 else 1
			h_item_mat = np.zeros((B, max_len), dtype=np.int64)
			t_dtype = next(iter(self.corpus._fast_his_times.values())).dtype
			h_time_mat = np.zeros((B, max_len), dtype=t_dtype)
			fast_items = self.corpus._fast_his_items
			fast_times = self.corpus._fast_his_times
			for b_i in range(B):
				L = lens[b_i]
				if L > 0:
					u = uids[b_i]
					s, p = starts[b_i], poss[b_i]
					h_item_mat[b_i, :L] = fast_items[u][s:p]
					h_time_mat[b_i, :L] = fast_times[u][s:p]
			feed_dict['history_item_id'] = torch.from_numpy(h_item_mat)
			feed_dict['history_times'] = torch.from_numpy(h_time_mat)
			feed_dict['lengths'] = torch.from_numpy(lens)
			for c in self.corpus.item_feature_names:
				# Note: padding index 0 maps to 0 in _fast_item_feats
				feed_dict['history_' + c] = torch.from_numpy(self.corpus._fast_item_feats[c][h_item_mat])
			if self.model.add_historical_situations:
				for s_idx, c in enumerate(self.corpus.situation_feature_names):
					s_mat = np.zeros((B, max_len), dtype=self.data[c].dtype)
					for b_i in range(B):
						L = lens[b_i]
						if L > 0:
							u = uids[b_i]
							seq = self.corpus.user_his[u][starts[b_i]:poss[b_i]]
							s_mat[b_i, :L] = [inter[-1][s_idx] for inter in seq]
					feed_dict['history_' + c] = torch.from_numpy(s_mat)
			feed_dict['batch_size'] = B
			feed_dict['phase'] = self.phase
			return feed_dict

		def collate_batch(self, feed_dicts) -> dict:
			if isinstance(feed_dicts, dict):
				return feed_dicts
			feed_dict = dict()
			B = len(feed_dicts)
			max_len = max(d['lengths'] for d in feed_dicts)
			for key in feed_dicts[0]:
				v0 = feed_dicts[0][key]
				if isinstance(v0, np.ndarray) and key.startswith('history_'):
					out = np.zeros((B, max_len) + v0.shape[1:], dtype=v0.dtype)
					for i, d in enumerate(feed_dicts):
						arr = d[key]
						L = len(arr)
						if L > 0:
							out[i, :L] = arr
					feed_dict[key] = torch.from_numpy(out)
				else:
					feed_dict[key] = torch.from_numpy(np.array([d[key] for d in feed_dicts]))
			feed_dict['batch_size'] = B
			feed_dict['phase'] = self.phase
			return feed_dict
