# -*- coding: UTF-8 -*-
"""Rebuild the ReChorus ML_1MCTR dataset exactly as in data/MovieLens_1M/MovieLens-1M.ipynb (CTR part)."""
import os
import json
from datetime import datetime
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)          # code/
RAW = os.path.join(HERE, 'ml-1m')     # 由 download_ml1m.py 下载解压到此处
CTR_PATH = os.path.join(BASE, 'data', 'ML_1MCTR')
os.makedirs(CTR_PATH, exist_ok=True)

# 1. read interactions
interactions = []
user_freq, item_freq = {}, {}
with open(os.path.join(RAW, 'ratings.dat'), encoding='latin-1') as F:
    for line in F:
        line = line.strip().split('::')
        if len(line) < 4:
            continue
        uid, iid, rating, time = line[0], line[1], float(line[2]), float(line[3])
        label = 1 if rating >= 4 else 0
        interactions.append([uid, time, iid, label])
        if label == 1:
            user_freq[uid] = user_freq.get(uid, 0) + 1
            item_freq[iid] = item_freq.get(iid, 0) + 1
print('raw interactions', len(interactions))

# 2. iterative 5-core filtering
while True:
    select_uid = {u for u in user_freq if user_freq[u] >= 5}
    select_iid = {i for i in item_freq if item_freq[i] >= 5}
    print('User: %d/%d, Item: %d/%d' % (len(select_uid), len(user_freq), len(select_iid), len(item_freq)))
    keep = [x for x in interactions if x[0] in select_uid and x[2] in select_iid]
    new_uf, new_if = {}, {}
    for uid, _, iid, label in keep:
        if label == 1:
            new_uf[uid] = new_uf.get(uid, 0) + 1
            new_if[iid] = new_if.get(iid, 0) + 1
    interactions = keep
    if (len(new_uf) == len(select_uid) and len(new_if) == len(select_iid)
            and all(new_uf[u] >= 5 for u in new_uf) and all(new_if[i] >= 5 for i in new_if)):
        user_freq, item_freq = new_uf, new_if
        break
    user_freq, item_freq = new_uf, new_if

print('5-core interactions: %d, users: %d, items: %d' % (len(interactions), len(select_uid), len(select_iid)))

# 3. situation features
df = pd.DataFrame(interactions, columns=['user_id', 'time', 'news_id', 'label'])
df['timestamp'] = [datetime.fromtimestamp(t) for t in df['time']]
df['hour'] = df['timestamp'].apply(lambda x: x.hour)
df['weekday'] = df['timestamp'].apply(lambda x: x.weekday())
df['date'] = df['timestamp'].apply(lambda x: x.date())


def get_time_range(hour):
    if 5 <= hour <= 8:
        return 0
    if 8 < hour < 11:
        return 1
    if 11 <= hour <= 12:
        return 2
    if 12 < hour <= 15:
        return 3
    if 15 < hour <= 17:
        return 4
    if 18 <= hour <= 19:
        return 5
    if 19 < hour <= 21:
        return 6
    if hour > 21:
        return 7
    return 8


df['period'] = df['hour'].apply(get_time_range)
min_date = df['date'].min()
df['day'] = (df['date'] - min_date).apply(lambda x: x.days)

# 4. rename & re-id
ctr = df.copy()
ctr.rename(columns={'hour': 'c_hour_c', 'weekday': 'c_weekday_c', 'period': 'c_period_c',
                    'day': 'c_day_f', 'user_id': 'original_user_id'}, inplace=True)
user2newid = dict(zip(sorted(ctr['original_user_id'].unique()),
                      range(1, ctr['original_user_id'].nunique() + 1)))
ctr['user_id'] = ctr['original_user_id'].apply(lambda x: user2newid[x])
item2newid = dict(zip(sorted(ctr['news_id'].unique()),
                      range(1, ctr['news_id'].nunique() + 1)))
ctr['item_id'] = ctr['news_id'].apply(lambda x: item2newid[x])
ctr.sort_values(by=['user_id', 'time'], inplace=True)
ctr = ctr.reset_index(drop=True)

json.dump({int(k): v for k, v in user2newid.items()}, open(os.path.join(CTR_PATH, 'user2newid.json'), 'w'))
json.dump({int(k): v for k, v in item2newid.items()}, open(os.path.join(CTR_PATH, 'item2newid.json'), 'w'))

# 5. chronological split
split1 = ctr['c_day_f'].max() * 0.8
train = ctr.loc[ctr['c_day_f'] <= split1].copy()
val_test = ctr.loc[ctr['c_day_f'] > split1].copy()
split2 = ctr['c_day_f'].max() * 0.9
val = val_test.loc[val_test['c_day_f'] <= split2].copy()
test = val_test.loc[val_test['c_day_f'] > split2].copy()

train_u, train_i = set(train['user_id']), set(train['item_id'])
val_sel = val.loc[val['user_id'].isin(train_u) & val['item_id'].isin(train_i)].copy()
test_sel = test.loc[test['user_id'].isin(train_u) & test['item_id'].isin(train_i)].copy()
print('train %d, dev %d, test %d' % (len(train), len(val_sel), len(test_sel)))

# 6. impression ids (kept for format compatibility)
for part in (train, val_sel, test_sel):
    part['last_user_id'] = part['user_id'].shift(1)
    imp_ids, imp_len, cur = [], 0, 0
    for uid, last_uid in part[['user_id', 'last_user_id']].to_numpy():
        if uid == last_uid:
            if imp_len >= 20:
                cur += 1
                imp_len = 1
            else:
                imp_len += 1
            imp_ids.append(cur)
        else:
            cur += 1
            imp_len = 1
            imp_ids.append(cur)
    part.loc[:, 'impression_id'] = imp_ids

cols = ['user_id', 'item_id', 'time', 'label', 'c_hour_c', 'c_weekday_c', 'c_period_c', 'c_day_f', 'impression_id']
train[cols].to_csv(os.path.join(CTR_PATH, 'train.csv'), sep='\t', index=False)
val_sel[cols].to_csv(os.path.join(CTR_PATH, 'dev.csv'), sep='\t', index=False)
test_sel[cols].to_csv(os.path.join(CTR_PATH, 'test.csv'), sep='\t', index=False)

# 7. item metadata
item_meta = pd.read_csv(os.path.join(RAW, 'movies.dat'), sep='::', names=['movieId', 'title', 'genres'],
                        encoding='latin-1', engine='python')
item_meta['movieId'] = item_meta['movieId'].astype(int)
seen_items = set(int(x) for x in ctr['news_id'].unique())
item_sel = item_meta.loc[item_meta['movieId'].isin(seen_items)].copy()
item_sel['item_id'] = item_sel['movieId'].apply(lambda x: item2newid[str(x)])
genres2id = dict(zip(sorted(item_sel['genres'].unique()), range(1, item_sel['genres'].nunique() + 1)))
item_sel['i_genre_c'] = item_sel['genres'].apply(lambda x: genres2id[x])
title2id = dict(zip(sorted(item_sel['title'].unique()), range(1, item_sel['title'].nunique() + 1)))
item_sel['i_title_c'] = item_sel['title'].apply(lambda x: title2id[x])
item_sel[['item_id', 'i_genre_c', 'i_title_c']].to_csv(os.path.join(CTR_PATH, 'item_meta.csv'), sep='\t', index=False)

print('users', ctr['user_id'].nunique(), 'items', ctr['item_id'].nunique(), 'genres', item_sel['i_genre_c'].nunique())
print('saved to', CTR_PATH)
