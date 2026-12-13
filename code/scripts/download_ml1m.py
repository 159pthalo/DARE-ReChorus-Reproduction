# -*- coding: UTF-8 -*-
"""下载并解压 MovieLens-1M 原始数据到 scripts/ml-1m/，供 build_ml1mctr.py 使用。

用法：python scripts/download_ml1m.py
"""
import os
import ssl
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_ZIP = os.path.join(HERE, 'ml-1m.zip')
OUT_DIR = os.path.join(HERE, 'ml-1m')
URL = 'https://files.grouplens.org/datasets/movielens/ml-1m.zip'


def main():
    if not os.path.exists(OUT_ZIP):
        # grouplens 证书链在部分校园网/代理下校验失败，这里关闭证书校验仅用于公开数据集下载
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        print('downloading', URL)
        with urllib.request.urlopen(URL, context=ctx, timeout=600) as r, open(OUT_ZIP, 'wb') as f:
            f.write(r.read())
        print('saved', OUT_ZIP, os.path.getsize(OUT_ZIP), 'bytes')
    else:
        print('zip already exists, skip download:', OUT_ZIP)

    if not os.path.exists(OUT_DIR):
        with zipfile.ZipFile(OUT_ZIP) as z:
            z.extractall(HERE)
        print('extracted to', OUT_DIR)
    else:
        print('raw dir already exists, skip unzip:', OUT_DIR)


if __name__ == '__main__':
    main()
