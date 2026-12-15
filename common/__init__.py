from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
SEED = 2026


def save(name, result):
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (OUT / (name + '.json')).write_text(text, encoding='utf-8')
    print(name, text, flush=True)


def evaluate(y, score, threshold):
    y, score = np.asarray(y, int), np.asarray(score, float)
    assert set(y) == {0, 1} and np.isfinite(score).all() and y.shape == score.shape
    # 同分样本一起计入，避免文件顺序影响平均精确率。
    p, n = int(y.sum()), int((1-y).sum())
    auc = (rankdata(score)[y == 1].sum() - p*(p+1)/2) / (p*n)
    order = np.argsort(-score)
    end = np.r_[np.diff(score[order]) != 0, True]
    hits = y[order].cumsum()[end]
    ap = np.sum(np.diff(np.r_[0, hits]) * hits / (np.flatnonzero(end)+1)) / p
    tn, fp, fn, tp = np.bincount(2*y + (score > threshold), minlength=4).tolist()
    return dict(auc=auc, ap=ap, threshold=float(threshold), tn=tn, fp=fp, fn=fn, tp=tp,
                precision=tp/max(tp+fp, 1), recall=tp/p, f1=2*tp/(2*tp+fp+fn))


def detection(name, ids, y, scores, thresholds):
    df = pd.DataFrame(dict(id=ids, label=y, **scores))
    for key, t in thresholds.items():
        df[key+'_pred'] = (df[key] > t).astype(int)
    df.to_csv(OUT / (name+'.csv'), index=False)
    save(name, {k:evaluate(y, s, thresholds[k]) for k, s in scores.items()})
