import zipfile
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from common import DATA, detection


def thyroid():
    with zipfile.ZipFile(DATA/'thyroid.zip') as z:
        train = pd.read_csv(z.open('thyroid/train-set.csv'))
        test = pd.read_csv(z.open('thyroid/test-set.csv'))
    y = test.pop('label').to_numpy()
    assert train.columns.equals(test.columns) and train.shape == (1839,6)
    x, q = train.to_numpy(), test.to_numpy()
    assert np.isfinite(x).all() and np.isfinite(q).all()
    mu, sd = x.mean(0), x.std(0)
    x, q = (x-mu)/sd, (q-mu)/sd
    # 只在训练集内排除样本自身，保留数据中真实存在的重复观测。
    train_d = cdist(x,x)
    np.fill_diagonal(train_d, np.inf)
    test_d = cdist(q,x)
    scores, thresholds = {}, {}
    for k in (5, 15, 30):
        key = 'knn'+str(k)
        train_s = np.partition(train_d,k-1)[:,:k].mean(1)
        scores[key] = np.partition(test_d,k-1)[:,:k].mean(1)
        thresholds[key] = np.quantile(train_s,.95)
    scores['center'] = np.linalg.norm(q,axis=1)
    thresholds['center'] = np.quantile(np.linalg.norm(x,axis=1),.95)
    detection('thyroid', np.arange(len(q)), y, scores, thresholds)


if __name__ == '__main__':
    thyroid()
