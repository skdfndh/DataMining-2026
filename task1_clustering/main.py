import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.cluster.vq import ClusterError, kmeans2
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from common import DATA, OUT, SEED, save
from common.vision import backbone, features


def clustering(net):
    with zipfile.ZipFile(DATA/'Cluster.zip') as z:
        paths = sorted(i for i in z.namelist() if i.startswith('Cluster/dataset/') and i.endswith('.png'))
        assert len(paths) == 600
        x = features(net, z, paths).numpy().astype(float)
        trials = []
        for i in range(100):
            try:
                centers, labels = kmeans2(x, 6, iter=50, minit='++', seed=SEED+i, missing='raise')
            except ClusterError:
                continue
            trials.append((float(((x-centers[labels])**2).sum()), labels))
            if len(trials) == 30:
                break
        assert len(trials) == 30
        loss, c = min(trials, key=lambda pair:pair[0])
        truth = json.loads(z.read('Cluster/cluster_labels.json'))
    names, y = np.unique([truth[Path(i).name] for i in paths], return_inverse=True)
    counts = np.zeros((6,6), dtype=int)
    np.add.at(counts, (c, y), 1)
    rows, cols = linear_sum_assignment(-counts)
    mapped = cols[c]
    distances = cdist(x, x)
    averages = np.stack([distances[:, c == j].mean(1) for j in rows], axis=1)
    size = np.bincount(c)[c]
    a = averages[np.arange(len(x)), c] * size/(size-1)
    averages[np.arange(len(x)), c] = np.inf
    b = averages.min(1)
    u, s, _ = np.linalg.svd(x-x.mean(0), full_matrices=False)
    pd.DataFrame(dict(path=paths, cluster=c, label=names[y], mapped=names[mapped],
                      pc1=u[:,0]*s[0], pc2=u[:,1]*s[1])).to_csv(OUT/'cluster.csv',index=False)
    save('cluster', dict(acc=float((mapped==y).mean()), silhouette=float(((b-a)/np.maximum(a,b)).mean()),
                         classes=names.tolist(), matrix=counts[np.argsort(cols)].tolist(), loss=loss,
                         pca_share=float((s[:2]**2).sum()/(s**2).sum()),
                         attempts=i+1, runs=[round(t[0],5) for t in trials]))


if __name__ == '__main__':
    with torch.inference_mode():
        clustering(backbone())
