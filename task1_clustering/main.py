"""任务一 · 六类工业图像的无监督聚类。"""
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from common import DATA, OUT, SEED
from common.vision import backbone, batches, image_names, save_metrics

K = 6
OUTPUT = OUT / 'task1'


@torch.inference_mode()
def extract(archive, names):
    model = backbone()
    model.fc = torch.nn.Identity()
    pixels, embeddings = [], []
    for batch in batches(archive, names, 224):
        pixels.append(torch.nn.functional.avg_pool2d(batch, 14).flatten(1).numpy())
        embeddings.append(model(batch).numpy())
    return {'pixels': np.vstack(pixels), 'resnet18': normalize(np.vstack(embeddings))}


def cluster(features):
    with threadpool_limits(limits=1):
        labels = KMeans(n_clusters=K, n_init=30, random_state=SEED).fit_predict(features)
        return labels, float(silhouette_score(features, labels))


def evaluate(truth, labels):
    # Align IDs for reporting only. No class name enters K-means.
    counts = contingency_matrix(truth, labels)
    rows, cols = linear_sum_assignment(counts, maximize=True)
    # 簇数超过类别数时，未配对的簇仍应计入列联表。
    order = np.r_[cols, np.setdiff1d(np.arange(counts.shape[1]), cols)]
    return {
        'accuracy': float(counts[rows, cols].sum() / len(labels)),
        'nmi': float(normalized_mutual_info_score(truth, labels)),
        'ari': float(adjusted_rand_score(truth, labels)),
        'classes': np.unique(truth).tolist(),
        'cluster_ids': np.unique(labels)[order].tolist(),
        'counts': counts[:, order].tolist(),
    }


def main():
    torch.set_num_threads(4)
    with ZipFile(DATA / 'Cluster.zip') as archive:
        names = image_names(archive, 'Cluster/dataset')
        if len(names) != 600:
            raise ValueError(f'Expected 600 images, got {len(names)}')
        fitted = {key: cluster(x) for key, x in extract(archive, names).items()}
        lookup = json.loads(archive.read('Cluster/cluster_labels.json'))
        truth = [lookup[Path(name).name] for name in names]

    metrics = {key: dict(evaluate(truth, labels), silhouette=score)
               for key, (labels, score) in fitted.items()}
    save_metrics(OUTPUT, metrics)
    with (OUTPUT / 'assignments.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['file', 'pixels_cluster', 'resnet18_cluster', 'class'])
        writer.writerows(zip(names, fitted['pixels'][0], fitted['resnet18'][0], truth))


if __name__ == '__main__':
    main()
