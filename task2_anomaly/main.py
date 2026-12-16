"""任务二 · 正常局部特征近邻检索，按产品在训练集上校准阈值。"""
import csv
import json
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from common import DATA, OUT, SEED
from common.vision import backbone, batches, image_names, save_metrics

ROOT = 'Image_Anomaly_Detection'
OUTPUT = OUT / 'task2'
CATEGORIES = ('hazelnut', 'zipper')
METHODS = ('global', 'patch')


def split(archive, category):
    base = f'{ROOT}/{category}'
    good = image_names(archive, base + '/train/good')
    bad = image_names(archive, base + '/train/bad')
    test = image_names(archive, base + '/test')
    if len(good) != 200 or len(bad) != 50 or not test:
        raise ValueError(f'Unexpected dataset split for {category}')
    np.random.default_rng(SEED).shuffle(good)
    return good[:160], good[160:] + bad, np.repeat([0, 1], [40, 50]), test


def features(model, batch):
    x = model.maxpool(model.relu(model.bn1(model.conv1(batch))))
    low = model.layer2(model.layer1(x))
    high = model.layer3(low)
    global_vec = model.avgpool(model.layer4(high)).flatten(1)

    low = F.avg_pool2d(low, 3, stride=1, padding=1)
    high = F.avg_pool2d(high, 3, stride=1, padding=1)
    high = F.interpolate(high, size=low.shape[-2:], mode='bilinear', align_corners=False)
    merged = torch.cat([F.normalize(low), F.normalize(high)], dim=1)
    patches = F.normalize(merged.flatten(2), dim=1).transpose(1, 2)
    return F.normalize(global_vec), patches


def build_bank(model, archive, names):
    generator = torch.Generator().manual_seed(SEED)
    global_bank, local_bank = [], []
    for batch in batches(archive, names, 320):
        vectors, patches = features(model, batch)
        global_bank.append(vectors)
        # Equal sampling budget per image. Never keep the entire patch corpus.
        for image in patches:
            indices = torch.randperm(len(image), generator=generator)[:80]
            local_bank.append(image[indices])
    return torch.cat(global_bank), torch.cat(local_bank)


def distances(query, bank):
    # Unit-length vectors: squared Euclidean distance = 2 - 2 * cosine.
    similarity = (query @ bank.T).amax(dim=1)
    return (2 - 2 * similarity).clamp_min(0).sqrt()


def score(model, archive, names, bank):
    full, local = bank
    result = []
    for batch in batches(archive, names, 320):
        vectors, patches = features(model, batch)
        d = torch.cat([distances(chunk, local)
                       for chunk in patches.flatten(0, 1).split(1024)])
        top = d.view(len(batch), -1).topk(5, dim=1).values.mean(dim=1)
        result.append(torch.stack([distances(vectors, full), top], dim=1))
    return torch.cat(result).numpy()


def calibrate(y, scores):
    """Maximize validation balanced accuracy. Break ties toward fewer false alarms."""
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or y.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError('验证分数须为有限的一维数组，且与标签等长')
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('校准需要正常和异常两类验证样本')
    # 按同分样本成组累计，避免构造样本数乘候选阈值数的布尔矩阵。
    values, groups = np.unique(scores, return_inverse=True)
    cuts = np.r_[values[0], (values[1:] + values[:-1]) / 2, np.nextafter(values[-1], np.inf)]
    positives = np.bincount(groups[y == 1], minlength=len(values))
    negatives = np.bincount(groups[y == 0], minlength=len(values))
    recall = np.r_[positives[::-1].cumsum()[::-1], 0] / positives.sum()
    specificity = np.r_[0, negatives.cumsum()] / negatives.sum()
    balanced = np.round((recall + specificity) / 2, 12)
    i = len(cuts) - 1 - balanced[::-1].argmax()
    return float(cuts[i]), float(balanced[i])


def select_method(y, scores):
    thresholds = [calibrate(y, col) for col in scores.T]
    # If both methods tie on validation, prefer the smaller global bank.
    best = max(range(len(thresholds)), key=lambda i: thresholds[i][1])
    return best, thresholds


def evaluate(y, scores, threshold):
    pred = scores.astype(float) >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average='binary', zero_division=0)
    return dict(auroc=float(roc_auc_score(y, scores)),
                ap=float(average_precision_score(y, scores)),
                accuracy=float(accuracy_score(y, pred)), precision=float(precision),
                recall=float(recall), f1=float(f1),
                confusion=confusion_matrix(y, pred, labels=[0, 1]).tolist())


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    model = backbone()
    results = {}
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with ZipFile(DATA / f'{ROOT}.zip') as archive:
        pending = {}
        for category in CATEGORIES:
            print(f'{category}: building normal memory', flush=True)
            fit, val, y_val, test = split(archive, category)
            bank = build_bank(model, archive, fit)
            val_scores = score(model, archive, val, bank)
            best, thresholds = select_method(y_val, val_scores)
            with (OUTPUT / f'{category}_validation.csv').open(
                    'w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['file', 'label', *METHODS])
                writer.writerows(zip(val, y_val, *val_scores.astype(float).T))
            scores = score(model, archive, test, bank).astype(float)
            pred = (scores[:, best] >= thresholds[best][0]).astype(int)
            pending[category] = test, scores, thresholds, best, pred

        # Both categories have fixed thresholds and test scores before this read.
        lookup = json.loads(archive.read(f'{ROOT}/image_anomaly_labels.json'))
        for category, (names, scores, thresholds, best, pred) in pending.items():
            y = np.array([{'good': 0, 'bad': 1}[lookup[n.split('/', 1)[1]]['label']]
                          for n in names])
            results[category] = {'selected': METHODS[best]}
            for method, col, (cut, ba) in zip(METHODS, scores.T, thresholds):
                metrics = evaluate(y, col, cut)
                results[category][method] = dict(threshold=cut, validation_ba=ba, **metrics)
            with (OUTPUT / f'{category}.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['file', 'label', *METHODS, 'prediction'])
                writer.writerows(zip(names, y, *scores.T, pred))
    save_metrics(OUTPUT, results)


if __name__ == '__main__':
    main()
