import json
import zipfile
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from common import DATA, OUT, SEED, detection
from common.vision import DEVICE, backbone, features


def patch_score(bank, query):
    # 分批精确检索。单位向量间欧氏距离由余弦相似度换算。
    ref = bank.flatten(0,1).to(DEVICE).T.contiguous()
    out = []
    for batch in query.split(4):
        sim = (batch.to(DEVICE).flatten(0,1) @ ref).amax(1)
        dist = (2-2*sim).clamp_min(0).sqrt().reshape(len(batch),-1)
        out.append(dist.topk(4, dim=1).values.mean(1).cpu().numpy())
    return np.concatenate(out)


def anomaly(net, category):
    prefix = 'Image_Anomaly_Detection/'
    with zipfile.ZipFile(DATA/'Image_Anomaly_Detection.zip') as z:
        def files(folder):
            return sorted(i for i in z.namelist() if i.startswith(prefix+category+'/'+folder+'/') and i.endswith('.png'))
        good, bad, test = files('train/good'), files('train/bad'), files('test')
        assert len(good)==200 and len(bad)==50 and test
        np.random.default_rng(SEED).shuffle(good)
        x = features(net, z, good+bad+test, True)
        scores = patch_score(x[:160], x[160:])
        # 对照实验只改变空间聚合，保留相同的参考样本。
        pooled = F.normalize(x.mean(1))
        baseline = torch.cdist(pooled[160:], pooled[:160]).amin(1).numpy()
        truth = json.loads(z.read(prefix+'image_anomaly_labels.json'))
    ids = [i[len(prefix):] for i in test]
    y = np.array([{'bad':1,'good':0}[truth[i]['label']] for i in ids])
    methods = {'patch':scores, 'global_avg':baseline}
    thresholds = {}
    for k, v in methods.items():
        # 40 张留出正常图和 50 张训练异常图用于选择平衡准确率最高的阈值。
        candidates = np.unique(v[:90])
        ba = np.array([((v[:40]<=t).mean()+(v[40:90]>t).mean())/2 for t in candidates])
        thresholds[k] = candidates[np.argmax(ba)]
    pd.DataFrame(dict(label=[0]*40+[1]*50, **{k:v[:90] for k,v in methods.items()})).to_csv(
        OUT/(category+'_validation.csv'),index=False)
    detection(category, ids, y, {k:v[90:] for k,v in methods.items()}, thresholds)


if __name__ == '__main__':
    net = backbone()
    with torch.inference_mode():
        for category in ['hazelnut', 'zipper']:
            anomaly(net, category)
