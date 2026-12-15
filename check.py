import json
import numpy as np
import pandas as pd
from common import OUT, DATA, evaluate


def read(name):
    return json.loads((OUT/(name+'.json')).read_text(encoding='utf-8'))


def check():
    clu = pd.read_csv(OUT/'cluster.csv')
    assert len(clu)==clu.path.nunique()==600 and clu.cluster.nunique()==6
    assert len(read('cluster')['runs'])==30 and np.isclose((clu.mapped==clu.label).mean(),read('cluster')['acc'])
    assert clu.groupby('cluster').mapped.nunique().max()==1 and clu.mapped.nunique()==6
    for name,n in [('hazelnut',55),('zipper',47),('thyroid',1933)]:
        df = pd.read_csv(OUT/(name+'.csv'))
        assert len(df)==df.id.nunique()==n
        y = df.label.to_numpy()
        for k, result in read(name).items():
            pred = df[k].to_numpy()>result['threshold']
            assert np.array_equal(pred,df[k+'_pred'])
            # 成对比较核对秩统计，包括平分情况。
            gap = df[k].to_numpy()[y==1,None]-df[k].to_numpy()[y==0]
            assert np.isclose((gap>0).mean()+.5*(gap==0).mean(),result['auc'])
            assert [int(((y==a)&(pred==b)).sum()) for a in (0,1) for b in (0,1)] == [
                result[key] for key in ('tn','fp','fn','tp')]
    assert evaluate([0,1],[1,1],0)['ap']==.5
    weather = pd.read_csv(OUT/'weather.csv',parse_dates=['date']).set_index('date')
    raw = pd.read_csv(DATA/'weather.csv',parse_dates=['date']).drop_duplicates().set_index('date')
    assert weather.index.is_monotonic_increasing and weather.index.is_unique and len(weather)==5211
    assert np.allclose(raw.loc[weather.index,'CO2 (ppm)'], weather.true)
    for step in range(1,13):
        past = raw.loc[weather.index-pd.Timedelta(minutes=step*10)]
        assert not (past==-9999).any().any()
        if step==1:
            assert np.allclose(past['CO2 (ppm)'],weather.persistence)
    for k, result in read('weather')['results'].items():
        assert np.isclose(np.mean((weather[k]-weather.true)**2)**.5,result['rmse'])
    print('四项检查通过，聚类 600 张，图像测试 102 张，气象测试 5211 个窗口，甲状腺测试 1933 条。')


if __name__ == '__main__':
    check()
