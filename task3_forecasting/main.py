import numpy as np
import pandas as pd
from common import DATA, OUT, save


def metrics(y, pred):
    err = pred-y
    return dict(mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err**2).mean())),
                bias=float(err.mean()), r2=float(1-(err**2).sum()/((y-y.mean())**2).sum()))


def weather():
    raw = pd.read_csv(DATA/'weather.csv', parse_dates=['date'])
    frame = raw.drop_duplicates().set_index('date')
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    assert frame.shape[1] == 21 and frame.columns[-1] == 'CO2 (ppm)'
    # 不对缺测目标插值。13 行必须连续，前 12 行全部有效，下一行只检查预测目标。
    frame = frame.replace(-9999,np.nan).asfreq('10min')
    values = frame.to_numpy()
    valid = np.isfinite(values).all(1)
    good = np.convolve(valid.astype(int), np.ones(12,int), mode='valid')[:-1]==12
    t = np.flatnonzero(good & np.isfinite(values[12:,-1]))+12
    idx = t[:,None]-np.arange(12,0,-1)
    y = values[t,-1]
    last = values[t-1,-1]
    n, m = int(.7*len(t)), int(.8*len(t))

    def design(cut):
        # 每次拟合只使用该段训练窗口真正覆盖的观测估计标准化参数。
        ref = values[np.unique(idx[:cut])]
        z = (values[idx]-ref.mean(0))/ref.std(0)
        assert np.isfinite(z).all()
        return np.column_stack((np.ones(len(y)), z.reshape(len(y),-1)))

    def ridge(x, cut, strength):
        penalty = np.eye(x.shape[1])*strength
        penalty[0,0] = 0
        a = x[:cut]
        return np.linalg.solve(a.T@a + penalty, a.T@(y-last)[:cut])

    x = design(n)
    val = {}
    for alpha in (1,10,100,1000,10000):
        pred = last[n:m] + x[n:m]@ridge(x,n,alpha)
        val[alpha] = metrics(y[n:m],pred)['rmse']
    best = min(val,key=val.get)
    x = design(m)
    forecasts = dict(persistence=last[m:], ridge=last[m:]+x[m:]@ridge(x,m,best))
    # 以过去的 CO2 单变量作消融，对照其余 20 个指标的增量。
    single = x[:,::21]
    forecasts['co2_only'] = last[m:]+single[m:]@ridge(single,m,best)
    pd.DataFrame(dict(date=frame.index[t[m:]],true=y[m:],**forecasts)).to_csv(OUT/'weather.csv',index=False)
    save('weather',dict(counts=[n,m-n,len(t)-m], time=[str(frame.index[t[i]]) for i in (0,n-1,n,m-1,m,-1)],
                        validation=val,alpha=best,results={k:metrics(y[m:],v) for k,v in forecasts.items()}))


if __name__ == '__main__':
    weather()
