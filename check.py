from common import DATA


def check():
    missing = [name for name in ('Cluster.zip', 'Image_Anomaly_Detection.zip', 'weather.csv', 'thyroid.zip')
               if not (DATA / name).is_file()]
    if missing:
        raise SystemExit('缺少数据文件：' + '、'.join(missing))
    print('四份数据文件均已找到。此检查不验证实验结果。')


if __name__ == '__main__':
    check()
