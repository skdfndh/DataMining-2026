"""任务3 · 气象时间序列预测"""

from common import DATA


def main():
    """按时间划分数据并标准化，用过去 12 个时刻的全部 21 项指标预测下一时刻的二氧化碳浓度。"""
    source = DATA / 'weather.csv'
    raise NotImplementedError(f'任务3待实现，输入文件为 {source.name}')


if __name__ == '__main__':
    main()
