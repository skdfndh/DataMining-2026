"""任务1 · 图像无监督聚类"""

from common import DATA


def main():
    """提取图像特征，将 600 张图像聚为 6 类，仅在评价时使用真实标签。"""
    source = DATA / 'Cluster.zip'
    raise NotImplementedError(f'任务1待实现，输入文件为 {source.name}')


if __name__ == '__main__':
    main()
