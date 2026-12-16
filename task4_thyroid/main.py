"""任务4 · 无监督疾病判断"""

from common import DATA


def main():
    """只用正常训练样本学习六维特征的分布，在测试集上评估异常判断效果。"""
    source = DATA / 'thyroid.zip'
    raise NotImplementedError(f'任务4待实现，输入文件为 {source.name}')


if __name__ == '__main__':
    main()
