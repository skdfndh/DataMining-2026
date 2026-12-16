# 数据挖掘导论 · 2026 课程大作业

四项必做实验保留代码骨架，供小组分工开发。拓展二已独立实现，运行方法见 [企业财务问答 Agent](extension/README.md)。

## 分工与任务

| 入口 | 数据文件 | 负责人 |
| --- | --- | --- |
| [1 · 图像无监督聚类](task1_clustering/main.py) | `Cluster.zip` | 待认领 |
| [2 · 图像异常检测](task2_anomaly/main.py) | `Image_Anomaly_Detection.zip` | 待认领 |
| [3 · 气象时间序列预测](task3_forecasting/main.py) | `weather.csv` | 待认领 |
| [4 · 无监督疾病判断](task4_thyroid/main.py) | `thyroid.zip` | 待认领 |
| [拓展二 · 企业财务问答 Agent](extension/README.md) | `FinanceQA.zip` | skdfndh |

- **图像无监督聚类**　提取图像特征，将 600 张图像聚为 6 类，仅在评价时使用真实标签。
- **图像异常检测**　分别检测榛子和拉链的缺陷，说明特征、异常评分和判定阈值的选择。
- **气象时间序列预测**　按时间划分数据并标准化，用过去 12 个时刻的全部 21 项指标预测下一时刻的二氧化碳浓度。
- **无监督疾病判断**　只用正常训练样本学习六维特征的分布，在测试集上评估异常判断效果。

## 拓展二

模型按问题选择财务查询、年报检索或指标计算工具，再根据证据决定是否继续检索。作答与课程评测器分开运行。请将 FinanceQA 解压到仓库外，按 [环境配置、训练与独立评测步骤](extension/README.md) 复现。下方的四项数据检查仅适用于必做实验。

## 必做实验的本地准备

使用 Python 3.11。在仓库根目录创建 `data/`，将课程云盘中的四份原始文件按上表名称直接放入，压缩包无需解压。仓库不含课程数据。

```powershell
git clone https://github.com/skdfndh/DataMining-2026.git
cd DataMining-2026
```

放好数据后运行 `python check.py`，仅检查四份文件是否存在。骨架使用 Python 标准库。新增第三方依赖时，请将实际版本写入 [requirements.txt](requirements.txt)。

## 运行入口

从仓库根目录运行相应命令。未实现的入口会抛出 `NotImplementedError`，不会生成实验结果。

```powershell
python -m task1_clustering.main
python -m task2_anomaly.main
python -m task3_forecasting.main
python -m task4_thyroid.main
```

[公共模块](common/) 统一定义数据目录、结果目录和随机种子。[绘图入口](plots.py) 留待确定实验输出格式后实现。

## 协作流程

1. 在上表认领任务，从最新的 `main` 创建个人分支，例如 `git switch -c task1-clustering`。
2. 在对应目录实现算法和评估，补充运行说明。实验输出保存到 `results/`，原始数据、模型权重及个人信息留在本地。
3. 运行自己的任务并记录验证结果，推送分支后向 `main` 发起 Pull Request，说明改动、复现步骤和实测指标。
