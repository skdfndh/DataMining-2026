# 数据挖掘导论 · 2026 课程大作业

四项必做实验与拓展二已实现。查看[任务一、二报告](reports/images.pdf)、[任务三、四修订报告](reports/tabular.pdf)和[拓展二复现说明](extension/README.md)。

**复现实验** · 先看[数据准备与复现说明](docs/复现说明.md)，再按下表进入对应脚本。报告中的图表和结果按实验任务分组，原始数据需要单独准备。

## 分工与任务

| 入口 | 数据文件 | 负责人 |
| --- | --- | --- |
| [1 · 图像无监督聚类](task1_clustering/main.py) | `Cluster.zip` | leelyn69211111 |
| [2 · 图像异常检测](task2_anomaly/main.py) | `Image_Anomaly_Detection.zip` | leelyn69211111 |
| [3 · 气象时间序列预测](task3_forecasting/main.py) | `weather.csv` | baozhiyige |
| [4 · 无监督疾病判断](task4_thyroid/main.py) | `thyroid.zip` | baozhiyige |
| [拓展二 · 企业财务问答 Agent](extension/README.md) | `FinanceQA.zip` | skdfndh |

- **图像无监督聚类**　提取图像特征，将 600 张图像聚为 6 类，仅在评价时使用真实标签。
- **图像异常检测**　分别检测榛子和拉链的缺陷，说明特征、异常评分和判定阈值的选择。
- **气象时间序列预测**　按时间划分数据并标准化，用过去 12 个时刻的全部 21 项指标预测下一时刻的二氧化碳浓度。
- **无监督疾病判断**　只用正常训练样本学习六维特征的分布，在测试集上评估异常判断效果。

## 拓展二

模型按问题选择财务查询、年报检索或指标计算工具，再根据证据决定是否继续检索。作答与课程评测器分开运行。请将 FinanceQA 解压到仓库外，按 [环境配置、训练与独立评测步骤](extension/README.md) 复现。下方的四项数据检查仅适用于必做实验。

## 必做实验的本地准备

使用 Python 3.11–3.13。原图像实验在 Windows、Python 3.13.9 和 PyTorch 2.8.0 CPU 上完成。当前 [requirements.txt](requirements.txt) 使用 PyTorch 2.13.0、torchvision 0.28.0 和 Pillow 13.0.0。仓库不含课程数据。

```powershell
git clone https://github.com/skdfndh/DataMining-2026.git
cd DataMining-2026
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
mkdir data
```

从课程总压缩包中取出 `Cluster.zip` 和 `Image_Anomaly_Detection.zip` 放进 `data/`，保留这两个 ZIP 的内部结构。两个任务可以单独运行。`python check.py` 检查四份必做数据是否齐全，只做图像任务时可跳过。

两个任务共用冻结的 ResNet-18，首次运行时 torchvision 自动下载权重。离线环境可提前把[官方权重](https://download.pytorch.org/models/resnet18-f37072fd.pth)放到 `data/weights/resnet18-f37072fd.pth`。不需要 GPU。

进行任务三、四时，将 `weather.csv` 与 `thyroid.zip` 放入 `data/`。这两项只依赖 NumPy 和 pandas。四项全部安装后，执行 `python check.py` 检查数据，再运行 `python -m unittest discover -s tests -v` 进行全套回归测试。

## 复现图像实验

在仓库根目录执行。单元测试不依赖课程数据或权重，绘图需要先完成两个实验。

```powershell
python -m unittest tests.test_vision -v
python -m task1_clustering.main
python -m task2_anomaly.main
python plots.py
```

### 任务一 · 六类图像聚类

对 600 张图像分别提取 16×16 的三通道平均像素和 512 维归一化 ResNet-18 特征。固定 K=6，各运行 30 次初始化的 K-means，随机种子 2026。聚类结束后才读取标签，用匈牙利算法对齐簇编号计算 ACC。两种表示的 ACC、NMI、ARI 均为 1.0000，轮廓系数分别为 0.6834 和 0.6847。结果仅衡量本批样本的聚类质量。

`results/task1/` 保存 `metrics.json`、逐图簇编号 `assignments.csv` 和列联图 `clusters.png`。

### 任务二 · 产品异常检测

每种产品取 160 张正常训练图建立近邻库，用剩余 40 张正常和 50 张异常训练图校准。比较整图最近邻距离与局部最近邻距离最高五项的均值。每个候选方法以验证集平衡准确率最大为准确定阈值，再选择验证分数较高的方法。分数达到阈值即判异常。测试标签只用于最终评估。

| 产品 | 方法 | 阈值 | AUROC | AP | 精确率 | 召回率 | F1 | 误报 / 漏报 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 榛子（55 张） | 局部 | 0.654817 | 1.0000 | 1.0000 | 1.0000 | 0.9333 | 0.9655 | 0 / 1 |
| 拉链（47 张） | 整图 | 0.122303 | 0.9688 | 0.9455 | 0.6522 | 1.0000 | 0.7895 | 8 / 0 |

`results/task2/` 保存两种方法的 `metrics.json`、各产品的 `*_validation.csv`、测试预测 `hazelnut.csv` 和 `zipper.csv`，以及分数图 `scores.png`。0 表示正常，1 表示异常，混淆矩阵行是真值、列是预测。阈值计算使用完整精度。

### 任务三 · 气象时间序列预测

对天气数据先删除重复时间戳，将 ≤ −9990 的哨兵读数置为缺失，再仅用训练部分计算中位数和 z-score 统计量。以过去 12 个时刻的全部 21 项指标作为 252 维输入，目标为下一时刻 CO₂。模型采用带持续性连接的残差岭回归，即先用岭回归预测 CO₂ 相对上一时刻的增量，再叠加到上一时刻观测值上。正则参数只在训练集内部按时间切出的验证集上选择，测试集不参与调参。

按时间顺序 80% / 20% 划分，训练 20,959 行、测试 5,240 行。窗口内及到预测时刻的相邻间隔都须为 10 分钟。排除跨越采样缺口的 12 个测试目标后，有效训练窗口为 20,913 个，测试窗口为 5,228 个。测试 RMSE 为 **3.2500 ppm**、MAE 为 **1.8164 ppm**、R² 为 **0.9793**、MAPE 为 **0.4130%**。

### 任务四 · 无监督疾病判断

仅使用 1,839 条正常训练样本的六维特征拟合中位数与 MAD 稳健尺度，以标准化向量的欧氏范数作为异常分数；阈值取正常训练分数的第 99 百分位（预设污染率 1%），不读取测试标签。测试集共 1,933 条，其中正常 1,839 条、患病 94 条。本文方法取得 ROC-AUC **0.9794**、Average Precision **0.8277**；默认阈值下 Precision **0.7596**、Recall **0.8404**、Specificity **0.9864**、F1 **0.7980**，并给出标准马氏距离、kNN 基线及阈值敏感性分析。

### 复现任务三、四

在仓库根目录执行：

```powershell
python -m task3_forecasting.main
python -m task4_thyroid.main
python -m unittest tests.test_metrics tests.test_forecasting tests.test_thyroid -v
```

任务三输出 `results/task3/metrics.json` 与 `predictions.csv`；任务四输出 `results/task4/metrics.json` 与 `predictions.csv`。原始数据与运行结果由 `.gitignore` 排除，不上传仓库。详细环境、输入放置、输出字段、防泄漏约束与排错说明见 [任务三、四复现说明](docs/复现说明.md)。

### 报告

[聚类正文](reports/clustering.tex)和[检测正文](reports/anomaly.tex)按课程模板分节。合并时将正文及两张结果图按相对路径复制到总报告工程。独立版使用 Windows 字体，绘图后在仓库根目录执行两次 `xelatex -output-directory=results reports/images.tex`，得到 `results/images.pdf`。

任务三、四见[修订报告](report/实验报告_任务三与任务四.md)。[同学原稿](report/实验报告_任务三与任务四.pdf)采用按行取窗的旧口径，保留供对照。

## 协作流程

1. 按上表分工从最新的 `main` 创建个人分支，例如 `git switch -c task1-clustering`。
2. 在对应目录实现算法和评估，补充运行说明。实验输出保存到 `results/`，原始数据、模型权重及个人信息留在本地。
3. 运行自己的任务并记录验证结果，推送分支后向 `main` 发起 Pull Request，说明改动、复现步骤和实测指标。
