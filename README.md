# 数据挖掘导论 · 2026 课程大作业

本仓库包含四项独立实验，分别研究图像聚类、工业缺陷检测、气象序列预测和表格异常检测。每项实验均可从仓库根目录单独运行。完成全部实验后，可用 [check.py](check.py) 核对结果，用 [plots.py](plots.py) 生成报告插图。

## 实验与结果

下表记录课程提供的数据集上的一次完整运行。聚类准确率在簇编号匹配后计算，其他指标来自各自的测试集。

| 实验入口 | 方法 | 实测结果 |
| --- | --- | --- |
| [一 · 图像无监督聚类](task1_clustering/main.py) | 冻结 ResNet-18，提取 512 维特征后使用 K-means++ | 600 张图像，匹配准确率 100%，轮廓系数 0.7109 |
| [二 · 图像异常检测](task2_anomaly/main.py) | 多尺度图块近邻检索，与整图特征对照 | 榛子 F1 为 0.9655，拉链 F1 为 0.7692 |
| [三 · 时间序列预测](task3_forecasting/main.py) | 用过去两小时的 21 项指标预测 10 分钟后的 CO₂ 浓度 | 5,211 个测试窗口，MAE 为 1.8291 ppm，RMSE 为 3.2581 ppm |
| [四 · 无监督甲状腺异常判断](task4_thyroid/main.py) | 以正常训练样本的 15 近邻平均距离评分 | ROC-AUC 为 0.9779，检出 88/94 条阳性，误报 100 条 |

## 快速开始

### 1. 准备 Python 环境

使用 Python 3.11，在新建的虚拟环境中按 [requirements.txt](requirements.txt) 安装依赖。以下命令适用于 Windows PowerShell。

```powershell
git clone https://github.com/skdfndh/DataMining-2026.git
cd DataMining-2026
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

实测环境为 Windows、Python 3.11.16、PyTorch 2.5.1+cu121、torchvision 0.20.1+cu121 和 NVIDIA RTX 4060 Laptop GPU（8 GB）。图像代码自动选择 CUDA 或 CPU。若要复现实测 GPU 环境，可先在虚拟环境中安装对应的 CUDA 12.1 版 PyTorch 和 torchvision，再安装其余依赖。

### 2. 放置数据

请从课程发布的北航云盘资料包获取下列文件。仓库不分发原始数据。保留原文件名及 ZIP 内部结构，无需解压。只运行某一题时，仅需准备该题对应文件。

```text
DataMining-2026/
└── data/
    ├── Cluster.zip                  # 任务一
    ├── Image_Anomaly_Detection.zip  # 任务二
    ├── weather.csv                  # 任务三
    └── thyroid.zip                  # 任务四
```

任务一、二首次运行需要从 PyTorch 官方下载 ResNet-18 权重。离线运行时请提前在 Torch Hub 的 checkpoints 目录准备好 `resnet18-f37072fd.pth`。

### 3. 运行实验

在仓库根目录执行下列命令，使用 `-m` 以便加载 [公共模块](common/)。

```powershell
python -m task1_clustering.main
python -m task2_anomaly.main
python -m task3_forecasting.main
python -m task4_thyroid.main
```

每条命令会在终端显示指标，并在 `results/` 下生成同名 CSV 与 JSON 文件。再次执行会更新对应结果，请提前另存需要保留的实验版本。

### 4. 验证与绘图

四题均运行完成后执行以下命令。

```powershell
python check.py
python plots.py
```

检查脚本会核对聚类样本与匹配关系、异常检测 AUC 和混淆矩阵，以及气象测试窗口的连续性和预测误差。绘图脚本使用 Times New Roman，缺少该字体时 Matplotlib 会使用替代字体。

| 输出文件前缀 | 内容 |
| --- | --- |
| `cluster` | 簇编号、匹配标签、主成分坐标及各轮簇内平方和 |
| `hazelnut`、`zipper` | 两种特征的测试分数与判定，另有 `*_validation.csv` 记录阈值校准数据 |
| `weather` | 目标时刻、实测浓度、持续性基线及两种回归预测 |
| `thyroid` | 各近邻数与中心距离的异常分数、判定和评价指标 |

四张插图分别为 `cluster.png`、`images.png`、`weather.png` 和 `thyroid.png`。逐样本结果与插图仅在本地生成。

## 实验设计

- **任务一**　随机种子从 2026 开始，跳过出现空簇的初始化，在 30 次有效实验中选取簇内平方和最小的方案。真实类别仅用于最终匹配和评价。
- **任务二**　每类使用 160 张正常图建立图块库，另用 40 张正常图和 50 张异常图选择阈值。局部方法对距离最大的 4 个图块取均值。阈值校准使用训练标签，测试标签只用于评价。
- **任务三**　剔除重复记录及受缺失值或时间断点影响的窗口，按时间顺序划分训练、验证和测试段。每次拟合只用训练窗口估计标准化参数。全指标模型相对持续性基线的 RMSE 下降约 3.98%。
- **任务四**　仅使用正常训练记录学习分布，计算训练分数时排除样本自身，以第 95 百分位确定阈值。测试集阳性比例约为 4.86%，因此同时报告平均精确率、召回率和误报数。结果仅用于课程数据分析。

## 参考资料

- He 等，[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- Arthur 与 Vassilvitskii，[k-means++: The Advantages of Careful Seeding](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)
- Roth 等，[Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265)
