# 随机过程期末作业　次日光伏功率预测

郑铭浩（2453795） · 同济大学  
GitHub 组织 [pv-forecast-zmh](https://github.com/pv-forecast-zmh)  
项目仓库 [pv-forecast-zmh/Wanxiang](https://github.com/pv-forecast-zmh/Wanxiang)

[实验报告（PDF）](实验报告.pdf)　[课堂汇报](课堂汇报.pptx)

## 路径与环境

解压后，在 PV-Final 目录内执行下列命令。第三题可直接在解压目录中运行。复现全部实验时，请先按下面的说明将此目录放入 Wanxiang 仓库。使用 Python 3.12.16、Windows x64、CPU。依赖版本见 [完整依赖清单](requirements.txt) 和 [第三题依赖清单](requirements-q3.txt)。前两题仅加载本次使用的滚动评测模块，无需大模型密钥、GPU 或深度学习模型权重。

- 第一、二题使用仓库内 packages/energy-expert/dataset/PVOD/station00.csv。复现所用上游提交为 [065315cc5542dcdc6963332a47c5f21e691dbae8](https://github.com/SLAI-wanxiang-automl/Wanxiang/tree/065315cc5542dcdc6963332a47c5f21e691dbae8/packages/energy-expert)。本目录不另行复制该数据。若使用独立压缩包，请把解压出的 PV-Final 放到上述版本的仓库根目录，与 packages 同级。
- 第三题所需的教师数据 train.csv、原始 run.py、原始算法副本 baseline.py 和提交算法 solution.py 在同一目录。第三题独立运行，不依赖上游仓库。
- 主实验参数在脚本中固定。MLForecast 的 Optuna 采样器默认种子为 0，官方抽图种子和随机森林种子均为 42。第三题只用确定性计算。作图建议安装微软雅黑或 Noto Sans CJK SC。

## 快速检查第三题

在 Python 3.12 环境中执行下列命令。安装依赖后可离线运行。

```powershell
python -m pip install -r requirements-q3.txt
python run.py
```

预期输出

```text
SeasonalNaive validation nMAE = 2.4727%
solution validation nMAE = 1.7940%
```

原始岭回归 nMAE 为 1.8383%。以上为公开训练集的本地验证结果，正式盲测由教师另行执行。

## 全流程复现

按以下顺序运行脚本，程序会自动创建 q1/、q2/、q3/ 和 results/，生成逐点预测、误差表及报告图件。建议在新建的虚拟环境中运行。Windows PowerShell 下无需修改脚本执行策略。

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python pvod.py
& $python compare.py
& $python search.py
& $python validate.py
& $python figures.py
& $python diagnostics.py
& $python run.py
```

在 macOS 或 Linux 下将解释器路径改为 .venv/bin/python。若只复现第三题的消融与开发集搜索，用 requirements-q3.txt 安装后运行 search.py、validate.py 和 run.py 即可。重新执行会刷新对应结果目录。search.py 只输出参数比较表，solution.py 已固定选定配置。

### 第一题

pvod.py 调用官方示例，自动设置 PYTHONPATH。下方仅列出第一题对应的官方命令，运行完整流程时无需重复执行。手动复现该命令时，工作目录为 packages/energy-expert，且需先设置模块路径。

```text
python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models SeasonalNaive AutoRidge --h 96 --step 96 --season-length 96 --num-samples 3 --top-k 2 --plot --output ../../PV-Final/q1
```

q1/selection.json 记录时间边界和配置。validation_scores.csv 按创建顺序写入，按 mae 升序得到排名。test_scores.csv 只含首名，两个模型及附加集成结果见 test_comparison_scores.csv。训练内三次搜索有一次返回无穷大，最终选中有限得分的第三次。两模型的测试 MAE 分别为 0.3727 和 0.3504。

### 第二题

pvod.py 使用同一官方评测函数补充 DirectRidge 和 WeatherForest，两者固定超参数。compare.py 核对四个模型的目标时刻和真值，按相邻两日的实测辐照度差异做事后分组。小变化组季节朴素法最优，大变化组随机森林最优。场景标签没有参与预测。

- q2/ 保存新增模型的原始输出。两轮框架自动生成的集成结果不作为单模型加入比较。
- results/weather.csv 按场景汇总。results/window_mae.csv 记录每个起报时刻的 MAE。
- results/worst.csv 是四种方法平均 MAE 最大的窗口，供报告图 2 和图 5 使用。results/weather_windows.csv 给出逐窗口的辐照度变化和模型误差。

### 第三题

fit(train) 在训练集内建立相似日库，分站拟合辐照度与温度到功率的转换关系。predict(models, history, forecast) 只读取当前样本，按次日预报顺序一次性返回 96 个 MW 值。历史窗包含 7 天，选定版本只对最近一天的实测强度赋予直接权重。无穷大带宽表示该项不参与距离计算。

- search.py 采用扩展训练集，前五轮共 615 个开发站日，比较 135 个配置。q3/search.csv 中带宽编号 1、均值权重 0、预报曲线权重 0.85 最优。
- validate.py 在相同样本上比较两种基线与相似日法及其变体。q3/scores.csv 为各站日的 nMAE（百分数），q3/predictions.csv 为逐点预测（MW）。days=333 对应教师默认验证，其余 90 个站日为开发子集，和搜索样本有重合。
- full 为提交算法，ridge 为原程序，naive 为前日同刻基线，no_history 去掉昨日实测强度，no_roughness 去掉预报粗糙度，week 加入七日均值，add_variation 加入昨日实测曲线粗糙度。
- figures.py 计算日强度自相关与分轮汇总，并生成报告中的九幅图。
- diagnostics.py 补充三幅图。图 3 比较各预测步的误差，图 6 检查辐照度与功率偏差的关系，图 11 检查验证结果对场站和日期的敏感性。相应数据见 results/lead_blocks.csv、error_bins.csv、sensitivity.csv。

参考来源包括明月·万象项目路线 B，以及 Breiman（2001）的 [Random Forests](https://doi.org/10.1023/A:1010933404324)。具体借鉴内容与个人分工见报告。
