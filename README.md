# ZIF-8 合成条件 → 粒径与形貌

用机器学习从文献合成条件预测 ZIF-8（一种常见 MOF）的颗粒大小，以及能否得到规整的多面体晶体，并附带交互网页。

*Predict ZIF-8 particle size and crystal faceting from synthesis conditions, using 240 literature reactions and paper-grouped validation.*

![网页截图](reports/figures/app.png)

## 结果

所有成绩都按**论文**划分训练集和测试集，测试论文的数据在训练时完全没有出现。

| 任务 | 模型 | 成绩 | 95% 区间 | 基线 |
|---|---|---|---|---|
| 粒径（对数） | 随机森林 | R² = 0.50，51% 的预测误差在 2 倍以内 | R² 0.28 – 0.65 | 猜中位数：34% 在 2 倍以内 |
| 是否为规整多面体 | 逻辑回归 | ROC AUC = 0.80 | 0.70 – 0.89 | 随机猜：0.50 |

<img src="reports/figures/size_parity.png" width="480">

## 三个发现

**1. 配体/锌比是影响粒径和形貌的首要因素。** 粒径其次受溶剂和温度影响。

![特征重要性](reports/figures/feature_importance.png)

**2. 同一篇论文内，配体越多颗粒越小。** 只看其他条件完全相同的实验对，8 篇论文中有 7 篇符合这一趋势。这与“过量配体加快成核，颗粒更多更小”的常见解释一致。在跨论文训练的模型里，这一趋势在甲醇中明显，在水中几乎看不到（[见图](reports/figures/ligand_ratio_response.png)），说明混合不同实验室的数据会掩盖真实规律。

<img src="reports/figures/within_paper_ligand.png" width="480">

**3. 随机划分数据会高估效果。** 同一篇论文的实验彼此相似，随机划分会让模型“见过答案”：粒径 R² 从 0.50 虚高到 0.69。

![两种验证方式对比](reports/figures/validation_comparison.png)

## 运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

重新生成全部结果：

```bash
python -m scripts.train          # 验证所有模型，约 1 分钟
python -m scripts.within_paper   # 论文内对照分析
python -m scripts.figures        # 重新画图
pytest                           # 测试
```

## 数据清洗

原始数据有 254 条，清洗后保留 240 条（75 篇论文）。规则都写在 [`zif8ml/data.py`](zif8ml/data.py) 中：

- 删除 7 条重复记录（同一篇论文以两个编号录入）。
- 删除 7 条自相矛盾的记录（摩尔比与所列用量相差超过 25%）。
- 粒径只用 SEM/TEM 数据。粒径为 0 或双峰的记录视为缺失。
- 合并拼写不同的形貌标签；6 条 “Random” 形貌不属于原作者定义的类别，视为缺失。
- 室温记为 25 °C；以 % w/w 给出的表面活性剂用量按水溶液换算为摩尔数。

## 局限

- **精度有限。** 粒径的 80% 预测区间约为预测值的 1/3.9 到 3.9 倍，适合估计数量级，不能代替实验。
- **形貌只做二分类。** 我先试了四分类（规整、欠规整、准球形、团聚），宏平均 F1 只有 0.35；又试了“有无晶面”，AUC 约 0.63；最后选了效果最好的“是否规整”。模型也是按同一套验证成绩选的，所以上表成绩略偏乐观。
- **相关不等于因果。** 特征重要性反映的是文献中的统计关系。
- **只适用于 ZIF-8**，不能推广到其他 MOF。

## 项目结构

```
app.py               交互网页
zif8ml/data.py       数据清洗
zif8ml/model.py      特征、模型、按论文分组的验证
scripts/             训练、论文内对照、画图
data/raw/            原始数据
reports/             指标与图表
tests/               测试
```

## 数据来源与许可

数据来自 Zenodo：[Dataset of reported synthetic conditions for ZIF-8 since 2006](https://doi.org/10.5281/zenodo.8153451)（CC BY 4.0），`data/raw/` 中的文件未作修改。对应论文为 [Unified Roadmap for ZIF-8 Nucleation and Growth](https://pmc.ncbi.nlm.nih.gov/articles/PMC11171283/)（*Chem. Mater.* 2024），其中已有对该数据的机器学习分析；本项目是独立的重新分析，重点放在按论文分组的验证和交互展示上。

代码使用 [MIT 许可](LICENSE)。
