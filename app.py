"""交互网页：streamlit run app.py"""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from zif8ml.data import ROOT, load_clean
from zif8ml.model import Predictor

BLUE, INK, MUTED = "#257de0", "#191919", "#666666"
SALTS = {"硝酸锌": "Nitrate", "醋酸锌": "Acetate", "卤化锌 (Cl/Br/I)": "Halide", "其他": "Other"}
SOLVENTS = {"甲醇": "Methanol", "水": "Water", "其他 (DMF、乙醇等)": "Other"}
MODULATORS = {"不加": "None", "羧酸盐（甲酸钠、醋酸钠）": "Carboxylate",
              "胺 / 碱（正丁胺、三乙胺、氨水等）": "Amine/base",
              "表面活性剂 / 聚合物（CTAB、PVP 等）": "Surfactant/polymer", "其他": "Other"}
STIRRING = {"全程搅拌": 2, "仅开始时搅拌": 1, "静置": 0}
MORPHOLOGY = {"Faceted": "规整多面体", "Poor-faceted": "欠规整多面体",
              "Quasispherical": "准球形", "Aggregated": "团聚"}
VARIABLES = {"配体/锌 摩尔比": "ligand_zn_ratio", "温度 (°C)": "temperature_C",
             "反应时间 (min)": "time_min", "锌浓度 (mM)": "zn_conc_mM"}

st.set_page_config(page_title="ZIF-8 合成预测", page_icon="🔷", layout="wide")


@st.cache_resource(show_spinner="正在训练模型…")
def get_predictor():
    return Predictor(load_clean())


@st.cache_data
def get_json(name):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def size_text(nm):
    return f"{nm:.0f} nm" if nm < 1000 else f"{nm / 1000:.1f} µm"


def swapped(d):
    return {v: k for k, v in d.items()}


def curve(x, y, title, log_x, log_y, hover, current, y_range=None):
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", line=dict(color=BLUE, width=2),
                               hovertemplate=hover))
    fig.add_vline(x=current, line=dict(color=MUTED, width=1.5, dash="6px,4px"))
    # On log axes Plotly expects annotation positions and ranges as log10 values.
    axis = np.log10 if log_x else float
    fig.add_annotation(x=axis(current), y=1, yref="paper", text="当前条件", showarrow=False,
                       xanchor="left", xshift=4, font_color=MUTED)
    lo, hi = axis(min(x[0], current)), axis(max(x[-1], current))
    pad = 0.04 * (hi - lo)
    fig.update_layout(title=dict(text=title, font_size=15), height=300, showlegend=False,
                      hovermode="x unified", margin=dict(l=10, r=10, t=50, b=10))
    fig.update_xaxes(type="log" if log_x else "linear", showgrid=False,
                     range=[lo - pad, hi + pad])
    fig.update_yaxes(type="log" if log_y else "linear", range=y_range)
    return fig


predictor = get_predictor()
metrics = get_json("metrics.json")
half = metrics["size_interval80_log10"]

st.title("ZIF-8 合成条件 → 粒径与形貌")
st.caption(f"用 {metrics['data']['papers']} 篇文献中的 {metrics['data']['rows']} 次合成训练。"
           "输入实验条件，预测颗粒大小，以及能否得到规整多面体晶体。")

with st.sidebar:
    st.header("合成条件")
    salt = st.selectbox("锌盐", SALTS)
    solvent = st.selectbox("溶剂", SOLVENTS)
    zinc = st.number_input("锌盐用量 (mmol)", 0.05, 100.0, 1.0, 0.1)
    ligand = st.number_input("2-甲基咪唑用量 (mmol)", 0.05, 1000.0, 8.0, 0.5)
    volume = st.number_input("溶剂总体积 (mL)", 1.0, 2000.0, 40.0, 5.0)
    temperature = st.slider("温度 (°C)", -15, 150, 25)
    time_label = st.select_slider(
        "反应时间", ["1 min", "5 min", "15 min", "30 min", "1 h", "2 h", "4 h", "6 h",
                  "12 h", "24 h", "48 h"], "1 h")
    stirring = st.radio("搅拌", STIRRING)
    modulator = st.selectbox("调节剂", MODULATORS)
    dose = 0.0
    if MODULATORS[modulator] != "None":
        dose = st.number_input("调节剂用量 (mmol)", 0.001, 1000.0, 1.0, 0.5, format="%.3f")

value, unit = time_label.split()
conditions = pd.DataFrame([{
    "zinc_salt": SALTS[salt], "solvent_class": SOLVENTS[solvent],
    "modulator": MODULATORS[modulator], "ligand_zn_ratio": ligand / zinc,
    "zn_conc_mM": zinc / volume * 1000, "modulator_zn_ratio": dose / zinc,
    "temperature_C": float(temperature), "time_min": int(value) * (60.0 if unit == "h" else 1.0),
    "stirring": float(STIRRING[stirring]),
}])
now = conditions.iloc[0]

result = predictor.predict(conditions).iloc[0]
near = predictor.neighbours(conditions)
size = 10 ** result["log_size"]

tab_predict, tab_model, tab_about = st.tabs(["预测", "模型表现", "数据与局限"])

with tab_predict:
    a, b, c = st.columns(3)
    a.metric("预测粒径", size_text(size))
    a.caption(f"80% 区间：{size_text(size / 10 ** half)} – {size_text(size * 10 ** half)}")
    b.metric("规整多面体的可能性", f"{result['p_faceted']:.0%}")
    b.caption("相对于欠规整、准球形或团聚")
    c.metric("配体 / 锌 · 锌浓度", f"{now['ligand_zn_ratio']:.3g} · {now['zn_conc_mM']:.0f} mM")
    c.caption("由左侧用量换算")

    if near["distance"].iloc[0] > predictor.novelty_threshold:
        st.warning("这组条件和已有文献差别较大，属于外推，预测不可靠。", icon="⚠️")

    st.subheader("改变一个条件会怎样")
    label = st.selectbox("选择变量", VARIABLES, label_visibility="collapsed")
    col = VARIABLES[label]
    log_x = col != "temperature_C"
    lo, hi = predictor.df[col].quantile([0.02, 0.98])
    grid = np.geomspace(lo, hi, 60) if log_x else np.linspace(lo, hi, 60)
    sweep = predictor.predict(pd.concat([conditions] * len(grid), ignore_index=True)
                              .assign(**{col: grid}))
    left, right = st.columns(2)
    left.plotly_chart(curve(grid, 10 ** sweep["log_size"], "预测粒径 (nm)", log_x, True,
                            "%{y:.0f} nm<extra></extra>", now[col]), width="stretch")
    right.plotly_chart(curve(grid, sweep["p_faceted"], "规整多面体的可能性", log_x, False,
                             "%{y:.0%}<extra></extra>", now[col], [0, 1])
                       .update_yaxes(tickformat=".0%"), width="stretch")
    st.caption("这是模型在其他条件不变时的输出，反映文献中的统计关系，不等于因果关系。")

    st.subheader("条件最接近的文献实验")
    st.dataframe(pd.DataFrame({
        "文献": "https://doi.org/" + near["doi"],
        "溶剂": near["solvent"], "锌盐": near["zinc_salt"].map(swapped(SALTS)),
        "配体/锌": near["ligand_zn_ratio"].round(1), "锌浓度 (mM)": near["zn_conc_mM"].round(0),
        "温度 (°C)": near["temperature_C"], "时间 (min)": near["time_min"],
        "调节剂": near["modulator_name"].replace("-", "无"),
        "实测粒径 (nm)": near["size_nm"], "实测形貌": near["morphology"].map(MORPHOLOGY),
    }), hide_index=True, width="stretch", column_config={
        "文献": st.column_config.LinkColumn(display_text=r"https://doi\.org/(.*)")})

with tab_model:
    s = metrics["scores"]["size"][metrics["final_models"]["size"]]
    f = metrics["scores"]["facet"][metrics["final_models"]["facet"]]
    ci = metrics["paper_bootstrap_95ci"]
    st.markdown("以下成绩都按**论文**划分训练集和测试集：测试用的论文，模型完全没见过。")
    a, b, c = st.columns(3)
    a.metric("粒径 R²（对数）", f"{s['grouped']['r2'][0]:.2f}")
    a.caption(f"95% 区间 {ci['size_r2'][0]:.2f} – {ci['size_r2'][1]:.2f}")
    b.metric("粒径误差在 2 倍以内", f"{s['grouped']['within_2x'][0]:.0%}")
    b.caption(f"只猜中位数：{metrics['scores']['size']['Baseline (median)']['grouped']['within_2x'][0]:.0%}")
    c.metric("规整多面体 ROC AUC", f"{f['grouped']['roc_auc'][0]:.2f}")
    c.caption(f"95% 区间 {ci['facet_roc_auc'][0]:.2f} – {ci['facet_roc_auc'][1]:.2f}；随机猜为 0.50")
    figures = ROOT / "reports" / "figures"
    left, right = st.columns([2, 3])
    left.image(figures / "size_parity.png")
    right.image(figures / "feature_importance.png")
    right.image(figures / "validation_comparison.png")

with tab_about:
    st.markdown(f"""
**数据**　[ZIF-8 文献合成数据集](https://doi.org/10.5281/zenodo.8153451)（CC BY 4.0），
收录 2006–2021 年发表的合成实验。清洗后保留 {metrics['data']['rows']} 条。

**局限**
- 数据量小，且不同实验室的测量方法和记录习惯不同。粒径的 80% 预测区间约为预测值的
  1/{10 ** half:.1f} 到 {10 ** half:.1f} 倍，适合估计数量级，不能代替实验。
- 形貌只能判断“是否为规整多面体”。直接分四类的效果较差
  （宏平均 F1 = {metrics['four_class_macro_f1']:.2f}），所以没有采用。
- 水相中的配体效应被模型低估：同一篇论文内的对照实验显示，配体越多颗粒越小，
  但跨论文训练的模型没有学到。
- 只适用于 ZIF-8，不能推广到其他 MOF。
""")
