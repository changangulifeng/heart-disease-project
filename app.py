
from pathlib import Path
import streamlit as st
import pandas as pd

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="心脏病数据分析平台",
    page_icon="❤️",
    layout="wide"
)

st.title("心脏病数据分析与分类预测平台")

st.caption(
    "基于 UCI Heart Disease Cleveland 数据集"
)

df = pd.read_csv(BASE / "heart_disease_clean.csv")

metrics = pd.read_csv(BASE / "model_performance.csv")

page = st.sidebar.radio(
    "功能导航",
    [
        "数据概览",
        "统计分析",
        "模型评估",
        "样本预测展示"
    ]
)

st.sidebar.info(
    "本项目仅用于课程研究，不作为临床诊断工具。"
)

if page == "数据概览":

    st.header("数据库基本情况")

    a, b, c = st.columns(3)

    a.metric("有效样本数量", len(df))

    b.metric("特征数量", df.shape[1] - 1)

    c.metric(
        "存在病变比例",
        f"{df['target'].mean():.1%}"
    )

    st.image(str(BASE / "class_distribution.png"))

    st.subheader("数据预览")

    st.dataframe(df)

    st.download_button(
        "下载清洗后的数据",
        data=df.to_csv(index=False),
        file_name="heart_disease_clean.csv",
        mime="text/csv"
    )

elif page == "统计分析":

    st.header("医学统计分析结果")

    st.subheader("组间差异分析")

    st.dataframe(
        pd.read_csv(BASE / "statistical_tests.csv")
    )

    st.image(str(BASE / "boxplots.png"))

    st.image(str(BASE / "age_distribution.png"))

    st.image(str(BASE / "chest_pain.png"))

    st.subheader("相关性分析")

    st.image(str(BASE / "correlation.png"))

elif page == "模型评估":

    st.header("机器学习模型性能比较")

    cv = pd.read_csv(BASE / "cross_validation.csv")

    st.write(
        "交叉验证选出的最佳模型：",
        cv.iloc[0]["Model"]
    )

    st.subheader("交叉验证结果")
    st.dataframe(cv.round(4))

    st.subheader("独立测试集结果")
    st.dataframe(metrics.round(4))

    st.image(str(BASE / "roc_curve.png"))

    st.image(str(BASE / "confusion_matrices.png"))

    st.image(str(BASE / "model_comparison.png"))

elif page == "样本预测展示":

    st.header("测试集样本预测结果展示")

    st.warning(
        "此功能展示公开测试样本的预先计算结果，"
        "不接受真实患者信息，也不是临床诊断工具。"
    )

    predictions = pd.read_csv(
        BASE / "test_predictions.csv"
    )

    model_name = st.selectbox(
        "选择模型",
        predictions["Model"].unique()
    )

    sample_id = st.selectbox(
        "选择测试集样本编号",
        sorted(predictions["Sample_ID"].unique())
    )

    row = predictions[
        (predictions["Model"] == model_name) &
        (predictions["Sample_ID"] == sample_id)
    ].iloc[0]

    features = row.drop(
        [
            "Sample_ID", "Actual",
            "Prediction", "Probability", "Model"
        ]
    )

    st.subheader("样本特征")

    st.dataframe(features.to_frame("Value"))

    if st.button("查看预测结果"):

        actual = "存在病变" if row["Actual"] == 1 else "无病变"

        predicted = (
            "存在病变"
            if row["Prediction"] == 1
            else "无病变"
        )

        a, b, c = st.columns(3)

        a.metric("实际类别", actual)
        b.metric("预测类别", predicted)

        c.metric(
            "模型输出的阳性类别概率",
            f"{row['Probability']:.1%}"
        )
