import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime, timedelta
import matplotlib.pyplot as plt 
import joblib 

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier

# ===================== 全局配置 =====================
st.set_page_config(
    page_title="银行App运营驾驶舱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 【配色方案】采用“海洋清风”色系和中文配置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS'] # 解决中文乱码
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示问题

OCEAN_SEQUENCE = ["#51999F", "#4198AC", "#7BC0CD", "#DBCB92", "#ECB66C", "#EA9E58", "#ED8D5A", "#BFDFD2"]
COLOR_PALETTE = {
    "primary": "#4198AC",    # 蓝绿（主色）
    "secondary": "#EA9E58",  # 橙色（辅助色）
    "success": "#51999F",    # 深绿/蓝绿（成功色）
    "danger": "#ED8D5A",     # 暖橙（警示色，高风险）
    "neutral": "#BFDFD2"     # 浅绿 (背景/中性色)
}

# ===================== 数据加载、分群与模型训练 (修复流失模型) =====================
@st.cache_data(ttl=3600)
def load_and_preprocess_data():
    """模拟银行App用户数据加载、K-Means分群与流失预警模型训练"""
    np.random.seed(42)
    n_users = 10000
    
    # 基础用户信息 & 行为数据生成 (与之前相同)
    user_ids = [f"U{str(i).zfill(6)}" for i in range(n_users)]
    registration_dates = pd.date_range(start="2023-01-01", end="2023-12-31", periods=n_users)
    genders = np.random.choice(["男", "女"], size=n_users, p=[0.55, 0.45])
    ages = np.random.randint(18, 70, size=n_users)
    age_segments = pd.cut(ages, bins=[17, 30, 45, 60, 70], labels=["18-30岁", "31-45岁", "46-60岁", "60岁以上"])
    incomes = np.random.lognormal(10, 0.5, n_users).astype(int)
    channels = np.random.choice(["应用商店", "官网", "线下推广", "社交媒体", "朋友推荐"], size=n_users, p=[0.3, 0.1, 0.2, 0.2, 0.2])
    dau = np.random.randint(0, 31, size=n_users)
    mau = np.where(dau > 0, 1, 0)
    first_day_active = np.random.choice([0, 1], size=n_users, p=[0.3, 0.7])
    transfer_usage = np.random.choice([0, 1], size=n_users, p=[0.3, 0.7])
    finance_usage = np.random.choice([0, 1], size=n_users, p=[0.7, 0.3])
    payment_usage = np.random.choice([0, 1], size=n_users, p=[0.4, 0.6])
    credit_usage = np.random.choice([0, 1], size=n_users, p=[0.6, 0.4])
    loan_usage = np.random.choice([0, 1], size=n_users, p=[0.85, 0.15])
    day7_retained = np.random.choice([0, 1], size=n_users, p=[0.4, 0.6])
    day30_retained = np.random.choice([0, 1], size=n_users, p=[0.55, 0.45])
    first_invest = np.random.choice([0, 1], size=n_users, p=[0.8, 0.2])
    product_count = np.random.randint(0, 5, size=n_users)
    aum = np.where(
        first_invest == 1, 
        np.random.lognormal(10, 0.8, size=n_users).astype(int), 
        np.random.lognormal(8, 0.5, size=n_users).astype(int)
    )
    
    df = pd.DataFrame({
        "用户ID": user_ids, "注册日期": registration_dates, "性别": genders, "年龄": ages,
        "年龄分段": age_segments, "月收入": incomes, "注册渠道": channels,
        "月活跃天数": dau, "是否月活跃": mau, "首日是否活跃": first_day_active,
        "使用转账功能": transfer_usage, "使用理财功能": finance_usage, "使用缴费功能": payment_usage,
        "使用信用卡功能": credit_usage, "使用贷款功能": loan_usage,
        "7日留存": day7_retained, "30日留存": day30_retained,
        "是否首次投资": first_invest, "持有产品数": product_count, "管理资产(AUM)": aum
    })
    
    # 【K-Means 客户分群】 (保持不变)
    clustering_features = ['月活跃天数', '管理资产(AUM)', '持有产品数']
    X_cluster = df[clustering_features].copy()
    scaler_cluster = StandardScaler()
    X_scaled_cluster = scaler_cluster.fit_transform(X_cluster)
    K = 4
    kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled_cluster)
    
    cluster_centers_df = pd.DataFrame(
        scaler_cluster.inverse_transform(kmeans.cluster_centers_), columns=clustering_features
    )
    max_aum = df['管理资产(AUM)'].max()
    cluster_centers_df['Value_Score'] = (
        cluster_centers_df['管理资产(AUM)'] / max_aum + cluster_centers_df['月活跃天数'] / 30
    )
    cluster_centers_df = cluster_centers_df.sort_values(by='Value_Score', ascending=False).reset_index()
    
    mapping = {
        cluster_centers_df.loc[0, 'index']: "忠诚/高价值客户",
        cluster_centers_df.loc[1, 'index']: "潜力/成长客户",
        cluster_centers_df.loc[2, 'index']: "新注册/一般客户",
        cluster_centers_df.loc[3, 'index']: "低价值/沉睡客户"
    }
    df['客户分群'] = df['Cluster'].map(mapping)
    
    # 简易价值等级分箱 (用于旧的KPI和筛选)
    quantiles_aum = df["管理资产(AUM)"].quantile([0, 0.3, 0.7, 1.0]).unique()
    if len(quantiles_aum) < 4: quantiles_aum = np.linspace(df["管理资产(AUM)"].min(), df["管理资产(AUM)"].max(), 4)
    df["用户价值等级"] = pd.cut(df["管理资产(AUM)"], bins=quantiles_aum,
                             labels=["低价值客户", "中价值客户", "高价值客户"], include_lowest=True, duplicates="drop").fillna("中价值客户")
    
    quantiles_dau = df["月活跃天数"].quantile([0, 0.3, 0.7, 1.0]).unique()
    if len(quantiles_dau) < 4: quantiles_dau = np.linspace(df["月活跃天数"].min(), df["月活跃天数"].max(), 4)
    df["活跃度"] = pd.cut(df["月活跃天数"], bins=quantiles_dau,
                          labels=["低活跃", "中活跃", "高活跃"], include_lowest=True, duplicates="drop").fillna("中活跃")


    # ==================== 【流失预警模型：基于银行App数据的训练】 ====================
    # 1. 模拟目标变量 (是否流失 - 修复后的随机概率模拟)
    is_low_activity = (df['月活跃天数'] <= 5).astype(int)
    is_low_aum = (df['管理资产(AUM)'] < df['管理资产(AUM)'].quantile(0.1)).astype(int) 
    is_inactive_finance = (df['使用理财功能'] == 0).astype(int)
    is_not_retained = (1 - df['30日留存']).astype(int)
    
    df['Churn_Score'] = (
        is_low_activity * 3 + 
        is_low_aum * 5 + 
        is_inactive_finance * 2 +
        is_not_retained * 2
    )
    
    base_prob = 0.05
    scaled_prob = base_prob + (df['Churn_Score'] / 12) * 0.45 
    
    n_users = df.shape[0]
    df['是否流失'] = np.random.binomial(1, scaled_prob, n_users)
    df = df.drop(columns=['Churn_Score'])

    # 2. 特征工程：定义用于分类预测的特征 
    numerical_features = ['年龄', '月收入', '月活跃天数', '持有产品数', '管理资产(AUM)']
    categorical_features = ['性别', '年龄分段', '注册渠道', '客户分群', '使用转账功能', '使用缴费功能', '使用贷款功能', '使用信用卡功能']
    all_features = numerical_features + categorical_features
    
    X = df[all_features]
    y = df['是否流失']
    
    # 创建预处理器：标准化数值特征，独热编码分类特征
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )
    
    # 3. 训练模型 (随机森林)
    X_processed = preprocessor.fit_transform(X)
    
    model = RandomForestClassifier(n_estimators=100, max_depth=7, random_state=42, class_weight='balanced')
    model.fit(X_processed, y)
    
    # 4. 预测流失概率
    df['流失概率'] = model.predict_proba(X_processed)[:, 1]
    
    # 5. 定义流失风险等级
    bins = [0, 0.3, 0.6, 1.0] 
    labels = ["低风险", "中风险", "高风险"] 
    df['流失风险等级'] = pd.cut(df['流失概率'], bins=bins, labels=labels, right=False).fillna("低风险")
    # 在 load_and_preprocess_data 函数内部，流失模型训练之后增加：

    return df, model, preprocessor 

    
# ===================== 辅助函数（保持不变） =====================

def calculate_kpi_metrics(df):
    """计算核心KPI指标"""
    if df is None or df.empty:
        return {k: 0 for k in ["总用户数", "月活跃用户数(MAU)", "日均活跃用户数(DAU)", "本月新增用户数", "首日活跃率", "7日留存率", "30日留存率", "首投转化率", "平均AUM(元)", "高价值客户占比", "转账功能使用率", "理财功能使用率", "缴费功能使用率", "功能平均使用率"]}
    
    total_users = df["用户ID"].nunique()
    latest_month = df["注册日期"].max().to_period("M")
    new_users = df[df["注册日期"].dt.to_period("M") == latest_month]["用户ID"].nunique()
    first_day_active_rate = df["首日是否活跃"].mean() * 100
    mau = df[df["是否月活跃"] == 1]["用户ID"].nunique()
    dau = round(mau / 30, 2)
    transfer_rate = df["使用转账功能"].mean() * 100
    finance_rate = df["使用理财功能"].mean() * 100
    payment_rate = df["使用缴费功能"].mean() * 100
    avg_function_usage = (transfer_rate + finance_rate + payment_rate) / 3
    day7_retention = df["7日留存"].mean() * 100
    day30_retention = df["30日留存"].mean() * 100
    first_invest_rate = df["是否首次投资"].mean() * 100
    avg_aum = df["管理资产(AUM)"].mean()
    high_value_rate = (df["用户价值等级"] == "高价值客户").mean() * 100
    
    return {
        "总用户数": total_users, "月活跃用户数(MAU)": mau, "日均活跃用户数(DAU)": dau, "本月新增用户数": new_users,
        "首日活跃率": round(first_day_active_rate, 2), "7日留存率": round(day7_retention, 2), "30日留存率": round(day30_retention, 2),
        "首投转化率": round(first_invest_rate, 2), "平均AUM(元)": round(avg_aum, 2), "高价值客户占比": round(high_value_rate, 2),
        "转账功能使用率": round(transfer_rate, 2), "理财功能使用率": round(finance_rate, 2),
        "缴费功能使用率": round(payment_rate, 2), "功能平均使用率": round(avg_function_usage, 2)
    }

def create_sidebar_filters(df):
    """创建数据筛选器"""
    if df is None or df.empty:
        st.sidebar.warning("⚠️ 无有效数据，筛选器不可用")
        return {}
    st.sidebar.header("🔍 数据筛选")
    st.sidebar.divider()
    st.sidebar.subheader("时间范围")
    min_date = df["注册日期"].min()
    max_date = df["注册日期"].max()
    date_range = st.sidebar.date_input("注册日期范围", value=[min_date, max_date], min_value=min_date, max_value=max_date)
    st.sidebar.subheader("客户特征")
    gender_filter = st.sidebar.multiselect("性别", options=df["性别"].unique(), default=df["性别"].unique())
    age_filter = st.sidebar.multiselect("年龄分段", options=df["年龄分段"].unique(), default=df["年龄分段"].unique())
    value_filter = st.sidebar.multiselect("用户价值等级", options=df["用户价值等级"].unique(), default=df["用户价值等级"].unique())
    st.sidebar.subheader("渠道筛选")
    channel_filter = st.sidebar.multiselect("注册渠道", options=df["注册渠道"].unique(), default=df["注册渠道"].unique())
    st.sidebar.subheader("聚类分群")
    cluster_filter = st.sidebar.multiselect("客户分群 (K-Means)", options=df["客户分群"].unique(), default=df["客户分群"].unique())
    
    st.sidebar.subheader("流失风险")
    risk_filter = st.sidebar.multiselect(
        "流失风险等级",
        options=df["流失风险等级"].unique(),
        default=df["流失风险等级"].unique()
    )
    
    return {
        "date_range": [pd.to_datetime(d) for d in date_range], "gender": gender_filter, "age": age_filter,
        "value_level": value_filter, "channel": channel_filter, "cluster": cluster_filter, "risk": risk_filter
    }

def filter_data(df, filters):
    """根据筛选条件过滤数据"""
    if df is None or df.empty or not filters:
        return df
    try:
        filtered_df = df[
            (df["注册日期"] >= filters["date_range"][0]) & (df["注册日期"] <= filters["date_range"][1]) &
            (df["性别"].isin(filters["gender"])) & (df["年龄分段"].isin(filters["age"])) &
            (df["用户价值等级"].isin(filters["value_level"])) & (df["注册渠道"].isin(filters["channel"])) &
            (df["客户分群"].isin(filters["cluster"])) &
            (df["流失风险等级"].isin(filters["risk"])) 
        ]
        st.sidebar.success(f"✅ 筛选后：{filtered_df.shape[0]}位用户")
        return filtered_df if not filtered_df.empty else df
    except Exception as e:
        st.error(f"❌ 筛选失败，使用全量数据：{str(e)[:80]}")
        return df
        
def analyze_customer_segments(df):
    """客户分群分析"""
    st.subheader("👥 客户分群分析 (基于 K-Means 聚类)")
    col1, col2 = st.columns(2)
    with col1:
        segment_dist = df["客户分群"].value_counts().sort_index()
        fig = px.pie(values=segment_dist.values, names=segment_dist.index, color=segment_dist.index, color_discrete_sequence=OCEAN_SEQUENCE, title="客户分群分布")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        segment_aum = df.groupby("客户分群")["管理资产(AUM)"].mean().sort_values()
        fig = px.bar(x=segment_aum.values, y=segment_aum.index, orientation="h", color=segment_aum.values, color_continuous_scale=[COLOR_PALETTE["neutral"], COLOR_PALETTE["primary"]], title="各分群平均AUM")
        fig.update_xaxes(title="平均管理资产(元)")
        fig.update_yaxes(title="客户分群")
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("分群行为特征对比")
    segment_behavior = df.groupby("客户分群").agg({"月活跃天数": "mean", "持有产品数": "mean", "30日留存": "mean"}).reset_index()
    fig = px.bar(segment_behavior, x="客户分群", y=["月活跃天数", "持有产品数", "30日留存"], barmode="group", title="分群行为特征对比", color_discrete_map={"月活跃天数": COLOR_PALETTE["primary"], "持有产品数": COLOR_PALETTE["secondary"], "30日留存": COLOR_PALETTE["success"]})
    fig.update_xaxes(title="客户分群")
    fig.update_yaxes(title="数值")
    fig.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

# =================================================
# 核心逻辑：精准营销策略应用（整合您的业务逻辑）
# =================================================
def apply_precision_marketing_strategy(df: pd.DataFrame) -> pd.DataFrame:
    """
    根据流失风险等级和用户价值等级，应用精准营销策略。
    使用您的业务分层逻辑。
    """
    
    # ---------- 精准营销策略（基于您的业务逻辑） ----------
    def marketing_strategy(row):
        risk = row["流失风险等级"]
        value = row["用户价值等级"] 
        
        # 您的代码逻辑（适配 Streamlit 的列名）
        if risk == "高风险" and value == "高价值客户":
            return "专属客户经理 + 高端理财 + 手续费减免 (重点挽留)"
        elif risk == "高风险" and value == "中价值客户":
            return "定制理财推荐 + 续保优惠 (效率挽留)"
        elif risk == "高风险" and value == "低价值客户":
            return "促活激励 + 简单任务引导 (低成本促活)"
        elif risk == "中风险" and value == "高价值客户":
            return "客户关怀回访 + 增值服务 (预防性关怀)"
        elif risk == "中风险":
            return "产品提醒 + 满减优惠 (日常促活)"
        else:
            return "常规维护 (保持连接)"

    df["precision_marketing_action"] = df.apply(marketing_strategy, axis=1)

    return df

def apply_marketing_response_and_product(df: pd.DataFrame) -> pd.DataFrame:
    """
    补充两个字段：
    - 营销响应率
    - 推荐产品
    """
    df = df.copy()

    # ===== 营销响应率（0~1 概率）=====
    df["营销响应率"] = (
        0.4 * (df["月活跃天数"] / 30) +
        0.3 * (df["持有产品数"].max() - df["持有产品数"]) / df["持有产品数"].max() +
        0.3 * (df["管理资产(AUM)"] / df["管理资产(AUM)"].max())
    ).clip(0, 1)

    # ===== 推荐产品（交叉销售）=====
    def recommend_product(row):
        if row["管理资产(AUM)"] > 150000 and row["使用理财功能"] == 0:
            return "高端理财产品"
        elif row["使用信用卡功能"] == 0:
            return "信用卡分期产品"
        elif row["使用贷款功能"] == 0 and row["月收入"] > 12000:
            return "消费信贷产品"
        else:
            return "积分权益/基础服务"

    df["推荐产品"] = df.apply(recommend_product, axis=1)

    return df


# ===================== 仪表盘主体 =====================
def build_dashboard():
    st.title("📱 银行App运营驾驶舱")
    st.caption("围绕拉新·促活·留存·转化·精准营销的全链路运营监控")
    st.divider()
    
    # 1. 加载数据、训练模型
    data_result = load_and_preprocess_data()
    df, model, preprocessor = data_result 
    
    if df is None:
        st.info("💡 请先解决数据加载问题")
        st.stop()
    
    # 2. 创建筛选器
    filters = create_sidebar_filters(df)
    filtered_df = filter_data(df, filters)
    kpi_metrics = calculate_kpi_metrics(filtered_df)
    
    # 3. 核心KPI卡片
    st.subheader("🎯 核心运营指标")
    row1_cols = st.columns(4)
    with row1_cols[0]: st.metric("总用户数", f"{kpi_metrics['总用户数']:,}")
    with row1_cols[1]: st.metric("月活跃用户数(MAU)", f"{kpi_metrics['月活跃用户数(MAU)']:,}")
    with row1_cols[2]: st.metric("日均活跃用户数(DAU)", f"{kpi_metrics['日均活跃用户数(DAU)']:,}")
    with row1_cols[3]: st.metric("本月新增用户数", f"{kpi_metrics['本月新增用户数']:,}")
    row2_cols = st.columns(4)
    with row2_cols[0]: st.metric("首日活跃率", f"{kpi_metrics['首日活跃率']}%")
    with row2_cols[1]: st.metric("7日留存率", f"{kpi_metrics['7日留存率']}%")
    with row2_cols[2]: st.metric("30日留存率", f"{kpi_metrics['30日留存率']}%")
    with row2_cols[3]: st.metric("首投转化率", f"{kpi_metrics['首投转化率']}%")
    row3_cols = st.columns(4)
    with row3_cols[0]: st.metric("平均AUM", f"¥{kpi_metrics['平均AUM(元)']:,.0f}")
    with row3_cols[1]: st.metric("高价值客户占比", f"{kpi_metrics['高价值客户占比']}%")
    with row3_cols[2]: st.metric("功能平均使用率", f"{kpi_metrics['功能平均使用率']}%")
    with row3_cols[3]: st.metric("理财功能使用率", f"{kpi_metrics['理财功能使用率']}%")

    st.divider()
    
    # 4. 标签页导航 (新增“精准营销”)
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        ["拉新分析", "促活分析", "留存分析", "转化分析", "客户分群", "精准营销"]
    )
    
    # 填充Tab 1 - Tab 5 (保持不变)
    with tab1: 
        st.subheader("🚀 拉新分析")
        col1, col2 = st.columns(2)
        channel_dist = filtered_df["注册渠道"].value_counts()
        with col1:
            fig = px.pie(values=channel_dist.values, names=channel_dist.index, color=channel_dist.index, color_discrete_sequence=OCEAN_SEQUENCE, title="各渠道拉新占比")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            channel_active = filtered_df.groupby("注册渠道")["首日是否活跃"].mean() * 100
            fig = px.bar(x=channel_active.index, y=channel_active.values, color=channel_active.values, color_continuous_scale=[COLOR_PALETTE["neutral"], COLOR_PALETTE["success"]], title="各渠道首日活跃度(%)")
            fig.update_xaxes(title="注册渠道")
            fig.update_yaxes(title="首日活跃度(%)")
            st.plotly_chart(fig, use_container_width=True)
        monthly_new_users = filtered_df.groupby(filtered_df["注册日期"].dt.to_period("M"))["用户ID"].nunique()
        fig = px.line(x=monthly_new_users.index.astype(str), y=monthly_new_users.values, title="月度新增用户趋势", markers=True, color_discrete_sequence=[COLOR_PALETTE["primary"]])
        fig.update_xaxes(title="月份")
        fig.update_yaxes(title="新增用户数")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2: 
        st.subheader("🔥 促活分析")
        col1, col2 = st.columns(2)
        with col1:
            function_data = pd.DataFrame({"功能模块": ["转账", "理财", "缴费", "信用卡", "贷款"], "使用率(%)": [kpi_metrics["转账功能使用率"], kpi_metrics["理财功能使用率"], kpi_metrics["缴费功能使用率"], filtered_df["使用信用卡功能"].mean() * 100, filtered_df["使用贷款功能"].mean() * 100]})
            fig = px.bar(function_data, x="功能模块", y="使用率(%)", color="使用率(%)", color_continuous_scale=[COLOR_PALETTE["neutral"], COLOR_PALETTE["primary"]], title="各功能模块使用率")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            age_activity = filtered_df.groupby("年龄分段")["月活跃天数"].mean()
            fig = px.bar(x=age_activity.index, y=age_activity.values, color=age_activity.index, color_discrete_sequence=OCEAN_SEQUENCE[0:4], title="各年龄段平均月活跃天数")
            fig.update_xaxes(title="年龄分段")
            fig.update_yaxes(title="平均月活跃天数")
            st.plotly_chart(fig, use_container_width=True)
        st.subheader("用户月活跃天数分布趋势")
        activity_counts = filtered_df["月活跃天数"].value_counts().sort_index().reset_index()
        activity_counts.columns = ['月活跃天数', '用户数量']
        fig = px.line(activity_counts, x="月活跃天数", y="用户数量", title="用户月活跃天数分布趋势", markers=True, color_discrete_sequence=[COLOR_PALETTE["secondary"]])
        fig.update_xaxes(title="月活跃天数")
        fig.update_yaxes(title="用户数量")
        st.plotly_chart(fig, use_container_width=True)

    with tab3: 
        st.subheader("🛡 留存分析")
        col1, col2 = st.columns(2)
        with col1:
            channel_retention = filtered_df.groupby("注册渠道").agg({"7日留存": "mean", "30日留存": "mean"}) * 100
            channel_retention = channel_retention.reset_index()
            fig = px.bar(channel_retention, x="注册渠道", y=["7日留存", "30日留存"], barmode="group", title="各渠道留存率对比(%)", color_discrete_map={"7日留存": COLOR_PALETTE["secondary"], "30日留存": COLOR_PALETTE["primary"]})
            fig.update_xaxes(title="注册渠道")
            fig.update_yaxes(title="留存率(%)")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            cluster_retention = filtered_df.groupby("客户分群")["30日留存"].mean() * 100
            fig = px.bar(x=cluster_retention.index, y=cluster_retention.values, color=cluster_retention.values, color_continuous_scale=[COLOR_PALETTE["neutral"], COLOR_PALETTE["success"]], title="不同客户分群30日留存率(%)")
            fig.update_xaxes(title="客户分群")
            fig.update_yaxes(title="30日留存率(%)")
            st.plotly_chart(fig, use_container_width=True)
    
    with tab4: 
        st.subheader("💰 转化分析")
        col1, col2 = st.columns(2)
        with col1:
            cluster_dist = filtered_df["客户分群"].value_counts()
            fig = px.pie(values=cluster_dist.values, names=cluster_dist.index, color=cluster_dist.index, color_discrete_sequence=[COLOR_PALETTE["secondary"], COLOR_PALETTE["primary"], COLOR_PALETTE["success"], COLOR_PALETTE["danger"]], title="客户分群分布")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.scatter(filtered_df, x="持有产品数", y="管理资产(AUM)", color="客户分群", color_discrete_sequence=OCEAN_SEQUENCE[0:4], title="产品持有数与AUM关系")
            fig.update_xaxes(title="持有产品数")
            fig.update_yaxes(title="管理资产(元)")
            st.plotly_chart(fig, use_container_width=True)
        channel_clv = filtered_df.groupby("注册渠道")["管理资产(AUM)"].mean()
        fig = px.bar(x=channel_clv.index, y=channel_clv.values, color=channel_clv.values, color_continuous_scale=[COLOR_PALETTE["neutral"], COLOR_PALETTE["primary"]], title="各渠道平均AUM(元)")
        fig.update_xaxes(title="注册渠道")
        fig.update_yaxes(title="平均管理资产(元)")
        st.plotly_chart(fig, use_container_width=True)

    with tab5: 
        analyze_customer_segments(filtered_df)

    # ===================== Tab 6：精准营销 =====================
    with tab6:
        st.subheader("🚀 客户流失预警、交叉销售与响应预测")
        
        # 1. 应用精准营销策略
        filtered_df_with_strategy = apply_precision_marketing_strategy(filtered_df.copy())
        if "流失概率" not in filtered_df_with_strategy.columns:
            if "churn_prob" in filtered_df_with_strategy.columns:
                filtered_df_with_strategy["流失概率"] = filtered_df_with_strategy["churn_prob"]
            elif "churn_probability" in filtered_df_with_strategy.columns:
                filtered_df_with_strategy["流失概率"] = filtered_df_with_strategy["churn_probability"]
            else:
                risk_map = {
                    "高风险": 0.8,
                    "中风险": 0.5,
                    "低风险": 0.2
                }
                filtered_df_with_strategy["流失概率"] = (
                    filtered_df_with_strategy["流失风险等级"]
                    .map(risk_map)
                    .fillna(0.3)
                )

        filtered_df_with_strategy = apply_marketing_response_and_product(filtered_df_with_strategy)

        if model is None:
            st.warning("⚠️ 流失预警模型未成功加载。")
        else:
            col_model, col_risk_dist = st.columns([1, 1])

            with col_model:
                st.markdown("##### 📌 模型预测结果")
                
                # 计算高风险客户占比
                high_risk_count = filtered_df_with_strategy[filtered_df_with_strategy['流失风险等级'] == "高风险"].shape[0]
                total_count = filtered_df_with_strategy.shape[0]
                high_risk_ratio = high_risk_count / total_count * 100 if total_count > 0 else 0
                
                st.metric(
                    label="高风险流失客户占比",
                    value=f"{high_risk_ratio:.2f}%",
                    delta=f"{high_risk_count} 人",
                    delta_color="inverse" 
                )
                
                st.markdown("---")
                st.markdown("##### 🔑 关键特征对流失的影响 (模型重要性)")
                
                # 获取特征重要性
                feature_names = preprocessor.get_feature_names_out()
                importances = model.feature_importances_
                feature_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(5)

                fig_importance = px.bar(
                    x=feature_importances.values, 
                    y=[name.split('__')[1] if '__' in name else name for name in feature_importances.index], 
                    orientation='h',
                    title='流失预警模型特征重要性Top 5',
                    color_continuous_scale=[COLOR_PALETTE["neutral"], COLOR_PALETTE["danger"]],
                    color=feature_importances.values
                )
                fig_importance.update_yaxes(title="特征")
                fig_importance.update_xaxes(title="重要性评分")
                st.plotly_chart(fig_importance, use_container_width=True)
            
            with col_risk_dist:
                st.markdown("##### 📊 流失风险等级分布")
                risk_dist = filtered_df_with_strategy['流失风险等级'].value_counts().reindex(
                    ["高风险", "中风险", "低风险"]
                ).fillna(0)
                
                fig_risk = px.pie(
                    values=risk_dist.values, 
                    names=risk_dist.index,
                    title='客户流失风险等级分布',
                    color=risk_dist.index,
                    color_discrete_map={
                        "高风险": COLOR_PALETTE["danger"],
                        "中风险": COLOR_PALETTE["secondary"],
                        "低风险": COLOR_PALETTE["success"]
                    }
                )
                st.plotly_chart(fig_risk, use_container_width=True)
                
                # 精准营销行动分布
                action_dist = filtered_df_with_strategy['precision_marketing_action'].value_counts()
                st.markdown("##### 📋 精准营销行动分布")
                
                fig_action = px.bar(
                    x=action_dist.index,
                    y=action_dist.values,
                    color=action_dist.index,
                    color_discrete_sequence=OCEAN_SEQUENCE,
                    title="不同营销行动覆盖客户数量"
                )
                fig_action.update_xaxes(title="营销行动", tickangle=-45)
                fig_action.update_yaxes(title="客户数量")
                st.plotly_chart(fig_action, use_container_width=True)

        st.divider()
        col_cross, col_resp = st.columns(2)

        with col_cross:
            st.markdown("##### 📊 交叉销售：推荐产品分布 (柱状图)")
            # 统计推荐产品分布
            product_dist = filtered_df_with_strategy['推荐产品'].value_counts().reset_index()
            product_dist.columns = ['产品名称', '推荐用户数']
            
            fig_prod = px.bar(
                product_dist,
                x='产品名称',
                y='推荐用户数',
                text='推荐用户数',
                color='推荐用户数',
                color_continuous_scale=OCEAN_SEQUENCE,
                title="全量客户交叉销售产品倾向分布"
            )
            fig_prod.update_layout(showlegend=False)
            st.plotly_chart(fig_prod, use_container_width=True)
            st.caption("注：基于倾向性模型自动识别用户最可能购买的下一个金融产品。")

        with col_resp:
            st.markdown("##### 📈 营销活动响应率分布 (直方图)")
            # 绘制响应率分布直方图
            fig_resp = px.histogram(
                filtered_df_with_strategy,
                x="营销响应率",
                nbins=30,
                color_discrete_sequence=[COLOR_PALETTE["primary"]],
                marginal="violin", # 增加小提琴图查看密度
                title="营销响应概率分布密度"
            )
            fig_resp.update_layout(
                xaxis_title="预测响应概率 (0-1)",
                yaxis_title="客户数量",
                bargap=0.1
            )
            # 增加平均响应率参考线
            mean_resp = filtered_df_with_strategy['营销响应率'].mean()
            fig_resp.add_vline(x=mean_resp, line_dash="dash", line_color="red", 
                            annotation_text=f"平均响应率: {mean_resp:.2%}")
            
            st.plotly_chart(fig_resp, use_container_width=True)

        # 完善底部的名单列表，加入新字段
        st.markdown("---")
        st.caption("精准营销综合视图（Top 100 潜力客户）")
        display_cols = [
            "用户ID", "客户分群", "用户价值等级", "流失风险等级", 
            "推荐产品", "营销响应率", "precision_marketing_action", "流失概率"
        ]
        
        # 再次确认流失概率字段存在
        if "流失概率" not in filtered_df_with_strategy.columns:
            st.warning("⚠️ 未检测到【流失概率】，已使用风险等级映射生成（教学兜底）")
            risk_map = {
                "高风险": 0.8,
                "中风险": 0.5,
                "低风险": 0.2
            }
            if "流失风险等级" in filtered_df_with_strategy.columns:
                filtered_df_with_strategy["流失概率"] = (
                    filtered_df_with_strategy["流失风险等级"]
                    .map(risk_map)
                    .fillna(0.3)
                )
            else:
                filtered_df_with_strategy["流失概率"] = 0.3

        st.dataframe(
            filtered_df_with_strategy[display_cols]
            .sort_values(by=["营销响应率", "流失概率"], ascending=[False, False])
            .head(100),
            use_container_width=True
        )

        # 营销策略总结
        st.divider()
        st.markdown("## 🎯 差异化精准营销挽留方案")
            
        # 筛选出需要特别关注的几组客户数量
        high_value_high_risk_count = filtered_df_with_strategy[
                (filtered_df_with_strategy['流失风险等级'] == "高风险") & 
                (filtered_df_with_strategy['用户价值等级'] == "高价值客户")
            ].shape[0]

        low_value_high_risk_count = filtered_df_with_strategy[
                (filtered_df_with_strategy['流失风险等级'] == "高风险") & 
                (filtered_df_with_strategy['用户价值等级'].isin(["低价值客户", "中价值客户"]))
            ].shape[0]
            
        middle_risk_high_value_count = filtered_df_with_strategy[
                (filtered_df_with_strategy['流失风险等级'] == "中风险") & 
                (filtered_df_with_strategy['用户价值等级'] == "高价值客户")
            ].shape[0]

        col_strategy1, col_strategy2, col_strategy3 = st.columns(3)

        with col_strategy1:
                st.markdown(f"#### 1. 重点挽留：高价值高风险客户 (预计：{high_value_high_risk_count} 人)")
                st.info("行动：**专属客户经理 + 高端理财 + 手续费减免**。目标：**立即稳定资产**。")
            
        with col_strategy2:
                st.markdown(f"#### 2. 效率挽留：中/低价值高风险客户 (预计：{low_value_high_risk_count} 人)")
                st.warning("行动：**定制理财推荐/促活激励**。目标：**低成本促活，引导转化**。")
                
        with col_strategy3:
                st.markdown(f"#### 3. 预防关怀：高价值中风险客户 (预计：{middle_risk_high_value_count} 人)")
                st.success("行动：**客户关怀回访 + 增值服务**。目标：**提前干预，巩固关系**。")
        st.markdown("---")
        st.caption("精准营销综合视图（Top 100 潜力客户）")

        display_cols = [
            "用户ID",
            "客户分群",
            "用户价值等级",
            "流失风险等级",
            "推荐产品",
            "营销响应率",
            "precision_marketing_action",
            "流失概率"
        ]
# ==================== 强制兜底：保证排序字段存在 ====================
    if "流失概率" not in filtered_df_with_strategy.columns:
        st.warning("⚠️ 未检测到【流失概率】，已使用风险等级映射生成（教学兜底）")

        risk_map = {
            "高风险": 0.8,
            "中风险": 0.5,
            "低风险": 0.2
        }

        if "流失风险等级" in filtered_df_with_strategy.columns:
            filtered_df_with_strategy["流失概率"] = (
                filtered_df_with_strategy["流失风险等级"]
                .map(risk_map)
                .fillna(0.3)
            )
        else:
            # 连风险等级都没有，直接给一个默认值
            filtered_df_with_strategy["流失概率"] = 0.3

        st.dataframe(
            filtered_df_with_strategy[display_cols]
            .sort_values(
                by=["营销响应率", "流失概率"],
                ascending=[False, False]
            )
            .head(100),
            use_container_width=True
        )

    
    # 5. 数据下载功能
    st.divider()
    st.subheader("💾 数据导出")
    csv_filtered = filtered_df_with_strategy.to_csv(index=False, encoding="utf-8-sig")
    st.download_button(
        label="下载筛选后数据（CSV）",
        data=csv_filtered,
        file_name=f"银行App用户数据_筛选_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
        mime="text/csv"
    )

# ===================== 运行仪表盘 =====================
if __name__ == "__main__":
    build_dashboard()