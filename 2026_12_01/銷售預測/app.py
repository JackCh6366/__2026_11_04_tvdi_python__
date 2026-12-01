"""廣告投放 → 銷售額預測平台 Streamlit 互動式儀表板應用程式。"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

from ml_pipeline import (  # pyright: ignore[reportImplicitRelativeImport]
    ALGORITHM_OPTIONS,
    ALGORITHM_SHORT_NAMES,
    DEFAULT_DATA_PATH,
    INFLUENCER_COL,
    TREE_ALGORITHMS,
    TrainConfig,
    TrainResult,
    build_comparison_dataframe,
    compare_models,
    compute_sensitivity_curve,
    get_category_order,
    infer_column_types,
    load_csv_data,
    predict_batch,
    predict_single,
    train_and_evaluate,
)


def _scalar_float(val: Any) -> float:
    """將 pandas/numpy 純量安全轉為 float。"""
    return float(np.asarray(val, dtype=float).item())


def _series_corr(s1: Any, s2: Any) -> float:
    """計算兩個數值欄位的皮爾森相關係數。"""
    arr1 = np.asarray(s1, dtype=float)
    arr2 = np.asarray(s2, dtype=float)
    mask = ~(np.isnan(arr1) | np.isnan(arr2))
    if int(np.sum(mask)) < 2:
        return 0.0
    return float(np.corrcoef(arr1[mask], arr2[mask])[0, 1])


def _format_algo_name(name: Any) -> str:
    """將演算法完整名稱轉為精簡中文顯示名稱。"""
    key = str(name)
    return ALGORITHM_SHORT_NAMES.get(key, key)

st.set_page_config(
    page_title="廣告投放 → 銷售額預測平台",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_default_dataset() -> pd.DataFrame:
    """載入預設的 advSale.csv 資料集並快取。"""
    return load_csv_data(DEFAULT_DATA_PATH)


@st.cache_data(show_spinner=False)
def load_uploaded_dataset(file_bytes: bytes) -> pd.DataFrame:
    """載入使用者上傳的 CSV 位元組資料並快取。"""
    return load_csv_data(file_bytes)


@st.cache_resource(show_spinner="正在初始化預設預測模型...")
def run_cached_initial_training(
    data_key: str,
    df: pd.DataFrame,
    config: TrainConfig,
) -> tuple[TrainResult, dict[str, TrainResult]]:
    """依資料識別鍵與初始設定快取初次訓練與三模型比較結果。"""
    _ = data_key
    primary = train_and_evaluate(df, config)
    comparisons = compare_models(df, config, ALGORITHM_OPTIONS)
    comparisons[config.algorithm] = primary
    return primary, comparisons


def init_session_state() -> None:
    """集中初始化應用程式所需的 Session State 鍵值。"""
    defaults: dict[str, Any] = {
        "active_data_key": "",
        "trained_result": None,
        "comparison_results": {},
        "sim_data_signature": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_state_for_new_dataset(new_key: str) -> None:
    """切換資料來源時清除舊的欄位選擇與訓練結果。"""
    st.session_state["active_data_key"] = new_key
    st.session_state["trained_result"] = None
    st.session_state["comparison_results"] = {}
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and (
            key in {"target_col", "feature_cols"}
            or key.startswith("sim_num_")
            or key.startswith("sim_cat_")
        ):
            del st.session_state[key]


def render_overview_tab(df: pd.DataFrame, target_col: str) -> None:
    """渲染「資料概覽」頁籤。"""
    total_missing = int(df.isnull().to_numpy().sum())
    target_mean = _scalar_float(df[target_col].mean())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("總資料筆數", f"{len(df):,}", border=True)
    with c2:
        st.metric("欄位數量", f"{df.shape[1]} 欄", border=True)
    with c3:
        st.metric("缺失值總數", f"{total_missing:,}", border=True)
    with c4:
        st.metric(f"{target_col} 平均值", f"{target_mean:,.2f}", border=True)

    with st.container(border=True):
        header_row = st.container(horizontal=True, vertical_alignment="center")
        with header_row:
            st.markdown("**資料集內容預覽**")
            preview_opt = st.segmented_control(
                "顯示筆數",
                options=["20 筆", "50 筆", "100 筆", "全部"],
                default="20 筆",
                label_visibility="collapsed",
                key="overview_preview_rows",
            )
        selected_preview = preview_opt or "20 筆"
        if selected_preview == "全部":
            preview_df = df
        else:
            row_limit = int(selected_preview.split()[0])
            preview_df = df.head(row_limit)

        st.dataframe(
            preview_df,
            width="stretch",
            hide_index=True,
            alt="廣告投放與銷售額資料表預覽",
        )

    num_cols, cat_cols = infer_column_types(df, list(df.columns))
    left_col, right_col = st.columns([1.25, 1], gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown("**數值欄位敘述性統計**")
            if num_cols:
                desc_df = pd.DataFrame(df[num_cols].describe().T)
                stats_sub = pd.DataFrame(
                    desc_df[["count", "mean", "std", "min", "50%", "max"]]
                )
                stats_sub.columns = ["筆數", "平均數", "標準差", "最小值", "中位數", "最大值"]
                stats_df = stats_sub.reset_index(names="欄位名稱")
                st.dataframe(
                    stats_df,
                    width="stretch",
                    hide_index=True,
                    alt="數值欄位敘述性統計摘要",
                    column_config={
                        "筆數": st.column_config.NumberColumn(format="%d"),
                        "平均數": st.column_config.NumberColumn(format="%.2f"),
                        "標準差": st.column_config.NumberColumn(format="%.2f"),
                        "最小值": st.column_config.NumberColumn(format="%.2f"),
                        "中位數": st.column_config.NumberColumn(format="%.2f"),
                        "最大值": st.column_config.NumberColumn(format="%.2f"),
                    },
                )
            else:
                st.info("目前資料集沒有數值欄位。")

    with right_col:
        with st.container(border=True):
            st.markdown("**類別欄位分布統計**")
            if cat_cols:
                chosen_cat = cat_cols[0]
                if len(cat_cols) > 1:
                    chosen_cat = (
                        st.selectbox(
                            "選擇類別欄位",
                            options=cat_cols,
                            key="overview_cat_col",
                        )
                        or cat_cols[0]
                    )
                order = get_category_order(df, chosen_cat)
                counts_df = (
                    df[chosen_cat]
                    .astype(str)
                    .value_counts()
                    .rename_axis("類別")
                    .reset_index(name="筆數")
                )
                counts_df["佔比 (%)"] = (counts_df["筆數"] / len(df) * 100.0).round(2)
                cat_chart = (
                    alt.Chart(counts_df)
                    .mark_bar(cornerRadiusEnd=4, color="#1D63DC")
                    .encode(
                        x=alt.X("筆數:Q", title="資料筆數"),
                        y=alt.Y("類別:N", sort=order, title=None),
                        tooltip=[
                            alt.Tooltip("類別:N", title=chosen_cat),
                            alt.Tooltip("筆數:Q", title="筆數", format=","),
                            alt.Tooltip("佔比 (%):Q", title="佔比 (%)", format=".2f"),
                        ],
                    )
                    .properties(height=230)
                )
                st.altair_chart(
                    cat_chart,
                    width="stretch",
                    alt=f"{chosen_cat} 各類別資料筆數分布長條圖",
                )
            else:
                st.info("目前資料集沒有類別欄位。")


def render_eda_tab(
    df: pd.DataFrame, target_col: str, feature_cols: list[str]
) -> None:
    """渲染「探索分析」頁籤。"""
    num_features, cat_features = infer_column_types(df, feature_cols)
    all_num_cols, _ = infer_column_types(df, list(df.columns))

    top_left, top_right = st.columns([1.25, 1], gap="medium")

    with top_left:
        with st.container(border=True):
            st.markdown(f"**廣告預算 vs {target_col} 關係**")
            if num_features:
                selected_x = (
                    st.segmented_control(
                        "選擇檢視特徵",
                        options=num_features,
                        default=num_features[0],
                        key="eda_scatter_feature",
                    )
                    or num_features[0]
                )
                sample_df = (
                    df.sample(n=1500, random_state=42) if len(df) > 1500 else df
                )
                color_enc: Any = (
                    alt.Color(
                        f"{cat_features[0]}:N",
                        sort=get_category_order(df, cat_features[0]),
                        title=cat_features[0],
                    )
                    if cat_features
                    else alt.value("#1D63DC")
                )
                tooltip_cols = [
                    alt.Tooltip(f"{selected_x}:Q", format=".2f"),
                    alt.Tooltip(f"{target_col}:Q", format=".2f"),
                ]
                if cat_features:
                    tooltip_cols.append(alt.Tooltip(f"{cat_features[0]}:N"))

                scatter = (
                    alt.Chart(sample_df)
                    .mark_circle(size=42, opacity=0.55)
                    .encode(
                        x=alt.X(f"{selected_x}:Q", title=selected_x),
                        y=alt.Y(f"{target_col}:Q", title=target_col),
                        color=color_enc,
                        tooltip=tooltip_cols,
                    )
                )
                trend = (
                    alt.Chart(sample_df)
                    .transform_regression(selected_x, target_col)
                    .mark_line(color="#DC2626", strokeWidth=2.5, strokeDash=[5, 4])
                    .encode(
                        x=alt.X(f"{selected_x}:Q"),
                        y=alt.Y(f"{target_col}:Q"),
                    )
                )
                combined_scatter = alt.layer(scatter, trend).properties(height=320)
                st.altair_chart(
                    combined_scatter,
                    width="stretch",
                    alt=f"{selected_x} 與 {target_col} 的散佈與迴歸趨勢圖",
                )
                corr_val = _series_corr(df[selected_x], df[target_col])
                st.caption(
                    f"「{selected_x}」與「{target_col}」的皮爾森相關係數為 {corr_val:.4f}（抽樣最多 1,500 點繪製以維持互動流暢）。"
                )
            else:
                st.info("請於側邊欄選擇至少一個數值特徵以檢視散佈圖。")

    with top_right:
        with st.container(border=True):
            st.markdown("**數值欄位相關係數熱力圖**")
            if len(all_num_cols) >= 2:
                num_df = pd.DataFrame(
                    df[all_num_cols].to_numpy(dtype=float), columns=all_num_cols
                )
                corr_matrix = num_df.corr().reset_index(names="欄位 A")
                corr_long = corr_matrix.melt(
                    id_vars="欄位 A",
                    var_name="欄位 B",
                    value_name="相關係數",
                )
                base_heat = alt.Chart(corr_long).encode(
                    x=alt.X("欄位 B:N", title=None, sort=all_num_cols),
                    y=alt.Y("欄位 A:N", title=None, sort=all_num_cols),
                )
                rects = base_heat.mark_rect(cornerRadius=4).encode(
                    color=alt.Color(
                        "相關係數:Q",
                        scale=alt.Scale(scheme="blues", domain=[0, 1]),
                        title="r",
                    ),
                    tooltip=[
                        alt.Tooltip("欄位 A:N"),
                        alt.Tooltip("欄位 B:N"),
                        alt.Tooltip("相關係數:Q", format=".4f"),
                    ],
                )
                labels = base_heat.mark_text(fontSize=12, fontWeight="bold").encode(
                    text=alt.Text("相關係數:Q", format=".3f"),
                    color=alt.condition(
                        alt.datum["相關係數"] > 0.65,
                        alt.value("#FFFFFF"),
                        alt.value("#0F172A"),
                    ),
                )
                st.altair_chart(
                    (rects + labels).properties(height=340),
                    width="stretch",
                    alt="數值欄位之間的皮爾森相關係數熱力圖",
                )
            else:
                st.info("至少需要兩個數值欄位才能計算相關係數矩陣。")

    bottom_left, bottom_right = st.columns(2, gap="medium")
    with bottom_left:
        with st.container(border=True):
            st.markdown(f"**{target_col} 數值分布直方圖**")
            hist_chart = (
                alt.Chart(df)
                .mark_bar(color="#1D63DC", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X(
                        f"{target_col}:Q",
                        bin=alt.Bin(maxbins=30),
                        title=target_col,
                    ),
                    y=alt.Y("count():Q", title="筆數"),
                    tooltip=[
                        alt.Tooltip(f"{target_col}:Q", bin=alt.Bin(maxbins=30), title="區間"),
                        alt.Tooltip("count():Q", title="筆數", format=","),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(
                hist_chart,
                width="stretch",
                alt=f"{target_col} 的數值分布直方圖",
            )

    with bottom_right:
        with st.container(border=True):
            st.markdown(f"**各類別級距之平均 {target_col}**")
            if cat_features:
                cat_col = cat_features[0]
                order = get_category_order(df, cat_col)
                grouped = (
                    df.groupby(cat_col, as_index=False)[target_col]
                    .agg(平均="mean", 中位數="median", 筆數="count")
                )
                cat_bar = (
                    alt.Chart(grouped)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#2563EB")
                    .encode(
                        x=alt.X(f"{cat_col}:N", sort=order, title=cat_col),
                        y=alt.Y("平均:Q", title=f"平均{target_col}"),
                        tooltip=[
                            alt.Tooltip(f"{cat_col}:N"),
                            alt.Tooltip("平均:Q", format=".2f"),
                            alt.Tooltip("中位數:Q", format=".2f"),
                            alt.Tooltip("筆數:Q", format=","),
                        ],
                    )
                    .properties(height=260)
                )
                st.altair_chart(
                    cat_bar,
                    width="stretch",
                    alt=f"依 {cat_col} 分組的平均 {target_col} 長條圖",
                )
            else:
                st.info("目前未選取類別特徵，無類別分組統計。")


def render_train_eval_tab(
    df: pd.DataFrame,
    result: TrainResult,
    sidebar_config: TrainConfig,
) -> None:
    """渲染「模型訓練與評估」頁籤（對齊草圖結構）。"""
    # 頂部 4 張 KPI 卡片
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("R² 決定係數", f"{result.r2:.4f}", border=True)
    with m2:
        st.metric("RMSE", f"{result.rmse:.2f}", border=True)
    with m3:
        st.metric("MAE", f"{result.mae:.2f}", border=True)
    with m4:
        st.metric(
            "訓練 / 測試筆數",
            f"{result.train_count:,} / {result.test_count:,}",
            border=True,
        )

    # 中段雙欄圖表卡
    left_col, right_col = st.columns([1.3, 1], gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown("**預測值 vs 實際值（測試集）**")
            eval_df = result.eval_df
            min_axis = min(
                _scalar_float(eval_df["實際值"].min()),
                _scalar_float(eval_df["預測值"].min()),
            )
            max_axis = max(
                _scalar_float(eval_df["實際值"].max()),
                _scalar_float(eval_df["預測值"].max()),
            )
            pad = (max_axis - min_axis) * 0.04 if max_axis > min_axis else 1.0
            domain = [min_axis - pad, max_axis + pad]
            diag_df = pd.DataFrame(
                {"實際值": [domain[0], domain[1]], "預測值": [domain[0], domain[1]]}
            )

            points = (
                alt.Chart(eval_df)
                .mark_circle(size=44, opacity=0.55, color="#2563EB")
                .encode(
                    x=alt.X(
                        "實際值:Q",
                        scale=alt.Scale(domain=domain),
                        title=f"實際{result.config.target_col}",
                    ),
                    y=alt.Y(
                        "預測值:Q",
                        scale=alt.Scale(domain=domain),
                        title=f"預測{result.config.target_col}",
                    ),
                    tooltip=[
                        alt.Tooltip("實際值:Q", format=".2f"),
                        alt.Tooltip("預測值:Q", format=".2f"),
                        alt.Tooltip("誤差:Q", format="+.2f"),
                    ],
                )
            )
            perfect_line = (
                alt.Chart(diag_df)
                .mark_line(color="#DC2626", strokeDash=[6, 4], strokeWidth=2)
                .encode(
                    x=alt.X("實際值:Q"),
                    y=alt.Y("預測值:Q"),
                )
            )
            st.altair_chart(
                alt.layer(points, perfect_line).properties(height=320),
                width="stretch",
                alt="測試集實際銷售額與模型預測銷售額散佈比較圖",
            )
            st.caption("虛線為完美預測；點越貼近虛線，模型越準。")

    with right_col:
        with st.container(border=True):
            st.markdown("**特徵重要度**")
            imp_df = result.feature_importances
            imp_chart = (
                alt.Chart(imp_df)
                .mark_bar(cornerRadiusEnd=5, color="#1D63DC")
                .encode(
                    x=alt.X(
                        "佔比(%):Q",
                        title="重要度 (%)",
                        scale=alt.Scale(domain=[0, 100]),
                    ),
                    y=alt.Y("特徵:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("特徵:N"),
                        alt.Tooltip("佔比(%):Q", format=".2f"),
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(
                imp_chart,
                width="stretch",
                alt="各廣告特徵對預測銷售額的重要度佔比長條圖",
            )
            top_row = imp_df.iloc[0]
            top_feat = str(top_row["特徵"])
            top_pct = float(top_row["佔比(%)"])
            if top_feat in result.numeric_cols:
                corr_val = _series_corr(df[top_feat], df[result.config.target_col])
                st.caption(
                    f"目前模型最關鍵特徵為「{top_feat}」（重要度佔比 {top_pct:.1f}%）；資料中它與{result.config.target_col}的相關係數為 {corr_val:.2f}。"
                )
            else:
                st.caption(
                    f"目前模型最關鍵特徵為「{top_feat}」（重要度佔比 {top_pct:.1f}%）。"
                )

    # 底部全寬卡：模型比較表
    with st.container(border=True):
        st.markdown("**模型比較表（可多選演算法一次訓練）**")
        control_row = st.container(horizontal=True, vertical_alignment="bottom")
        with control_row:
            selected_algos = st.pills(
                "選擇要比較的演算法",
                options=ALGORITHM_OPTIONS,
                format_func=_format_algo_name,
                selection_mode="multi",
                default=ALGORITHM_OPTIONS,
                key="compare_algos",
            )
            compare_clicked = st.button(
                "執行多模型比較",
                icon=":material/compare_arrows:",
                key="compare_btn",
            )

        if compare_clicked:
            if not selected_algos:
                st.warning("請至少選擇一個演算法再執行比較。")
            elif not sidebar_config.feature_cols:
                st.warning("請先於左側選擇至少一個特徵欄位。")
            else:
                with st.spinner("正在同時訓練並評估所選演算法..."):
                    comp_results = compare_models(df, sidebar_config, selected_algos)
                st.session_state["comparison_results"] = comp_results

        comp_map: dict[str, TrainResult] = st.session_state.get(
            "comparison_results", {}
        )
        if comp_map:
            comp_df = build_comparison_dataframe(comp_map)
            st.dataframe(
                comp_df,
                width="stretch",
                hide_index=True,
                alt="線性迴歸、隨機森林與梯度提升模型效能比較表",
                column_config={
                    "模型": st.column_config.TextColumn("模型"),
                    "R²": st.column_config.NumberColumn("R²", format="%.4f"),
                    "RMSE": st.column_config.NumberColumn("RMSE", format="%.2f"),
                    "MAE": st.column_config.NumberColumn("MAE", format="%.2f"),
                    "訓練時間 (秒)": st.column_config.NumberColumn(
                        "訓練時間", format="%.3f 秒"
                    ),
                },
            )
            best_row = comp_df.sort_values(by="R²", ascending=False).iloc[0]
            st.caption(
                f"使用相同資料切分（測試集 {int(sidebar_config.test_size * 100)}%）比較；目前 R² 表現最佳為「{best_row['模型']}」（R² = {best_row['R²']:.4f}，RMSE = {best_row['RMSE']:.2f}）。"
            )
        else:
            st.info("請選擇演算法並點擊「執行多模型比較」以產生並排效能指標。")


def _reset_simulator_to_defaults(
    df: pd.DataFrame, result: TrainResult
) -> None:
    """將模擬器控制項重設為資料集平均數與預設類別。"""
    for col in result.numeric_cols:
        col_min = round(_scalar_float(df[col].min()), 2)
        col_max = round(_scalar_float(df[col].max()), 2)
        if col_max <= col_min:
            col_max = col_min + 1.0
        mean_val = round(_scalar_float(df[col].mean()), 2)
        st.session_state[f"sim_num_{col}"] = float(min(max(mean_val, col_min), col_max))
    for col in result.categorical_cols:
        order = result.category_orders.get(col) or get_category_order(df, col)
        if order:
            st.session_state[f"sim_cat_{col}"] = order[0]


@st.fragment
def render_prediction_simulator(df: pd.DataFrame, result: TrainResult) -> None:
    """使用 Fragment 隔離即時滑桿模擬區，拖曳預算即可秒級更新預測。"""
    left_col, right_col = st.columns([1, 1.35], gap="medium")
    sim_inputs: dict[str, float | str] = {}

    with left_col:
        with st.container(border=True):
            top_row = st.container(horizontal=True, vertical_alignment="center")
            with top_row:
                st.markdown("**預算組合模擬**")
                st.button(
                    "重設為平均值",
                    icon=":material/restart_alt:",
                    on_click=_reset_simulator_to_defaults,
                    args=(df, result),
                    key="reset_sim_btn",
                )

            for col in result.numeric_cols:
                col_min = round(_scalar_float(df[col].min()), 2)
                col_max = round(_scalar_float(df[col].max()), 2)
                if col_max <= col_min:
                    col_max = col_min + 1.0
                default_val = min(
                    max(round(_scalar_float(df[col].mean()), 2), col_min), col_max
                )
                step_val = round((col_max - col_min) / 200.0, 2)
                if step_val <= 0:
                    step_val = 0.1
                val = st.slider(
                    col,
                    min_value=float(col_min),
                    max_value=float(col_max),
                    value=float(default_val),
                    step=float(step_val),
                    key=f"sim_num_{col}",
                )
                sim_inputs[col] = float(val)

            for col in result.categorical_cols:
                order = result.category_orders.get(col) or get_category_order(df, col)
                if len(order) <= 5:
                    cat_val = st.segmented_control(
                        col,
                        options=order,
                        default=order[0],
                        key=f"sim_cat_{col}",
                    )
                    sim_inputs[col] = str(cat_val or order[0])
                else:
                    cat_val = st.selectbox(
                        col,
                        options=order,
                        index=0,
                        key=f"sim_cat_{col}",
                    )
                    sim_inputs[col] = str(cat_val or order[0])

    predicted_val = predict_single(result, sim_inputs)
    target_mean = _scalar_float(df[result.config.target_col].mean())
    total_budget = sum(float(sim_inputs[c]) for c in result.numeric_cols)

    with right_col:
        with st.container(border=True):
            st.markdown(f"**即時預測結果（使用模型：{result.short_name}）**")
            k1, k2 = st.columns(2)
            with k1:
                st.metric(
                    f"預測{result.config.target_col}",
                    f"{predicted_val:,.2f}",
                    delta=f"{predicted_val - target_mean:+.2f}（相較資料平均）",
                    border=True,
                )
            with k2:
                st.metric(
                    "模擬數值總預算",
                    f"{total_budget:,.2f}",
                    border=True,
                )

            if result.numeric_cols:
                st.markdown("**單通路預算敏感度曲線（What-if 分析）**")
                vary_col = (
                    st.segmented_control(
                        "選擇欲觀察變動的廣告通路",
                        options=result.numeric_cols,
                        default=result.numeric_cols[0],
                        key="sim_vary_col",
                    )
                    or result.numeric_cols[0]
                )
                v_min = _scalar_float(df[vary_col].min())
                v_max = _scalar_float(df[vary_col].max())
                if v_max <= v_min:
                    v_max = v_min + 1.0
                curve_df = compute_sensitivity_curve(
                    result=result,
                    base_inputs=sim_inputs,
                    vary_col=vary_col,
                    min_val=v_min,
                    max_val=v_max,
                    steps=40,
                )
                current_point = pd.DataFrame(
                    {
                        vary_col: [float(sim_inputs[vary_col])],
                        "預測值": [predicted_val],
                    }
                )
                line = (
                    alt.Chart(curve_df)
                    .mark_line(color="#1D63DC", strokeWidth=2.5)
                    .encode(
                        x=alt.X(f"{vary_col}:Q", title=f"{vary_col}預算"),
                        y=alt.Y("預測值:Q", title=f"預測{result.config.target_col}"),
                        tooltip=[
                            alt.Tooltip(f"{vary_col}:Q", format=".2f"),
                            alt.Tooltip("預測值:Q", format=".2f"),
                        ],
                    )
                )
                marker = (
                    alt.Chart(current_point)
                    .mark_point(size=120, filled=True, color="#DC2626")
                    .encode(
                        x=alt.X(f"{vary_col}:Q"),
                        y=alt.Y("預測值:Q"),
                        tooltip=[
                            alt.Tooltip(f"{vary_col}:Q", title="目前設定", format=".2f"),
                            alt.Tooltip("預測值:Q", title="預測結果", format=".2f"),
                        ],
                    )
                )
                st.altair_chart(
                    alt.layer(line, marker).properties(height=250),
                    width="stretch",
                    alt=f"改變 {vary_col} 預算對預測{result.config.target_col}的敏感度曲線圖",
                )

            comp_map: dict[str, TrainResult] = st.session_state.get(
                "comparison_results", {}
            )
            matching_models = [
                res
                for res in comp_map.values()
                if res.config.target_col == result.config.target_col
                and res.config.feature_cols == result.config.feature_cols
            ]
            if len(matching_models) > 1:
                st.markdown("**不同演算法在同一組預算下的預測對照**")
                cross_rows = [
                    {
                        "模型": res.short_name,
                        f"預測{result.config.target_col}": predict_single(
                            res, sim_inputs
                        ),
                        "模型 R²": res.r2,
                    }
                    for res in matching_models
                ]
                st.dataframe(
                    pd.DataFrame(cross_rows),
                    width="stretch",
                    hide_index=True,
                    alt="各演算法針對目前模擬預算的預測值對照表",
                    column_config={
                        f"預測{result.config.target_col}": st.column_config.NumberColumn(
                            format="%.2f"
                        ),
                        "模型 R²": st.column_config.NumberColumn(format="%.4f"),
                    },
                )


def render_predict_tab(df: pd.DataFrame, result: TrainResult) -> None:
    """渲染「銷售額預測」頁籤。"""
    render_prediction_simulator(df, result)

    with st.expander(
        "批次 CSV 預測（選用）", on_change="rerun", key="batch_predict_expander"
    ) as batch_exp:
        if batch_exp.open:
            st.caption(
                f"上傳包含特徵欄位（{', '.join(result.config.feature_cols)}）的 CSV 檔案，即可一次產生批次預測並下載結果。"
            )
            batch_file = st.file_uploader(
                "上傳待預測 CSV 檔案",
                type=["csv"],
                key="batch_csv_uploader",
            )
            if batch_file is not None:
                try:
                    batch_df = load_uploaded_dataset(batch_file.getvalue())
                    predicted_df = predict_batch(result, batch_df)
                    st.dataframe(
                        predicted_df.head(50),
                        width="stretch",
                        hide_index=True,
                        alt="批次預測結果預覽表",
                    )
                    csv_bytes = predicted_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        "下載完整預測結果 CSV",
                        data=csv_bytes,
                        file_name="sales_predictions.csv",
                        mime="text/csv",
                        icon=":material/download:",
                        key="download_batch_csv",
                    )
                except Exception as exc:
                    st.error(f"批次預測失敗：{exc}", title="檔案格式或欄位不相符")


def main() -> None:
    init_session_state()

    # ── 側邊欄：資料來源、目標與特徵、模型設定 ──
    with st.sidebar:
        st.subheader("廣告銷售額預測")
        st.markdown("**① 資料來源**")
        uploaded_file = st.file_uploader(
            "拖放 CSV 檔案，或按「瀏覽檔案」",
            type=["csv"],
            key="csv_uploader",
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            file_hash = hashlib.md5(file_bytes).hexdigest()[:12]
            data_key = f"upload:{uploaded_file.name}:{file_hash}"
            dataset_name = uploaded_file.name
            try:
                df = load_uploaded_dataset(file_bytes)
            except Exception as exc:
                st.error(f"無法讀取上傳檔案：{exc}", title="CSV 讀取失敗")
                st.stop()
        else:
            data_key = f"default:{DEFAULT_DATA_PATH.name}"
            dataset_name = DEFAULT_DATA_PATH.name
            df = load_default_dataset()

        if st.session_state["active_data_key"] != data_key:
            reset_state_for_new_dataset(data_key)

        st.caption(f"{dataset_name} · {len(df):,} 筆 × {df.shape[1]} 欄")

        st.divider()
        st.markdown("**② 目標與特徵**")
        numeric_all, _ = infer_column_types(df, list(df.columns))
        if not numeric_all:
            st.error("此資料集沒有任何數值欄位可供預測。", title="缺少數值目標欄位")
            st.stop()

        default_target_idx = (
            numeric_all.index("銷售額") if "銷售額" in numeric_all else len(numeric_all) - 1
        )
        target_col = (
            st.selectbox(
                "目標欄位（預測對象）",
                options=numeric_all,
                index=default_target_idx,
                key="target_col",
            )
            or numeric_all[default_target_idx]
        )

        available_features = [col for col in df.columns if col != target_col]
        if "feature_cols" in st.session_state:
            valid_saved = [
                col
                for col in st.session_state["feature_cols"]
                if col in available_features
            ]
            if len(valid_saved) != len(st.session_state["feature_cols"]):
                st.session_state["feature_cols"] = valid_saved or available_features

        feature_cols = st.multiselect(
            "特徵欄位",
            options=available_features,
            default=available_features,
            key="feature_cols",
        )

        _, selected_cat_cols = infer_column_types(df, feature_cols)
        if INFLUENCER_COL in selected_cat_cols:
            st.caption(
                "「網紅廣告」為類別欄位，將自動編碼（依序：小於一萬 → 大於百萬）"
            )
        elif selected_cat_cols:
            st.caption(
                f"類別欄位（{', '.join(selected_cat_cols)}）將自動進行順序編碼。"
            )

        st.divider()
        st.markdown("**③ 模型設定**")
        algorithm = (
            st.selectbox(
                "演算法",
                options=ALGORITHM_OPTIONS,
                index=0,
                key="algorithm",
            )
            or ALGORITHM_OPTIONS[0]
        )

        if algorithm in TREE_ALGORITHMS:
            n_estimators = int(
                st.slider(
                    "樹的數量",
                    min_value=50,
                    max_value=500,
                    value=200,
                    step=10,
                    key="n_estimators",
                )
            )
        else:
            n_estimators = 200
            st.caption("線性迴歸無須設定樹的數量。")

        test_pct = int(
            st.slider(
                "測試集比例",
                min_value=10,
                max_value=40,
                value=20,
                step=5,
                format="%d%%",
                key="test_pct",
            )
        )
        scale_numeric = st.checkbox(
            "標準化數值特徵",
            value=True,
            key="scale_numeric",
        )

        train_clicked = st.button(
            "開始訓練模型",
            type="primary",
            width="stretch",
            key="train_btn",
        )

    sidebar_config = TrainConfig(
        target_col=target_col,
        feature_cols=tuple(feature_cols),
        algorithm=algorithm,
        n_estimators=n_estimators,
        test_size=test_pct / 100.0,
        scale_numeric=scale_numeric,
        random_state=42,
    )

    # 初次進入或切換資料集時自動執行快取的預設訓練與三模型比較
    if st.session_state["trained_result"] is None and feature_cols:
        init_primary, init_comp = run_cached_initial_training(
            data_key=data_key,
            df=df,
            config=sidebar_config,
        )
        st.session_state["trained_result"] = init_primary
        st.session_state["comparison_results"] = init_comp

    # 使用者手動按下「開始訓練模型」
    if train_clicked:
        if not feature_cols:
            st.sidebar.error("請至少選擇一個特徵欄位再開始訓練。")
        else:
            with st.spinner(f"正在訓練「{ALGORITHM_SHORT_NAMES.get(algorithm, algorithm)}」..."):
                new_result = train_and_evaluate(df, sidebar_config)
            st.session_state["trained_result"] = new_result
            comp_map: dict[str, TrainResult] = dict(
                st.session_state.get("comparison_results", {})
            )
            # 若特徵/目標/測試集設定變動，同步重算比較表以保持基準一致
            selected_compare: list[str] = st.session_state.get(
                "compare_algos", ALGORITHM_OPTIONS
            ) or [algorithm]
            if comp_map:
                any_old = next(iter(comp_map.values()))
                same_split = (
                    any_old.config.target_col == sidebar_config.target_col
                    and any_old.config.feature_cols == sidebar_config.feature_cols
                    and any_old.config.test_size == sidebar_config.test_size
                    and any_old.config.scale_numeric == sidebar_config.scale_numeric
                    and any_old.config.n_estimators == sidebar_config.n_estimators
                )
                if not same_split:
                    comp_map = compare_models(df, sidebar_config, selected_compare)
            comp_map[algorithm] = new_result
            st.session_state["comparison_results"] = comp_map

    # ── 主畫面標題與頁籤 ──
    st.title("廣告投放 → 銷售額預測平台")
    st.caption("上傳資料、選擇模型、檢視成效，並用滑桿即時模擬不同預算組合的銷售額。")

    trained_result: TrainResult | None = st.session_state.get("trained_result")
    if trained_result is not None and trained_result.config != sidebar_config:
        st.info(
            "左側參數或特徵已變更，請點擊「開始訓練模型」以套用最新設定更新評估與預測結果。",
            title="設定已變更",
        )

    tab_overview, tab_eda, tab_train, tab_predict = st.tabs(
        ["資料概覽", "探索分析", "模型訓練與評估", "銷售額預測"],
        default="模型訓練與評估",
        on_change="rerun",
        key="main_tabs",
    )

    if tab_overview.open:
        with tab_overview:
            render_overview_tab(df, target_col)

    if tab_eda.open:
        with tab_eda:
            render_eda_tab(df, target_col, feature_cols)

    if tab_train.open:
        with tab_train:
            if trained_result is None:
                st.warning("請至少選擇一個特徵欄位並點擊左側「開始訓練模型」。")
            else:
                render_train_eval_tab(df, trained_result, sidebar_config)

    if tab_predict.open:
        with tab_predict:
            if trained_result is None:
                st.warning("請先完成模型訓練後再進行銷售額模擬預測。")
            else:
                render_predict_tab(df, trained_result)


main()
