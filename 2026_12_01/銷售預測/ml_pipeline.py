"""廣告投放銷售額預測之機器學習資料處理、訓練、評估與推論模組。"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import time
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "advSale.csv"
INFLUENCER_COL = "網紅廣告"
INFLUENCER_ORDER = ["小於一萬", "一萬到十萬", "十萬到百萬", "大於百萬"]

ALGORITHM_OPTIONS: list[str] = [
    "隨機森林 Random Forest",
    "線性迴歸 Linear Regression",
    "梯度提升 Gradient Boosting",
]

ALGORITHM_SHORT_NAMES: dict[str, str] = {
    "線性迴歸 Linear Regression": "線性迴歸",
    "隨機森林 Random Forest": "隨機森林",
    "梯度提升 Gradient Boosting": "梯度提升",
}

TREE_ALGORITHMS: set[str] = {
    "隨機森林 Random Forest",
    "梯度提升 Gradient Boosting",
}


@dataclass(frozen=True)
class TrainConfig:
    """封裝單次模型訓練與前處理設定。"""

    target_col: str
    feature_cols: tuple[str, ...]
    algorithm: str
    n_estimators: int = 200
    test_size: float = 0.2
    scale_numeric: bool = True
    random_state: int = 42


@dataclass
class TrainResult:
    """封裝訓練完成的管線模型、評估指標與中介資料。"""

    config: TrainConfig
    short_name: str
    pipeline: Pipeline
    r2: float
    rmse: float
    mae: float
    train_count: int
    test_count: int
    train_time_sec: float
    eval_df: pd.DataFrame
    feature_importances: pd.DataFrame
    numeric_cols: list[str]
    categorical_cols: list[str]
    category_orders: dict[str, list[str]]


def load_csv_data(source: Path | bytes) -> pd.DataFrame:
    """載入 CSV 資料，依序嘗試常見中文編碼避免亂碼。"""
    encodings = ("utf-8-sig", "utf-8", "cp950", "big5")
    last_error: Exception | None = None

    for enc in encodings:
        try:
            if isinstance(source, Path):
                return pd.read_csv(source, encoding=enc)
            return pd.read_csv(BytesIO(source), encoding=enc)
        except UnicodeDecodeError as exc:
            last_error = exc

    if last_error is not None:
        raise last_error
    raise ValueError("無法讀取指定的 CSV 資料來源。")


def infer_column_types(
    df: pd.DataFrame, columns: list[str]
) -> tuple[list[str], list[str]]:
    """將指定欄位區分為數值型與類別型欄位。"""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in columns:
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(
            df[col]
        ):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def get_category_order(df: pd.DataFrame, col: str) -> list[str]:
    """取得類別欄位的順序編碼清單。"""
    raw_values = [str(v) for v in df[col].dropna().unique().tolist()]
    if col == INFLUENCER_COL and raw_values and set(raw_values).issubset(set(INFLUENCER_ORDER)):
        return list(INFLUENCER_ORDER)
    return sorted(raw_values)


def build_preprocessor(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool,
) -> tuple[ColumnTransformer, dict[str, list[str]]]:
    """建立數值與類別特徵前處理 ColumnTransformer。"""
    transformers: list[tuple[str, Any, list[str]]] = []
    category_orders: dict[str, list[str]] = {}

    if numeric_cols:
        num_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median"))
        ]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric_cols))

    if categorical_cols:
        categories_list: list[list[str]] = []
        for col in categorical_cols:
            order = get_category_order(df, col)
            category_orders[col] = order
            categories_list.append(order)

        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=cast(Any, categories_list),
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor, category_orders


def build_estimator(
    algorithm: str, n_estimators: int, random_state: int = 42
) -> Any:
    """依選擇的演算法建立迴歸評估器。"""
    if algorithm == "線性迴歸 Linear Regression":
        return LinearRegression()
    if algorithm == "隨機森林 Random Forest":
        return RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )
    if algorithm == "梯度提升 Gradient Boosting":
        return GradientBoostingRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
        )
    raise ValueError(f"不支援的演算法：{algorithm}")


def compute_feature_importances(
    pipeline: Pipeline,
    ordered_features: list[str],
    X_train: pd.DataFrame,
) -> pd.DataFrame:
    """計算特徵重要度並正規化為百分比。"""
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocess"]

    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        X_transformed = preprocessor.transform(X_train)
        if hasattr(X_transformed, "toarray"):
            X_dense = np.asarray(X_transformed.toarray(), dtype=float)
        else:
            X_dense = np.asarray(X_transformed, dtype=float)
        stds = np.std(X_dense, axis=0)
        safe_stds = np.where(stds > 0, stds, 1.0)
        coefs = np.abs(np.asarray(model.coef_, dtype=float).ravel())
        raw = coefs * safe_stds
    else:
        raw = np.ones(len(ordered_features), dtype=float)

    total = float(np.sum(raw))
    if total <= 0:
        norm = np.full(len(ordered_features), 1.0 / max(len(ordered_features), 1))
    else:
        norm = raw / total

    importance_df = pd.DataFrame(
        {
            "特徵": ordered_features,
            "重要度": norm,
            "佔比(%)": np.round(norm * 100.0, 2),
        }
    )
    return importance_df.sort_values(by="重要度", ascending=False).reset_index(
        drop=True
    )


def train_and_evaluate(df: pd.DataFrame, config: TrainConfig) -> TrainResult:
    """執行資料切分、模型訓練、測試集評估與特徵重要度分析。"""
    if not config.feature_cols:
        raise ValueError("請至少選擇一個特徵欄位。")
    if config.target_col not in df.columns:
        raise ValueError(f"找不到目標欄位：{config.target_col}")
    if not pd.api.types.is_numeric_dtype(df[config.target_col]):
        raise ValueError(f"目標欄位「{config.target_col}」必須為數值型態。")

    clean_df = df.dropna(subset=[config.target_col]).copy()
    feature_list = list(config.feature_cols)
    numeric_cols, categorical_cols = infer_column_types(clean_df, feature_list)

    X = clean_df[feature_list].copy()
    for col in categorical_cols:
        X[col] = X[col].astype(str)
    y = clean_df[config.target_col].astype(float)

    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
    )
    X_train = cast(pd.DataFrame, X_train_raw)
    X_test = cast(pd.DataFrame, X_test_raw)
    y_train = cast(pd.Series, y_train_raw)
    y_test = cast(pd.Series, y_test_raw)

    preprocessor, category_orders = build_preprocessor(
        X_train,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        scale_numeric=config.scale_numeric,
    )
    estimator = build_estimator(
        algorithm=config.algorithm,
        n_estimators=config.n_estimators,
        random_state=config.random_state,
    )
    pipeline = Pipeline([("preprocess", preprocessor), ("model", estimator)])

    start_time = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_time_sec = time.perf_counter() - start_time

    y_pred = np.asarray(pipeline.predict(X_test), dtype=float)
    y_true = np.asarray(y_test, dtype=float)

    r2 = float(r2_score(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))

    eval_df = pd.DataFrame(
        {
            "實際值": y_true,
            "預測值": y_pred,
            "誤差": y_pred - y_true,
        }
    )

    ordered_features = numeric_cols + categorical_cols
    feature_importances = compute_feature_importances(
        pipeline=pipeline,
        ordered_features=ordered_features,
        X_train=X_train,
    )

    return TrainResult(
        config=config,
        short_name=ALGORITHM_SHORT_NAMES.get(config.algorithm, config.algorithm),
        pipeline=pipeline,
        r2=r2,
        rmse=rmse,
        mae=mae,
        train_count=len(X_train),
        test_count=len(X_test),
        train_time_sec=train_time_sec,
        eval_df=eval_df,
        feature_importances=feature_importances,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        category_orders=category_orders,
    )


def compare_models(
    df: pd.DataFrame, base_config: TrainConfig, algorithms: list[str]
) -> dict[str, TrainResult]:
    """在相同資料切分與前處理設定下，一次訓練並比較多個演算法。"""
    results: dict[str, TrainResult] = {}
    for algo in algorithms:
        algo_cfg = TrainConfig(
            target_col=base_config.target_col,
            feature_cols=base_config.feature_cols,
            algorithm=algo,
            n_estimators=base_config.n_estimators,
            test_size=base_config.test_size,
            scale_numeric=base_config.scale_numeric,
            random_state=base_config.random_state,
        )
        results[algo] = train_and_evaluate(df, algo_cfg)
    return results


def build_comparison_dataframe(results: dict[str, TrainResult]) -> pd.DataFrame:
    """將多模型比較結果整理為顯示用 DataFrame。"""
    display_order = [
        "線性迴歸 Linear Regression",
        "隨機森林 Random Forest",
        "梯度提升 Gradient Boosting",
    ]
    rows: list[dict[str, str | float]] = []
    ordered_keys = [k for k in display_order if k in results] + [
        k for k in results if k not in display_order
    ]
    for algo in ordered_keys:
        res = results[algo]
        rows.append(
            {
                "模型": res.short_name,
                "R²": res.r2,
                "RMSE": res.rmse,
                "MAE": res.mae,
                "訓練時間 (秒)": res.train_time_sec,
            }
        )
    return pd.DataFrame(rows)


def predict_single(
    result: TrainResult, input_values: dict[str, float | str]
) -> float:
    """根據單筆特徵輸入值進行銷售額預測。"""
    feature_list = list(result.config.feature_cols)
    row_data: dict[str, list[Any]] = {}
    for col in feature_list:
        val = input_values[col]
        row_data[col] = [str(val) if col in result.categorical_cols else float(val)]
    row_df = pd.DataFrame(row_data)
    prediction = result.pipeline.predict(row_df)
    return float(np.asarray(prediction, dtype=float)[0])


def predict_batch(result: TrainResult, df_input: pd.DataFrame) -> pd.DataFrame:
    """對整份 DataFrame 進行批次銷售額預測。"""
    feature_list = list(result.config.feature_cols)
    missing = [col for col in feature_list if col not in df_input.columns]
    if missing:
        raise ValueError(f"上傳資料缺少訓練所需特徵欄位：{', '.join(missing)}")

    X = df_input[feature_list].copy()
    for col in result.categorical_cols:
        X[col] = X[col].astype(str)

    preds = np.asarray(result.pipeline.predict(X), dtype=float)
    output_df = df_input.copy()
    output_df[f"預測_{result.config.target_col}"] = np.round(preds, 2)
    return output_df


def compute_sensitivity_curve(
    result: TrainResult,
    base_inputs: dict[str, float | str],
    vary_col: str,
    min_val: float,
    max_val: float,
    steps: int = 40,
) -> pd.DataFrame:
    """固定其他預算，計算單一廣告通路在區間內的預測敏感度曲線。"""
    grid_vals = np.linspace(min_val, max_val, steps)
    feature_list = list(result.config.feature_cols)

    records: list[dict[str, float | str]] = []
    for v in grid_vals:
        item = dict(base_inputs)
        item[vary_col] = float(v)
        records.append(item)

    batch_df = pd.DataFrame(records)[feature_list]
    for col in result.categorical_cols:
        batch_df[col] = batch_df[col].astype(str)

    preds = np.asarray(result.pipeline.predict(batch_df), dtype=float)
    return pd.DataFrame({vary_col: grid_vals, "預測值": preds})
