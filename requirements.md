# 專案套件清單 (Requirements)

本文件與 `pyproject.toml` 及 `uv` 虛擬環境保持同步（Python `>=3.12`）。

## 主要相依套件 (`[project.dependencies]`)

| 套件名稱 | `pyproject.toml` 規格 | 目前安裝版本 | 用途說明 |
| :--- | :--- | :--- | :--- |
| `streamlit` | `>=1.67.0` | `1.67.0` | 互動式網頁應用程式與資料儀表板框架（含 `altair`、`pandas`、`numpy` 等核心相依套件） |
| `scikit-learn` | `>=1.9.1` | `1.9.1` | 機器學習資料前處理、迴歸模型訓練與評估指標計算 |

## 開發相依套件 (`[dependency-groups.dev]`)

| 套件名稱 | `pyproject.toml` 規格 | 目前安裝版本 | 用途說明 |
| :--- | :--- | :--- | :--- |
| `basedpyright` | `>=1.40.2` | `1.40.2` | Python 靜態型別檢查工具 |
| `jupyterlab-lsp` | `>=5.3.0` | `5.3.0` | JupyterLab 語言伺服器擴充支援 |

## 常用環境指令

```bash
# 安裝與同步環境
uv sync

# 新增套件後請同步更新本文件
uv add <套件名稱>
```
