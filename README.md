# Anatomy of Self-Attention

## Chapter 10 — Multi-Head Attention

PART IV — ADVANCED ARCHITECTURE · 第四部分　進階架構

## Lab 06 — Multi-Head Attention from Scratch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZIRUL-0902/anatomy-of-self-attention-ch10/blob/main/notebooks/lab06-multi-head-attention-from-scratch.ipynb)

[View Source on GitHub](https://github.com/ZIRUL-0902/anatomy-of-self-attention-ch10/blob/main/notebooks/lab06-multi-head-attention-from-scratch.ipynb) · [在 Colab 開啟 Google Drive 副本](https://colab.research.google.com/drive/1-QjOH2GQpqi6I-kT2IMi-t38_-uQa6i0)

[開啟已執行的 Notebook](notebooks/lab06-multi-head-attention-from-scratch.ipynb) · [驗證報告](reports/lab06-validation-report.md) · [數值資料](reports/lab06-intermediate-results.json) · [Obsidian 入口](integration/lab06-obsidian-integration.md)

在 `the robot moves` 中，第二個 Query 經兩組投影後，來源權重的最大值分別出現在 `the` 和 `robot`。這兩組權重如何產生同一個 token 的四維輸出？本實驗用 NumPy 沿著兩條計算路徑逐項驗算，再把指定 Head 的輸出歸零，測量局部影響。

![兩個 Head 的 QKV、注意力權重與聚合結果](assets/figures/ch10/ch10-03-parallel-head-attention-heatmaps.png)

### 先看實驗，再看程式

| 實驗 | 讀者要驗證的問題 | 對應章節 |
|---|---|---|
| 01 | 每個 Head 如何讀取完整輸入？雙線性分數如何得到？ | 10.1–10.3 |
| 02 | 先拼接權重再投影，會改變結果嗎？ | 10.4 |
| 03 | 形狀正確時，怎麼知道每個元素放對位置？ | 10.4 |
| 04 | 每個 Query 在哪一軸獨立正規化？ | 10.5 |
| 05 | 如何由輸出投影的橫列區塊預測 Head 消融後的變化？ | 10.6–10.7、10.10 |
| 06 | 批次運算是否與逐筆、逐頭的結果相同？ | 10.8–10.9 |
| 07 | 如何分開探索架構規模與個別 Query 的輸出變化？ | 10.9–10.10 |
| 08 | 改變 Head 數時，什麼條件能維持參數量？ | 10.9 |

### 輸入、軸與假設

數學向量採直向量，序列將每個 token 存為一個橫列。數學編號從 1 開始，程式索引從 0 開始。$D=d_{\mathrm{model}}$。

```python
import numpy as np

X = np.array([[0.2, 0.1, -0.4, 0.7],
              [0.3, 0.8,  0.1, -0.2],
              [0.6,-0.1,  0.5, 0.4]], dtype=np.float64)
X_batch = np.stack([X, X[::-1]])
```

主例取 $B=2,n=3,D=4,h=2,d_k=d_v=2$。Head 1 延續前章 Q、K，取原三維 V 的前兩個特徵。另用亂數種子 42 檢驗 $B=3,n=5,D=6,h=2,d_k=2,d_v=3$。

- Q、K、V 的投影權重沿直欄拼接。拆頭時由 $(B,n,hd)$ 依序得到 $(B,n,h,d)$、$(B,h,n,d)$。Q、K 採 $d_k$，V 採 $d_v$。
- $A=\operatorname{softmax}_{-1}(QK^{\mathsf T}/\sqrt{d_k})$，只轉置 K 的最後兩軸。每個 Batch、Head、Query 各自沿來源軸正規化。
- $Z=AV$ 先交換 Head 與位置軸，再拼成 $C$。本章 $C$ 表示拼接特徵，與 Chapter 07 的逐來源貢獻張量用途不同。$Y=CW_O$ 僅在同一位置混合特徵。
- 實作範圍限於無遮罩、無位置運算的 Self-Attention 子層。無 bias、dropout、殘差、正規化、FFN、訓練與梯度。bias 只列入理論參數比較。
- 使用有限實數和 float64。穩定 Softmax 無法修復先前矩陣乘法的溢位。人工投影所得的熱力圖及局部消融不能推論模型的語言功能或下游任務重要性。

### 檔案位置

| 路徑 | 內容 |
|---|---|
| `notebooks/lab06-multi-head-attention-from-scratch.ipynb` | 獨立教材、兩個互動模式、八題練習及參考解答 |
| `assets/figures/ch10/` | Figure 10-1 至 10-4，四張 4800 × 2700 PNG |
| `scripts/generate_ch10_figures.py` | 依 Notebook 重算圖表與數值證據 |
| `tests/test_lab06.py` | unittest 測試與圖像檢查 |
| `reports/lab06-intermediate-results.json` | 完整精度中間值、逐項誤差、形狀及不變量 |
| `reports/lab06-validation-report.md` | 本次環境、測試與稽核結果 |
| `integration/lab06-obsidian-integration.md` | 章節入口、圖說與發布步驟 |
| `requirements.txt` | 本機驗證直接相依版本 |

### 在本機重現

在本目錄以 Python 3.12 執行。以下為 macOS 或 Linux 的 shell 指令。安裝相依套件後，實驗不需要網路、資料集、模型檔或 GPU。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

若使用 JupyterLab，可在已安裝該前端的環境選用上述 Python 核心，重新啟動並執行全部儲存格。以下指令在暫存目錄啟動全新核心，驗證 Notebook，保留原檔。

```bash
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

path = Path("notebooks/lab06-multi-head-attention-from-scratch.ipynb")
book = nbformat.read(path, as_version=4)
nbformat.validate(book)
book.metadata.pop("widgets", None)
with TemporaryDirectory() as work:
    km = KernelManager(kernel_name="python3", transport="ipc", ip=str(Path(work)/"kernel"))
    client = NotebookClient(book, km=km, timeout=120, allow_errors=False,
                            resources={"metadata": {"path": work}})
    try:
        client.execute()
    finally:
        if km.has_kernel:
            km.shutdown_kernel(now=True)
nbformat.validate(book)
cells = [c for c in book.cells if c.cell_type == "code"]
assert [c.execution_count for c in cells] == list(range(1, len(cells)+1))
print(len(cells), cells[-1].outputs[-1].text)
PY
```

### 測試、產圖與數值匯出

```bash
python -m unittest discover -s tests -v
python scripts/generate_ch10_figures.py
python scripts/generate_ch10_figures.py --results-only
```

第一行測試現有交付檔，另在暫存目錄測試重建。第二行更新四張 PNG 和 JSON。第三行只更新 JSON。可加 `--output` 指定圖檔目錄、`--results` 指定 JSON 路徑。不同系統的字型與渲染版本可能改變 PNG 位元組。驗證報告記錄此版本的實測結果，重跑命令不會重寫報告。

Notebook 是數值定義的唯一來源。腳本只執行已檢閱的 `lab-definition` 程式格，測試使用相同載入器。標籤本身沒有隔離能力，請先審查來源再執行。圖檔和 JSON 都從權重重新計算，印刷小數只用來驗證。

### Obsidian 與 Google Colab

入口文件列出正文四個原有嵌入位置。保留原圖說與編號，將現有的 Lab 06 存取資訊更新一次即可。Notebook 可單檔開啟，不依賴本機腳本。若前端無法顯示互動控制項，可用靜態圖或直接呼叫 `architecture` 與 `inspect_head`。

本機 Notebook 與 Chrome／JupyterLab 操作已驗證。GitHub 儲存庫與 Google Drive 副本均採私人存取。從 GitHub 在 Colab 開啟時，請使用具有儲存庫讀取權限的 GitHub 帳號授權。Drive 副本使用 Google 帳號的檔案權限。

Locally executed and designed for Google Colab compatibility; actual Colab execution has not been verified.
