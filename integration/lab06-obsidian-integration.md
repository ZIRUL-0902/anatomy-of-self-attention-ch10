## Code Lab — Lab 06: Multi-Head Attention from Scratch

用同一組 `the robot moves` 輸入，先分別計算兩個 Head，再把相同運算改寫為支援 Batch 的 NumPy 實作。從第二個 Query 出發，追蹤權重如何變成四維輸出，並預測將其中一個 Head 歸零的效果。

### Learning Objectives

- 逐元素核對獨立投影與 Packed Projection，判斷索引排列是否正確。
- 在 $d_k\ne d_v$ 時，驗證批次運算、沿來源軸的 Softmax 與特徵拼接。
- 利用 $Y=\sum_r Z^{[r]}W_O^{[r]}$ 說明局部消融的效果與限制。
- 區分投影參數量與顯式 Attention Weights 的理論儲存量。

### Environment

使用 Python 3、NumPy、Matplotlib、IPython 與 ipywidgets，CPU 即可。由上往下全部執行。若控制項無法顯示，實驗 07 仍提供靜態對照與可修改的函式參數。

### Notebook Access

本機檔案為 `notebooks/lab06-multi-head-attention-from-scratch.ipynb`。

> [!NOTE] 驗證與發布狀態
> 本機已執行 8 個實驗與 35 個程式儲存格，43 項測試全數通過。Chrome 與 JupyterLab 已驗證兩個互動模式。尚未在 Google Colab 實際執行。
>
> GitHub 儲存庫與 Google Drive 副本均採私人存取。請使用對應平台上具有讀取權限的帳號。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZIRUL-0902/anatomy-of-self-attention-ch10/blob/main/notebooks/lab06-multi-head-attention-from-scratch.ipynb)

[View Source on GitHub](https://github.com/ZIRUL-0902/anatomy-of-self-attention-ch10/blob/main/notebooks/lab06-multi-head-attention-from-scratch.ipynb)

[在 Colab 開啟 Google Drive 副本](https://colab.research.google.com/drive/1-QjOH2GQpqi6I-kT2IMi-t38_-uQa6i0)

### 教材整合

1. 第 10 章在 10.10 後已有 Lab 06 段落。保留 Table 10-11、Table 10-12 與既有教學內容，只更新原來的 Notebook Access 小節。若另建獨立實驗筆記，可直接使用上方入口。
2. GitHub 原始檔和 Open in Colab 按鈕指向同一個 main 分支上的 Notebook。Drive 副本可用上方的獨立連結開啟。

### 圖片位置與原文圖說

將 `assets/figures/ch10/` 內四張 PNG 放入使用中的 Vault 附件目錄，保留檔名。正文已有下列嵌入，以下只供逐項核對，無須再次貼入正文。

#### 10.1.3

![[ch10-01-single-vs-multi-head-aggregation.png]]

*Figure 10-1. 單頭注意力對所有 Value Features 使用相同的來源權重，而兩個獨立 Head 可以分別建立不同的聚合係數。*

#### 10.4.5

![[ch10-02-head-splitting-tensor-layout.png]]

*Figure 10-2. Packed Projection 經過 Reshape 與 Transpose 後，將原本合併的特徵軸轉換為獨立 Head Axis。所有數值保持不變，只有索引結構及軸排列發生變化。*

#### 10.5.4

![[ch10-03-parallel-head-attention-heatmaps.png]]

*Figure 10-3. 兩個 Attention Heads 接收相同輸入，但因投影矩陣不同而產生不同的注意力分布及輸出表徵。*

#### 10.7.3

![[ch10-04-head-concatenation-output-projection.png]]

*Figure 10-4. 不同 Attention Heads 的輸出沿 Feature Axis 拼接，再經由 Output Projection 建立同時整合兩個 Heads 特徵的最終表示。*
