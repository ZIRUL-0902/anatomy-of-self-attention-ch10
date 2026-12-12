# Lab 06 Validation Report

## 1. Task Summary

**PASS · 本機工程驗收**　CODEX-CH10-LAB06，PART IV — ADVANCED ARCHITECTURE，Chapter 10. Multi-Head Attention。以純 NumPy 建立向量化與逐筆逐頭兩條計算路徑。八個實驗、八題參考解答及四張教學圖已完成。完整跨章原始文稿稽核為 PARTIAL PASS。實際 Colab 執行為 NOT TESTED。

## 2. Execution Environment

macOS-27.2.1-arm64-arm-64bit，Python 3.12.16，CPU，主計算使用 float64。隨機測試採 `np.random.default_rng(42)`。`python -m pip check` 未發現相依性衝突。

| 套件 | 實測版本 |
| --- | --- |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |
| ipywidgets | 8.1.9 |
| ipython | 9.19.1 |
| nbformat | 5.11.1 |
| nbclient | 0.11.0 |
| ipykernel | 7.4.0 |
| jupyter_client | 8.10.0 |
| Pillow | 13.0.0 |
| matplotlib-inline | 0.2.2 |
| JupyterLab | 4.6.7 |
| Chrome | 158.0.8127.108 |

## 3. Deliverables

以下路徑均相對於 `anatomy-of-self-attention-ch10/`。Notebook 是唯一的教材數值定義來源，圖檔與測試只載入標記為 `lab-definition` 的程式格。

| 檔案 | 存在檢查 |
| --- | --- |
| `README.md` | PASS |
| `requirements.txt` | PASS |
| `notebooks/lab06-multi-head-attention-from-scratch.ipynb` | PASS |
| `assets/figures/ch10/ch10-01-single-vs-multi-head-aggregation.png` | PASS |
| `assets/figures/ch10/ch10-02-head-splitting-tensor-layout.png` | PASS |
| `assets/figures/ch10/ch10-03-parallel-head-attention-heatmaps.png` | PASS |
| `assets/figures/ch10/ch10-04-head-concatenation-output-projection.png` | PASS |
| `scripts/generate_ch10_figures.py` | PASS |
| `tests/test_lab06.py` | PASS |
| `reports/lab06-validation-report.md` | PASS |
| `reports/lab06-intermediate-results.json` | PASS |
| `integration/lab06-obsidian-integration.md` | PASS |

## 4. Independent QKV Verification

**PASS**　兩個 Head 都接收完整的 $X$，三種獨立投影均由 $(3,4)(4,2)$ 產生 $(3,2)$。以下各表按第一筆資料的 `the, robot, moves` 排列。Expected 為題定值，Computed 最多顯示 15 位有效數字。誤差以未截短的 float64 計算，兩種容差皆取 `rtol=0`。JSON 保留可還原的完整數值。

| Head | rank(M) | 雙線性分數與直接點積最大差 |
| --- | --- | --- |
| 1 | 2 | 1.110223e-16 |
| 2 | 2 | 0 |

| 矩陣 | 形狀 | 絕對容差 | 最大絕對誤差 | 結果 |
| --- | --- | --- | --- | --- |
| `Q1` | `(3, 2)` | 1e-12 | 1.110223e-16 | PASS |
| `K1` | `(3, 2)` | 1e-12 | 1.110223e-16 | PASS |
| `V1` | `(3, 2)` | 1e-12 | 1.110223e-16 | PASS |
| `Q2` | `(3, 2)` | 1e-12 | 0 | PASS |
| `K2` | `(3, 2)` | 1e-12 | 0 | PASS |
| `V2` | `(3, 2)` | 1e-12 | 0 | PASS |

#### Q1

```text
Expected
[-0.2  0.8]
[0.4  0.6]
[1.1  0.3]
Computed
[-0.2  0.8]
[0.4  0.6]
[1.1  0.3]
```

#### K1

```text
Expected
[0.8  0.6]
[0.6  0.2]
[0.3  0.1]
Computed
[0.8  0.6]
[0.6  0.2]
[0.3  0.1]
```

#### V1

```text
Expected
[0.9  -0.6]
[0.1  1]
[1  -0.5]
Computed
[0.9  -0.6]
[0.1  1]
[1  -0.5]
```

#### Q2

```text
Expected
[0.2  -0.4]
[0.3  0.1]
[0.6  0.5]
Computed
[0.2  -0.4]
[0.3  0.1]
[0.6  0.5]
```

#### K2

```text
Expected
[0.1  0.7]
[0.8  -0.2]
[-0.1  0.4]
Computed
[0.1  0.7]
[0.8  -0.2]
[-0.1  0.4]
```

#### V2

```text
Expected
[-0.4  0.7]
[0.1  -0.2]
[0.5  0.4]
Computed
[-0.4  0.7]
[0.1  -0.2]
[0.5  0.4]
```

## 5. Packed Projection Equivalence

**PASS**　沿直欄依 Head 順序拼接權重。對兩筆輸入均驗證 $X[W_1\ W_2]=[XW_1\ XW_2]$。測試另將三種投影合併後按各自實際寬度重新取出。

| 輸出 | 與各 Head 獨立投影拼接的最大差 |
| --- | --- |
| `Q_packed` | 0 |
| `K_packed` | 0 |
| `V_packed` | 0 |

| 矩陣 | 形狀 | 絕對容差 | 最大絕對誤差 | 結果 |
| --- | --- | --- | --- | --- |
| `W_Q` | `(4, 4)` | 1e-12 | 0 | PASS |
| `W_K` | `(4, 4)` | 1e-12 | 0 | PASS |
| `W_V` | `(4, 4)` | 1e-12 | 0 | PASS |
| `Q_packed` | `(3, 4)` | 1e-12 | 1.110223e-16 | PASS |

#### W_Q

```text
Expected
[1  0  1  0]
[0  1  0  0]
[1  0  0  1]
[0  1  0  0]
Computed
[1  0  1  0]
[0  1  0  0]
[1  0  0  1]
[0  1  0  0]
```

#### W_K

```text
Expected
[0  1  0  0]
[1  0  1  0]
[0  -1  0  0]
[1  0  0  1]
Computed
[0  1  0  0]
[1  0  1  0]
[0  -1  0  0]
[1  0  0  1]
```

#### W_V

```text
Expected
[1  0  0  0]
[0  1  0  0]
[0  0  1  0]
[1  -1  0  1]
Computed
[1  0  0  0]
[0  1  0  0]
[0  0  1  0]
[1  -1  0  1]
```

#### Q_packed

```text
Expected
[-0.2  0.8  0.2  -0.4]
[0.4  0.6  0.3  0.1]
[1.1  0.3  0.6  0.5]
Computed
[-0.2  0.8  0.2  -0.4]
[0.4  0.6  0.3  0.1]
[1.1  0.3  0.6  0.5]
```

## 6. Tensor Layout and Index Mapping

**PASS**　先將最後一軸拆成 Head 和 Feature，再交換 Head 軸與位置軸。逐元素檢查 $T_{\mathrm{heads}}[b,r,i,f]=T_{\mathrm{packed}}[b,i,rd+f]$，反向操作恢復原值。

| 輸入 | 元素數 | 直接 reshape 的錯位數 | 往返相等 |
| --- | --- | --- | --- |
| `Q_packed` | 24 | 16 | True |
| `K_packed` | 24 | 16 | True |
| `V_packed` | 24 | 16 | True |
| `sentinel` | 24 | 16 | True |

原稿的 `Q_packed[0,2,2]` 與 `Q[0,1,2,0]` 同為 0.6，但錯誤寫法恰好也會在此處得到 0.6。補測 `[0,1,0,0]` 時，正確值 0.2，直接 reshape 得 0.3。對應整數張量分別為 2 和 6。原稿映射正確，不需變更數值。

## 7. Canonical Attention Numerical Verification

**PASS**　所有注意力分布各自沿最後一軸正規化。各 Head 使用自身 Query 寬度進行縮放。印刷值只供比對，下游計算都從完整精度結果繼續。

兩筆資料共 12 個來源分布，列和與 1 的最大差為 1.110223e-16。

| 矩陣 | 形狀 | 絕對容差 | 最大絕對誤差 | 結果 |
| --- | --- | --- | --- | --- |
| `S1` | `(3, 3)` | 1e-12 | 2.220446e-16 | PASS |
| `L1` | `(3, 3)` | 1e-08 | 4.376269e-09 | PASS |
| `A1` | `(3, 3)` | 1e-08 | 4.532507e-09 | PASS |
| `Z1` | `(3, 2)` | 1e-08 | 2.062778e-09 | PASS |
| `S2` | `(3, 3)` | 1e-12 | 5.551115e-17 | PASS |
| `L2` | `(3, 3)` | 1e-08 | 3.149112e-09 | PASS |
| `A2` | `(3, 3)` | 1e-08 | 4.013790e-09 | PASS |
| `Z2` | `(3, 2)` | 1e-08 | 3.309212e-09 | PASS |
| `C` | `(3, 4)` | 1e-08 | 3.309212e-09 | PASS |
| `Y` | `(3, 4)` | 1e-08 | 4.725792e-09 | PASS |

#### S1

```text
Expected
[0.32  0.04  0.02]
[0.68  0.36  0.18]
[1.06  0.72  0.36]
Computed
[0.32  0.04  0.02]
[0.68  0.36  0.18]
[1.06  0.72  0.36]
```

#### L1

```text
Expected
[0.22627417  0.02828427  0.01414214]
[0.48083261  0.25455844  0.12727922]
[0.74953319  0.50911688  0.25455844]
Computed
[0.226274169979695  0.0282842712474619  0.0141421356237309]
[0.480832611206852  0.254558441227157  0.127279220613579]
[0.74953318805774  0.509116882454314  0.254558441227157]
```

#### A1

```text
Expected
[0.38033862  0.31202149  0.30763989]
[0.40004994  0.31903959  0.28091047]
[0.41738200  0.32818765  0.25443035]
Computed
[0.380338618245564  0.312021488189441  0.307639893564995]
[0.400049938615379  0.319039594532507  0.280910466852115]
[0.417381998069391  0.32818765358674  0.254430348343869]
```

#### Z1

```text
Expected
[0.68114680  -0.07000163]
[0.67285937  -0.06144560]
[0.66289291  -0.04945672]
Computed
[0.681146798804946  -0.0700016295403945]
[0.672859371059206  -0.0614456020627781]
[0.662892911964995  -0.0494567194268296]
```

#### S2

```text
Expected
[-0.26  0.24  -0.18]
[0.1  0.22  0.01]
[0.41  0.38  0.14]
Computed
[-0.26  0.24  -0.18]
[0.1  0.22  0.01]
[0.41  0.38  0.14]
```

#### L2

```text
Expected
[-0.18384776  0.16970563  -0.12727922]
[0.07071068  0.15556349  0.00707107]
[0.28991378  0.26870058  0.09899495]
Computed
[-0.183847763108502  0.169705627484771  -0.127279220613579]
[0.0707106781186547  0.15556349186104  0.00707106781186548]
[0.289913780286484  0.268700576850888  0.0989949493661166]
```

#### A2

```text
Expected
[0.28716503  0.40895718  0.30387779]
[0.33037101  0.35962762  0.31000136]
[0.35647957  0.34899714  0.29452329]
Computed
[0.287165030039131  0.408957181008554  0.303877788952314]
[0.330371012961428  0.35962762401379  0.310001363024782]
[0.356479568180001  0.348997138321966  0.294523293498033]
```

#### Z2

```text
Expected
[0.07796860  0.24077520]
[0.05881504  0.28333473]
[0.03956953  0.29754559]
Computed
[0.07796860056136  0.240775200406607]
[0.0588150387291991  0.283334729480154]
[0.0395695333092124  0.297545587460821]
```

#### C

```text
Expected
[0.68114680  -0.07000163  0.07796860  0.24077520]
[0.67285937  -0.06144560  0.05881504  0.28333473]
[0.66289291  -0.04945672  0.03956953  0.29754559]
Computed
[0.681146798804946  -0.0700016295403945  0.07796860056136  0.240775200406607]
[0.672859371059206  -0.0614456020627781  0.0588150387291991  0.283334729480154]
[0.662892911964995  -0.0494567194268296  0.0395695333092124  0.297545587460821]
```

#### Y

```text
Expected
[0.75911540  0.17077357  0.60317820  -0.31077683]
[0.73167441  0.22188913  0.61404433  -0.34478033]
[0.70246245  0.24808887  0.62332338  -0.34700231]
Computed
[0.759115399366306  0.170773570866212  0.603178198243586  -0.310776829947001]
[0.731674409788405  0.221889127417376  0.614044332330007  -0.344780331542932]
[0.702462445274208  0.248088868033991  0.623323378655783  -0.34700230688765]
```

## 8. Complete Tensor Shape Audit

**PASS**　預期值由一般公式推導，實測欄取執行中陣列的 `.shape`。另有一項測試故意交換 Q 的位置軸與 Head 軸，確認稽核能回報 FAIL。

| 符號 | 預期 Shape | 實測 Shape | 軸意義 | 結果 |
| --- | --- | --- | --- | --- |
| `X` | `(2, 3, 4)` | `(2, 3, 4)` | batch, position, model | PASS |
| `W_Q` | `(4, 4)` | `(4, 4)` | model, packed Q | PASS |
| `W_K` | `(4, 4)` | `(4, 4)` | model, packed K | PASS |
| `W_V` | `(4, 4)` | `(4, 4)` | model, packed V | PASS |
| `Q_packed` | `(2, 3, 4)` | `(2, 3, 4)` | batch, position, packed Q | PASS |
| `K_packed` | `(2, 3, 4)` | `(2, 3, 4)` | batch, position, packed K | PASS |
| `V_packed` | `(2, 3, 4)` | `(2, 3, 4)` | batch, position, packed V | PASS |
| `Q_reshaped` | `(2, 3, 2, 2)` | `(2, 3, 2, 2)` | batch, position, head, Q feature | PASS |
| `Q` | `(2, 2, 3, 2)` | `(2, 2, 3, 2)` | batch, head, query, Q feature | PASS |
| `K` | `(2, 2, 3, 2)` | `(2, 2, 3, 2)` | batch, head, source, K feature | PASS |
| `V` | `(2, 2, 3, 2)` | `(2, 2, 3, 2)` | batch, head, source, V feature | PASS |
| `K_T` | `(2, 2, 2, 3)` | `(2, 2, 2, 3)` | batch, head, K feature, source | PASS |
| `S` | `(2, 2, 3, 3)` | `(2, 2, 3, 3)` | batch, head, query, source | PASS |
| `L` | `(2, 2, 3, 3)` | `(2, 2, 3, 3)` | batch, head, query, source | PASS |
| `A` | `(2, 2, 3, 3)` | `(2, 2, 3, 3)` | batch, head, query, source | PASS |
| `Z_heads` | `(2, 2, 3, 2)` | `(2, 2, 3, 2)` | batch, head, query, V feature | PASS |
| `Z_transposed` | `(2, 3, 2, 2)` | `(2, 3, 2, 2)` | batch, query, head, V feature | PASS |
| `C` | `(2, 3, 4)` | `(2, 3, 4)` | batch, query, concatenated V | PASS |
| `W_O` | `(4, 4)` | `(4, 4)` | concatenated V, model | PASS |
| `Y` | `(2, 3, 4)` | `(2, 3, 4)` | batch, query, model | PASS |

## 9. Batch and Head Independence Verification

**PASS**　第二筆輸入的每個分量加 0.5，第二筆 Y 最大變化 1.501701565953。第一筆的 15 個張量最大差為 0.0，涵蓋 Q、K、V、A、Z_heads 與 Y。兩頭各自匹配與正規化，直到輸出投影才跨頭混合特徵。這種計算分離不保證共享輸入所產生的特徵在統計上獨立。

## 10. Reference Implementation Equivalence

**PASS**　參考實作以雙層迴圈分別切出每個樣本和每個 Head 的參數區塊，獨立推得 Q/K 寬度和 V 寬度，逐列正規化後用加權和計算輸出。測試暫時封鎖向量化 MHA、打分、拆頭與合併函式，逐頭路徑仍可運作。兩者共用基本驗證、矩陣乘法與穩定 Softmax。

主例採 `atol=1e-12, rtol=0`。另測 `B=3, n=5, D=6, h=2, d_k=2, d_v=3`，權重形狀依序為 (6,4)、(6,4)、(6,6)、(6,6)。亂數組採 `atol=rtol=1e-12`，為不同尺度的累加順序保留相對誤差，接近 0 時仍有固定絕對上限。

| 張量 | 主例最大差 | 異寬 Shape | 異寬最大差 |
| --- | --- | --- | --- |
| `Q` | 0 | `(3, 2, 5, 2)` | 8.881784e-16 |
| `K` | 0 | `(3, 2, 5, 2)` | 4.440892e-16 |
| `V` | 0 | `(3, 2, 5, 3)` | 8.881784e-16 |
| `K_T` | 0 | `(3, 2, 2, 5)` | 4.440892e-16 |
| `S` | 0 | `(3, 2, 5, 5)` | 3.552714e-15 |
| `L` | 0 | `(3, 2, 5, 5)` | 1.776357e-15 |
| `A` | 0 | `(3, 2, 5, 5)` | 2.220446e-16 |
| `Z_heads` | 1.110223e-16 | `(3, 2, 5, 3)` | 2.220446e-15 |
| `Q_packed` | 0 | `(3, 5, 4)` | 8.881784e-16 |
| `K_packed` | 0 | `(3, 5, 4)` | 4.440892e-16 |
| `V_packed` | 0 | `(3, 5, 6)` | 8.881784e-16 |
| `Q_reshaped` | 0 | `(3, 5, 2, 2)` | 8.881784e-16 |
| `Z_transposed` | 1.110223e-16 | `(3, 5, 2, 3)` | 2.220446e-15 |
| `C` | 1.110223e-16 | `(3, 5, 6)` | 2.220446e-15 |
| `Y` | 1.110223e-16 | `(3, 5, 6)` | 3.552714e-15 |

## 11. Mathematical Invariants

**PASS**　無遮罩與位置相關運算時，同步排列 Query 與來源會令 $A$ 變成 $PAP^{\mathsf T}$，因此 $Y$ 只重排位置。同步交換 Q/K/V 的 Head 直欄與 $W_O$ 的輸入橫列，輸出維持不變。單頭測試保留原本非單位矩陣的輸出投影。

| 核對項目 | 最大絕對誤差 |
| --- | --- |
| 反轉位置 A | 0 |
| 反轉位置 Y | 1.110223e-16 |
| 同步交換兩頭 Y | 0 |
| 單頭對照 | 0 |
| 輸出區塊加總 | 0 |
| head_1 消融差值 | 2.775558e-17 |
| head_2 消融差值 | 4.163336e-17 |

以第一筆的 `robot` 為例，固定 $A$ 與參數，從基準 $Z$ 的副本歸零指定 Head。下表檢查 $\Delta Y=-Z^{[r]}W_O^{[r]}$，度量只到本子層輸出。

| 歸零目標 | Δy | L2 |
| --- | --- | --- |
| head_1 | `[-0.67285937  0.0614456  -0.67285937  0.0614456 ]` | 0.95552634 |
| head_2 | `[-0.05881504 -0.28333473  0.05881504  0.28333473]` | 0.40923777 |

## 12. Parameter Count and Storage Verification

**PASS**　令 $D=d_{\mathrm{model}}$。QKV 共 $hD(2d_k+d_v)$，輸出投影為 $hd_vD$。不含 bias 共 $2hD(d_k+d_v)$。若加入四組 bias，另加 $h(2d_k+d_v)+D$。主例陣列實數量為 48 + 16 = 64，加上 bias 後理論值為 80。異寬組為 84 + 36 = 120。等寬 $D=768,h=12$ 時，無／有 bias 為 2,359,296／2,362,368。

固定 $D=512$，比較以下兩個無 bias 設定。

| Head 數 | 總寬 512 | 每頭 64 維 |
| --- | --- | --- |
| 1 | 1,048,576 | 131,072 |
| 2 | 1,048,576 | 262,144 |
| 4 | 1,048,576 | 524,288 |
| 8 | 1,048,576 | 1,048,576 |
| 16 | 1,048,576 | 2,097,152 |

當 $B=2,h=8,n=512$ 且型別為 float32，$Bhn^2$ 為 4,194,304 個元素，共 16,777,216 bytes，即 16 MiB。此為單一顯式權重張量的理論值，排除投影、輸出、暫存、訓練啟用值、梯度與配置成本。

等寬下，主要矩陣乘法合計 $O(BnD^2+Bn^2D)$，Softmax 為 $O(Bhn^2)$。未做速度與硬體記憶體基準測試。

## 13. Interactive Experiment Validation

**PASS**　數值測試涵蓋 12 種 Batch、Head、Query 組合、兩個消融目標及重設。最大架構只計算整數，配置陣列的常見入口在該測試中已封鎖。

**PASS**　以本機 Chrome 158.0.8127.108 在隔離的 JupyterLab 4.6.7 開啟交付檔副本，重啟核心並跑完 35 格程式，顯示 5 張靜態圖。操作過程無 JavaScript 頁面錯誤。

- Model 改為 4 時 Head 選項為 1、2、4。設定 16 筆、128 個位置、2 頭、float64，畫面顯示 4 MiB。再改為 4096 維、4096 頭、512 個位置，顯示理論值 131,072 MiB。
- 另選 Batch 2、Head 2、Query 1（moves），分別歸零 Head 1 和 Head 2。畫面上的差向量與 L2 均通過核對。重設後文字及 PNG 的 SHA-256 都恢復為初始值，另一路架構設定維持不變。

## 14. Automated Test Results

**PASS**　執行 `python -m unittest discover -s tests -v`，共 43 項，耗時 3.644 秒。通過 43，失敗 0，錯誤 0，跳過 0。

| 測試類別 | 通過數 |
| --- | --- |
| Artifacts | 8 |
| Boundaries | 11 |
| Canonical | 19 |
| Inspector | 5 |

涵蓋獨立與打包投影、完整索引、錯誤 reshape、來源正規化、極端 logits、乘法溢位、複數與空陣列、無效維度與索引、矩形權重、單一 token、批次、數學不變量、數值控制項、檔案內容及產圖重現。

## 15. Notebook Execution

**PASS**　執行前後皆使用 `nbformat.validate()`。nbclient 透過全新 `python3` 核心，以空白暫存目錄為工作目錄。共 56 格，其中 35 格程式執行序號由 1 至 35 連續，涵蓋八組實驗和參考解答。含啟停核心的耗時 1.201 秒。共 5 張靜態 PNG、2 組 widget view，標準錯誤輸出 0，例外 0。README 的獨立執行指令亦已通過。

另於記憶體副本模擬匯入 ipywidgets 失敗。再次啟動全新核心後完成 35 格程式，耗時 1.095 秒。保留 5 張靜態圖，互動輸出為 0。此測試只模擬缺少套件的分支。

交付 Notebook SHA-256 為 `062de9481e7c8a1900295cad4635b575da41358c8ac1b9ddcb6bc3284ae0272f`。

## 16. Scientific Visualization Validation

**PASS**　Matplotlib Agg、16 × 9 英吋、300 DPI，未裁切畫布。逐張檢視縮圖，另以 Pillow 驗證原始 PNG 尺寸和 DPI。測試直接核對圖中座標、矩陣文字與熱力圖物件。

| 檔名 | 像素 | 比例 | 資料來源 | 目視 |
| --- | --- | --- | --- | --- |
| `ch10-01-single-vs-multi-head-aggregation.png` | 4800 × 2700 | 16:9 | 固定 V、兩組 α 與實算凸組合 | PASS |
| `ch10-02-head-splitting-tensor-layout.png` | 4800 × 2700 | 16:9 | 兩筆 Q 的三種排列，72 個顯示值 | PASS |
| `ch10-03-parallel-head-attention-heatmaps.png` | 4800 × 2700 | 16:9 | 兩頭實算 Q、K、V、A、Z | PASS |
| `ch10-04-head-concatenation-output-projection.png` | 4800 × 2700 | 16:9 | 兩頭 Z 與 C、W_O、Y | PASS |

Figure 10-1 的兩軸同比例，已移開原本貼近線段的數字標籤。Figure 10-2 的紫色標記保留同一個 0.6。Figure 10-3 共用 $[0,1]$ 色階，橫列為 Query，直欄為來源。Figure 10-4 框選第二個 token，保留負號與前後兩組特徵。以 `python scripts/generate_ch10_figures.py` 重建，另在暫存路徑重跑，四張圖及 JSON 與交付檔逐位元組相同。

## 17. Research Interpretation Audit

**PASS**　Notebook 區分五個證據層次，未將合成權重解讀為實測語言能力。

- 架構容量與參數效率可從投影矩陣推導。等寬條件下增加 Head 數會縮小每頭寬度，無法保證表現提升。[Vaswani 等人，2017，§3.2.2、§6.2](https://arxiv.org/pdf/1706.03762)
- 各 Head 的熱力圖是一組觀察。部分 BERT Head 的注意模式和句法、共指關係有關聯，單張熱力圖不足以判定唯一功能。[Clark 等人，2019](https://aclanthology.org/W19-4828/)
- 本機介入只對指定 Head 輸出歸零，未變更注意分布、移除參數或重新訓練。
- 要判斷下游重要性，仍需測量任務指標。部分 Head 可能功能重疊，剪枝敏感度依模型、注意力類別及任務而異。研究中的特化與冗餘可以並存。[Michel 等人，2019](https://arxiv.org/abs/1905.10650) 與 [Voita 等人，2019](https://aclanthology.org/P19-1580/) 的結果限於各自的實驗條件。此 Lab 未重現其訓練或剪枝實驗。

## 18. Cross-Chapter Consistency

**PARTIAL PASS**　有 Chapter 09、10 的完整正文。Chapter 03–08 缺少完整 Markdown 原稿，僅就可讀取的教材與成果查核，未完成全系列逐字原稿稽核。

| 範圍 | 實際核對內容 |
|---|---|
| 03 | 依可用教材核對矩陣乘法、轉置與 Softmax 軸。Lab 06 額外拒絕 Batch、Head 軸隱式廣播。 |
| 04–05 | 未找到兩章的獨立原稿。透過後章保存的 X 及 QKV 參數做間接比對。 |
| 06–09 | 讀取 Chapter 06 的 `lab-core` 定義與 07–09 的數值 JSON。逐章比對 X、三組權重、Q、K、V、S、L、A、Z 共 11 組。Head 1 的 W_V、V 與 Z 取舊例前兩欄，所有最大誤差均為 0。 |
| 07–08 | Chapter 07 的 C 為逐來源貢獻，Chapter 10 的 C 為拼接特徵。Chapter 08 的輸出投影概念延續至本章，未沿用其舊矩陣尺寸。 |
| 09 | 對照 9.5–9.9 的 Head 視覺化、平均與解釋限制，本章保留各自權重，沒有以平均取代拼接。 |
| 10 | 正文 10.1–10.10 共 10 節、59 小節、27 個編號公式、13 張表。Figure 10-1 至 10-4 的四個檔名與插入位置、Lab 06 標題、實驗名稱一致。 |

另執行原稿 10.9.8–10.9.13 的 8 段 Python。13 個共同張量與 Notebook 通過 `atol=1e-12, rtol=0`，最終 Y 最大差為 0。原稿的 Notebook Access 尚寫著待實作，已於整合檔提供可替換的狀態說明，原稿維持原樣。

## 19. Google Colab Compatibility

**NOT TESTED**　Locally executed and designed for Google Colab compatibility; actual Colab execution has not been verified.

標準 Jupyter 格式、本機 CPU 執行、數值回呼及本機瀏覽器互動各自為 PASS。Notebook 可獨立執行，不匯入本機專案模組，不使用私有路徑或外部資料。

## 20. Known Limitations

只涵蓋有限實數、無遮罩、無位置相關運算的 Self-Attention 子層。未使用 dropout、bias、殘差、正規化或 FFN。穩定 Softmax 不能還原上游已溢位的乘積，極小機率可能下溢為零。結果限教材輸入與人造權重。不同 BLAS 與字型環境可能產生末位誤差或圖像渲染差異。

## 21. Integration Instructions

依 [[lab06-obsidian-integration]] 的資產對照表核對 10.1.3、10.4.5、10.5.4、10.7.3。只更新既有 Lab 06 的存取段，保留原圖說與表格。本章已上傳至私人 GitHub 儲存庫，另提供私人 Google Drive 副本。Drive 回讀的 MD5 與交付 Notebook 一致。各連結使用相應平台的存取權限。[GitHub 原始檔](https://github.com/ZIRUL-0902/anatomy-of-self-attention-ch10/blob/main/notebooks/lab06-multi-head-attention-from-scratch.ipynb) · [Colab Drive 副本](https://colab.research.google.com/drive/1-QjOH2GQpqi6I-kT2IMi-t38_-uQa6i0)

## 22. Final Acceptance Status

| 驗收範圍 | 狀態 | 證據 |
|---|---|---|
| 本機交付與數值 | PASS | 12 個檔案、20 個形狀、兩條路徑的 15 個張量及全部題定參考值 |
| Notebook 與自動化測試 | PASS | 8 個實驗、35 個程式格、43 項測試通過 |
| 圖檔與重建 | PASS | 4 張原尺寸 PNG，圖上資料及重建驗證通過 |
| 互動 | PASS | 數值回呼、實際本機瀏覽器操作及重設 |
| 全系列原稿稽核 | PARTIAL PASS | 缺少 Chapter 03–08 完整文稿 |
| 實際 Colab 執行 | NOT TESTED | 未啟動 Colab runtime |

本機要求已完成。完整原稿稽核和雲端執行狀態獨立列示。
