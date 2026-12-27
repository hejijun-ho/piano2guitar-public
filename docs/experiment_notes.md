# Piano-to-Guitar 實驗筆記

Stage 1 self-supervised（GAPS tabs）＋ Stage 2 rule-based GRPO（POP909-CL）· 截至 2026-12-07

> 沒有音樂背景請先讀 [guide_zh.md](guide_zh.md)：術語、評估指標和每個優化手段的動機都在那裡。本筆記是實驗流水帳。

**閱讀標記**
- 數字預設來自 POP909-CL **test**（400 segments × G 8）。**dev** 只用來選 checkpoint 和 hyper-parameter。
- MA / CA 預設以我們自己的 content extractor E 為參考計分。加上 `_h` 的是對 POP909 人工標註計分（end-to-end，200 segments × G 4）。
- 標記：✔ 採用 · ✘ 放棄 · ～ 中性（保留為選項）。§x 指 README 中對應的章節。

**本筆記用到的 metric**
- MA = melody accuracy（strict melody F1）。
- CA = chord accuracy（從輸出能辨認出原和弦的比例）。
- CC = chord coverage。
- CSR = condition success rate（beg / int / adv 三個難度，T3 為手的限制）。
- mono = 難度單調性（beg < int < adv 的比例）。
- div = diversity。
- idiom = 與 GAPS 真實 tab 的 idiom feature 分布距離（越低越好）。
- D = 演奏難度。
- TC = 和弦音覆蓋率（tone coverage）。
- notes/beat = 密度。

---

## 1. 目前的 SOTA 配置

### 1.1 一句話總結

Stage 1（GAPS 重建 ＋ simplify / pianoize augmentation）之後，接 8800 步 GRPO。設定如下：
- reward：strict melody F1 ＋ chord recognisability（T2 加 R_diff、T3 加 R_hand），並使用 batch style matching。
- 拿掉 playability reward。
- 使用 moving KL anchor。
- 使用 **grammar-masked log-prob（`--masked_lp`）**。

這個模型是 `mlp8k8`，也就是 release v1.0 的 `p2g_mlp8k8.pt`，同時是 `scripts/arrange.py` 的預設模型。

### 1.2 完整配置

| 元件 | 設定 | 依據 |
|---|---|---|
| Content extractor E | melody 使用 sustain-aware skyline。chord 使用 template matching ＋ Viterbi smoothing（E1：root 91.5 %，full 79.0 %）。 | Decisions |
| Model | decoder-only Transformer，85M（d 768、12 layers，RoPE / RMSNorm / SwiGLU），vocab 593。 | 206M 沒有比較好（§Training tricks） |
| Stage 1 | 先訓練 `s1_noaug`，再 fine-tune 成 `s1_simp_pz`。<br>• simplify p .5<br>• pianoize .5，p_oct .7<br>• stride-1 windows<br>• lr 1e-4，10k steps<br>• hindsight condition tokens<br>• 以 behavior 選模（看 POP dev 的生成結果），不看 val NLL | 拿掉 aug 後 condition 完全學不會（mono .04） |
| GRPO rollout | grammar-constrained sampling。G 8 × 32 prompts。T1 / T2 / T3 = .4 / .3 / .3，另含 T1b / T1c context prompts。temperature 1.0。 | G 16×16、T 1.2 都沒有比較好 |
| Reward | `{"mel_strict":1, "harm_chordrec":1, "w_base":{"mel":1,"harm":1,"play":0}}`。<br>T2 加 R_diff，T3 加 R_hand（effort，w .8）。<br>`--style_match 0.5 --style_level`（依難度分別對 GAPS histogram 做 matching）。 | 每一項都做過 ablation（§2.2） |
| Advantage | group z-score。PPO clip .2，clip-high .28。inner 2。 | rank / RAFT / batch std / per-component 都沒有更好 |
| Optimizer | AdamW，lr 5e-6（新 recipe 可用 1e-5）。 | §2.3 |
| 穩定性 | `--masked_lp`。β .01，`--kl_clip 5`，`--ref_reset 200`。 | §2.4 |
| 選模 | `--select mac` = 各 task 平均的 (MA + CA) / 2 ＋ .5·CSR。 | 舊的 base + CSR 指標已經飽和 |
| 訓練歷程 | `p3_lr5e6`（3000 步，full-vocab）→ `p3_lr5e6_x2`（+3000，= `p3_6k`）→ `x3_mlp_s1`（+2800，masked，seed 1）。總計 8800 步。 | |
| Inference | grammar ＋ hand mask decoding。<br>整首曲子：前一個 bar 當 context ＋ join ＋ oct 選擇，G 4。<br>可選項：`--rerank 4`、`--lock`、`--melody_ckpt`。 | §2.6 |

### 1.3 SOTA 數字

**Segment 層級，test：**

| | MA | worst MA | CA | CC | CSR beg / int / adv | mono | div | idiom ↓ | notes/beat beg / int / adv |
|---|---|---|---|---|---|---|---|---|---|
| **`mlp8k8`（預設）** | .974 | .948 | .895 | .973 | .95 / .84 / .96 | .925 | .477 | .172 | 3.50 / 3.52 / 3.82 |
| `p4_lr1e5_mlp`（lr 1e-5，6000 步） | **.977** | | **.899** | **.974** | **.97 / .85** / .93 | .925 | **.486** | **.154** | |
| `x4_mlp`（12k 步） | .978 | | .925 | .975 | .94 / .82 / .92 | | .482 | .167 | |
| B2 規則系統（melody ＋ Fretwork shapes） | .936 | | .818 | .946 | .08 / .19 / .73 | 0 | 0 | .382 | |
| Stage 1 only（B4） | .775 | | .282 | .763 | .52 / .40 / .63 | .47 | .617 | .281 | |
| GAPS 真實 tab | | | | | | | | 0 | 3.30 / 3.70 / 4.25 |

**整首曲子與 end-to-end（`mlp8k8`）：**

| 整首曲子（40 首）MA / CA | hand move mm（接縫 / 段內） | ≥5-fret jumps（接縫 / 段內） | MA_h / CA_h（E 輸入） | MA_h / CA_h（learned melody） | MA_h / CA_h（人工 melody，oracle） |
|---|---|---|---|---|---|
| .961 / .884 | 13.7 / 14.4（GAPS 17.3 / 16.0） | .75 % / 1.01 %（GAPS 1.83 % / 1.49 %） | .649 / .755 | .715 / .674 | .920 / .824 |

### 1.4 已經比預設好、但還沒換成預設的選項

| 選項 | 好處 | 為什麼還沒換 |
|---|---|---|
| **Lc 輸入**（rule melody ＋ learned chord `chord_e200_d384_c256`） | CA_h .755 → **.814**，MA_h 不變。不需要重訓。 | 還沒接進 arrange.py 和 RL（§3.2 第 1 項） |
| `p4_lr1e5_mlp` | 用 6000 步就達到 8800 步的水準，idiom 最低 | adv CSR .93 vs .96。不同 checkpoint 之間 CSR 的差距就有 ±.03，要更大的 CSR test 才能判斷 |
| `x4_mlp`（12k） | CA .925 | CSR 較低（同上） |
| `--rerank 4` | 在 `fin_nokl3k` 上 CSR +.10、CA +.014 | 生成成本 ×4。而且在新模型上，rule reward 已經挑不出更好的樣本（§2.6 BoN） |

---

## 2. 嘗試過的實驗與數據

### 2.1 Stage 1 預訓練

POP909 dev（128 prompts），grammar-constrained：

| 變體 | MA | CA | CSR beg / adv / hand | 結論 |
|---|---|---|---|---|
| noaug，85M | .661 | .367 | .02 / – / .03 | condition token 被忽略 |
| virtual capo 當輸出 | .555 | .158 | | ✘ |
| noaug，206M，stride-1 | .640 | .342 | | ✘ 只會背 train set（loss .01） |
| ＋ simplify | .768 | .280 | .30 / .84 / .11 | condition 開始有作用 |
| **＋ simplify ＋ pianoize p_oct .7** | .776 | .278 | .56 / .59 / .45 | ✔ GRPO 的 init |
| 同上，206M | .764 | .273 | .50 / .53 / .47 | ～ 沒有比較好 |

接 GRPO 前的 Stage 1 target 變體（test，800 步 v2 GRPO 之後）：

| Stage 1 變體 | Stage 1 MA / CA | GRPO 後 MA / CA | idiom | 結論 |
|---|---|---|---|---|
| s1_simp_pz | .775 / .282 | .918 / .646（1500 步） | .375 | ✔ |
| ＋ B2 draft 放進 prompt | .800 / .281 | .922 / .678 | .345 | ～ 小幅變好，但推論時要多一個 B2 |
| pseudo-piano content | .728 / .298 | | | ✘ |
| ＋ texture condition | .710 / .319 | .907 / .659 | .360 | ～ |
| melody thinning `--p_tmel .5`（`fin_tmel_s`） | | .913 / .734 | .174 | ～ CA 較高，但 MA −.018。延長訓練約 1000 步後崩潰（下面說明） |

melody thinning 的效果與代價：
- 好處：輸入非 skyline melody 時，CA_h .596 → .659，輸出密度也接近 GAPS。這解開了「melody 密度＝伴奏密度」的耦合。
- 代價：長訓練約 1000 步後崩潰。後來查明真正原因是 §2.4 的 illegal-token leak。

### 2.2 Reward 設計

**v1 → v2**（800 步，test）：

| | MA | CA | CSR T2 | mono | 結論 |
|---|---|---|---|---|---|
| v1（plan v0.2 的 6 項 reward，lr 2e-6，β .04） | .825 | .368 | .650 | .71 | reward 很快飽和（r_harm .79 但 CA .41） |
| v2（mel_strict .5，chordrec .5） | .857 | .397 | .656 | .73 | |
| v2 ＋ per-component advantage | .881 | .325 | .652 | .74 | ✘ 過度偏重最好推的那一項 |
| v2 ＋ centred diff | .853 | .391 | .660 | .75 | ～ |
| **v2-fast**（chordrec 1.0，lr 5e-6，β .01） | **.902** | **.595** | **.769** | **.84** | ✔ 關鍵：reward 改成可辨識性，update 也不要太保守 |

**Pipeline ablation**（v2-fast，800 步）：

| 拿掉 | MA | CA | CSR T2 | mono | 結論 |
|---|---|---|---|---|---|
| — | .902 | .595 | .769 | .844 | |
| task rewards | .920 | .667 | .377 | .156 | R_diff 必要 |
| T1b / T1c context | .911 | .598 | .791 | .859 | 可拿掉（後來為了接縫又加回來） |
| Stage 1 aug | .802 | .564 | .345 | .039 | 必要 |
| 6 項改成 3 項（strict mel ＋ chordrec ＋ play） | .914 | .596 | .785 | .852 | ✔ 3 項就夠，idiom 也比較好 |
| KL（β 0） | .929 | .648 | .820 | .874 | 內容變好，但 div .28、idiom .43 |
| G 4 × 64 | .906 | .579 | .753 | .823 | G 8 較好 |

**Batch style matching**（非參數化的 GAIL 式分布匹配）：
- idiom .367 → .172，div .41 → .59，代價是 MA −.018 / CA −.015。✔
- weight .25 / .5 / 1.0 的 idiom 分別是 .201 / .186 / .155，CA 分別是 .544 / .548 / .508。選 .5。
- 加上 style matching 之後，β 0 不再塌成單一 texture。`fin_simple_nokl` 的結果是 MA .931 / CA .706 / CSR .856。

**Round 4 單項 ablation**（從 Stage 1 跑 300 步，seed 間差距：MA / CA ≤ .003，adv CSR ≤ .07）：

| run | MA | CA | div | idiom | mel_P | CSR beg / int / adv | 結論 |
|---|---|---|---|---|---|---|---|
| 完整 recipe（2 seeds） | .887 / .889 | .486 / .487 | .62 | .17 | .87 | .84 / .48 / .67 | |
| − R_mel | .707 | .518 | .686 | .183 | .651 | .76 / .43 / .66 | 必要 |
| − R_harm | .929 | .300 | .628 | .195 | .919 | .89 / .46 / .84 | 必要 |
| − R_diff | .895 | .510 | .605 | .179 | .875 | .73 / .42 / .39 | 必要（adv） |
| − style matching | .905 | .489 | .490 | .293 | .887 | .83 / .44 / .77 | 必要（div、idiom） |
| lenient melody F1 | .836 | .476 | .645 | .164 | .781 | | ✘ 會從 precision 下手 hack |
| 另一種 harmony heuristic | .897 | .434 | .647 | .175 | .874 | | ✘ |
| **− R_play（2 seeds）** | .894 / .896 | **.548 / .539** | .62 | .17–.19 | .88 | .78 / .48 / .68 | ✔ 拿掉 |
| R_play 改成 hinge @ R .9 / .8 / 權重 .3 | | .490 / .501 / .517 | | | | | 都不如直接拿掉 |

**其他 reward 實驗：**
- **mel_cover（只在 melody onset 計算 precision）：✘ reward hacking。** RL 會在 melody 音之間塞填充音：4.6 notes/beat、CA .756，但 strict MA 只有 .646。所以必須用 strict F1。
- **R_cont / context tasks（`fin_ctx`，w_cont .3）：✔**
  - CA +.011、CSR +.010、div +.022，接縫大跳減半（1.77 % → .76 %）。
  - 但 R_cont 本身幾乎推不動（.70 → .72）。w_cont 1.0 沒有更好。
- **R_play 的物理解讀：** R_play 是 effort cost，每多一個和弦音就多一份 effort，所以「越輕鬆越好」會把輸出推向稀疏。拿掉之後手部移動回到真實 tab 的範圍（13 → 17 mm）。

### 2.3 GRPO 超參數與 advantage estimator

除非另外註明，都是 300 步，以「沒有 R_play」的 base 為中心：

| 改動 | MA | CA | div | CSR beg / int / adv | 結論 |
|---|---|---|---|---|---|
| base（z-score，lr 5e-6，style .5，G 8×32，T 1.0） | .894 | .548 | .617 | .78 / .48 / .68 | |
| lr 1e-5（2 seeds） | .910 / .902 | .625 / .634 | .544 / .535 | .84 / .51 / .79 | ✔ 搭配 masked_lp 後採用 |
| lr 3e-6 | .887 | .458 | .630 | .74 / .42 / .57 | ✘ 較慢 |
| rank advantage（2 seeds） | .892 / .893 | .557 / .550 | .61 | .77 / .47 / .66 | ～ +.01，不值得 |
| RAFT（只用最佳樣本） | .877 | .444 | .673 | .76 / .42 / .61 | ✘ 每組訊號太少 |
| temperature 1.2 | .898 | .523 | .564 | .81 / .44 / .54 | ✘ |
| G 16 × 16（同 compute） | .893 | .542 | .602 | .76 / .46 / .72 | ～ |
| β .03（v2，800 步） | .872 | .505 | .500 | | ✘ 內容代價大 |
| **SSR**（VL-Rethinker，3000 步） | .940 | .783 | .675 | | ✘ 明顯變慢（dev 1000 步：.882 / .641 vs .946 / .738）。我們的 reward 是連續的，沒有全部打平的 group，replay 只帶來 stale off-policy gradient（clipfrac .02–.035 vs .0001） |

### 2.4 長訓練穩定性（找到原因並修好）

| 實驗 | 結果 | 結論 |
|---|---|---|
| β 0 延長訓練（`fin_nokl3k`、`fin_tmel_s3k`、`fin_ctx_w1`） | 在 3–4.7k 步時 dev MA 從 .93 掉到 .58 | 每個 β 0 run 都會崩 |
| lr linear decay | 崩潰時間點相同 | ✘ 跟 lr 大小無關 |
| moving KL anchor（β .01，kl_clip 5，ref_reset 200） | `p3_6k` 6000 步不崩：MA .967 / CA .872 | ✔ 但只是延後 |
| 單因子歸因（β 0 vs anchor，同一個起點） | β 0 在 +1700 崩（2 / 2 seeds），anchor 不崩 | 穩定來自 anchor，不是 reward 的改動 |
| `--adv_norm floor` / `batch` | 分別延後約 200 / 800 步 | ✘ std normalization 只影響崩的速度 |
| anchor 繼續訓練到 7.6k | 在峰值 .978 / .903 之後 200 步內崩潰 | anchor 也會崩 |
| AdamW β2 .999 / dual-clip 3 | 延後約 500–700 步 | ✘ |
| `diag_stability.py` | 不合 grammar 的 token 上的 full-softmax 機率：p99 .03 → .24 → .52 → .64，崩潰後趨近 1。attention logit、bf16 gap、weight norm 都沒變。 | **根本原因：sampler 用 grammar mask，但訓練用 full-vocab log-prob，機率會漏到永遠不會被懲罰的 token 上** |
| **`--masked_lp`**（用 sampler 同一個 renormalised softmax 算 log-prob / ratio / KL） | β 0 和 anchor 都不崩。grad norm 維持 .25。9k / 12k 步仍在進步。 | ✔ **最關鍵的突破** |

**Masked 之後的 scaling**（dev T1 MA / CA，從 Stage 1 起算）：

| recipe | 1k | 3k | 6k |
|---|---|---|---|
| lr 5e-6，anchor，full vocab | .926 / .682 | .960 / .803 | .972 / .880 |
| lr 5e-6，β 0，masked | .932 / .678 | .962 / .813 | .973 / .871 |
| **lr 1e-5，anchor，masked** | **.946 / .738** | **.970 / .854** | **.978 / .904** |

### 2.5 輸入端（content extractor）

**Melody extractor**（note F1，test）：

| 版本 | F1 | 改動 |
|---|---|---|
| skyline（E） | .589 | |
| v1 | .783 | d256 L4，stride 4 |
| v2_f1 | .809 | d384 L6，stride 1 |
| v3（release） | .801（dev 最佳 .825） | ＋ dropout / wd。手工特徵和 leap-penalty decoding 都沒有幫助 |
| context 4 / 8 / 16 bars | .803 / .812 / .788 | 與 MIDI-BERT（97.1 %）的差距不是 context 長度造成的 |

**Oracle 實驗**（模型輸入的 melody / chord 換成人工標註，對人工標註計分）：
- 真正的 melody fidelity 只有約 .63–.65。
- 給人工 melody 時 MA_h 可以到 .92。
- 所以 **end-to-end 的瓶頸在 extractor**。

**Learned chord recogniser**（dev full / root；rule E 是 .798 / .923）：

| 模型 | dev | test |
|---|---|---|
| `chord_e100` | .858 / .937 | |
| `chord_e100_c256` | .844 / .932 | |
| `chord_e100_d384` | .859 / .937 | |
| **`chord_e200_d384_c256`** | **.860 / .938** | .849 / .932（E .790 / .915） |

把它接到 `mlp8k8` 的 inference（不重訓）：

| 輸入 | MA_h | CA_h |
|---|---|---|
| E | .650 | .755 |
| **Lc** | .649 | **.814** |
| L / LLc | .714 / .715 | .670 / .701 |
| Hchord / H（oracle） | .648 / .925 | .897 / .828 |

Lc 補上了到 oracle 差距的 42 %，是 RL 幾輪實驗之後**最大的單項 behavior 提升**。

### 2.6 Inference 端

| 實驗 | 數據 | 結論 |
|---|---|---|
| best-of-4 rerank（`fin_nokl3k`） | MA .949 → .957，CA .765 → .779，CSR .870 → .967 | ～ 有效但成本 ×4 |
| melody lock | MA .931 → .950，CSR .856 → .818 | ～ 想要 melody 完整時再開 |
| temperature 0.85 / 0.7 | MA +.005，CSR −.02，div −.04 / −.09 | ✘ 維持 1.0 |
| 整首曲子接縫：ctx ＋ join ＋ oct | 接縫 / 段內 hand move 比 ×1.69 → ×1.39（mlp8k8：13.7 / 14.4） | ✔ 預設 |
| 加大 join_w / oct_w | 差異在雜訊內 | ✘ 只有 G 8 有幫助 |
| **Best-of-N vs human**（N 1 → 32） | 舊模型：CA_h .716 → .739。`mlp8k8`：.757 → .762（但 coverage 是 .821） | **rule reward 已經到達 proxy 天花板**：更好的樣本存在，但 reward 挑不出來 |

### 2.7 T3 手的限制（Pixel Reasoner 啟發）

診斷（`diag_hand`）：`mlp8k8` 在任何手部限制下都只彈 D .34–.36（無條件時 .80），div .23–.28，不管限制寬鬆或嚴格都一樣。

3000 步，從 Stage 1 起算，test：

| run | T1 MA / CA | CSR beg / int / adv | mono | T3 D（span60 / 70nb / 80f7 / tight） | T3 poly | T3 CA | T3 TC |
|---|---|---|---|---|---|---|---|
| `hand_hinge`（clipped R_hand） | .966 / **.862** | .93 / .81 / .92 | .911 | .465 / .451 / .440 / .388 | 1.50 / 1.61 / 1.61 / 1.45 | .834 / .852 / .851 / .805 | |
| `hand_rb`（＋ bonus，indicator D ≥ .54） | .966 / .846 | .93 / .83 / .97 | **.927** | **.613 / .525 / .506 / .423** | 1.44 / 1.58 / 1.62 / 1.43 | .817 / .844 / .853 / .797 | |
| `hand_rb2`（＋ bonus，indicator TC ≥ .95） | **.969** / .851 | .94 / .81 / .94 | .917 | .485 / .434 / .443 / .398 | 1.44 / 1.55 / 1.59 / 1.42 | .821 / .854 / .856 / .803 | .893 / .912 / .917 / .889 |
| 參考：`p4_lr1e5_mlp`（6000 步） | .977 / .899 | .97 / .85 / .93 | .925 | .342 / .350 / .354 / .340 | 1.62 / 1.66 / 1.69 / 1.61 | .864 / .876 / .889 / .868 | |

**hand_hinge：**
- 在相同步數下，dev 和 baseline 相同。clipping 沒有代價，但也沒有效果。

**hand_rb：**
- D 確實提高了。
- 但在 span60 下是靠換到高把位來刷 D，voicing 反而變薄（poly 1.50 → 1.44，CA .834 → .817）。這是 indicator hacking。

**hand_rb2：**
- bonus 有把 indicator 推上去：rb_rate .07 → .35，超過 H .3 之後 bonus 自動關閉。
- 但 T3 的 CA、poly、TC 都沒有改善（poly 甚至略降）。

**`diag_tc`：**
- T1 和 T3 的 TC 都約 .9，而且與 D 無關（ρ −.05 … +.19）。
- Stage 1 的 T3 TC 約 .69，RL 不靠任何 bonus 就會自己推到約 .9。

**結論：✘ 這條線關閉。**
- T3 的低 D 模式在和聲上並沒有比較薄。它少的是伸展和把位，這正是「比較好彈」應該改變的東西。
- 所以這裡不存在 learning trap，bonus 沒有要修的對象。
- 三個 run 的 T1 CA 落差（.846–.862）都是單一 seed，還不能當作 bonus 的代價。

### 2.8 其他（對照外部方法與獨立量測）

**Fingering**（GAPS test tab accuracy）：

| 方法 | accuracy |
|---|---|
| pure physics | 51.7 % |
| lowest-fret baseline | 80.1 % |
| physics ＋ low-position prior | 81.2 % |
| `fit_hand` 擬合 | 81.35 % |

只有 position prior 有影響，physics 項的作用應該是約束，而不是目標。

**難度控制的獨立量測**（Fretting-Transformer difficulty、Song2Guitar a_move / a_string、note density）：
- beg < int < adv 的排序都成立（`fin_simple_nokl`，依序為 FT / a_move / a_string / density）：1.00 / .84 / .89 / .74。
- 所以難度控制不是「刷自己的 D」造成的假象。

### 2.9 髒輸入：錄音 → 轉譜 → 編曲（2026-12-13）

設定（`scripts/e2e_audio.py`）：
- POP909 test 12 首，每首 32 小節。模型 `mlp8k8`，G 4。
- 輸入：用 FluidSynth 把鋼琴 MIDI 渲染成錄音，再用 Basic Pitch 轉譜。
- 分數：MA_h / CA_h 是對 POP909 的人工旋律 / 和弦標註，比對時容許 1/8 拍的誤差。

| 輸入 | 轉譜 note F1 | MA_h | CA_h |
|---|---|---|---|
| 乾淨 MIDI（人工 melody 軌） | — | .655 | .813 |
| 錄音轉譜 ＋ 正確節拍 | .69 | .542 | .862 |
| 錄音轉譜 ＋ librosa 節拍追蹤 | .69 | .455 | .685 |
| 錄音轉譜 ＋ 節拍追蹤 ＋ **`refine_beats`** | .69 | **.489** | **.854** |

觀察：
- 轉譜傷的是旋律（MA_h −.11）。和弦反而略升，因為轉譜丟掉了一些裝飾音。
- 節拍追蹤原本是最大的一刀（CA_h −.18）。原因：
  1. 抓到的節拍整體晚約 47 ms，偶爾對到半拍。
  2. 系統把第一個抓到的拍子當成小節第一拍，12 首裡只有約 3 首對。
- `refine_beats`（`p2g/e2e.py`）的做法：
  - 用轉譜音符起點的 circular mean 校正相位（低音、大聲的音權重較高）。
  - 小節第一拍選低音起音和和弦換點最集中的那一個。
- 效果：偏差降到 6–19 ms，小節第一拍判斷正確 9/12 首。CA_h 幾乎回到正確節拍的水準（.854 vs .862），已設成錄音輸入的預設。
- 剩下的差距在旋律：正確節拍下 .542，乾淨 MIDI 是 .655。

**錄音輸入改用 learned extractor：結果反而大退步**

| 錄音輸入（節拍修正後） | MA_h | CA_h |
|---|---|---|
| skyline melody ＋ rule chord（預設） | .489 | .854 |
| `melody_ext3` | .329 | .509 |
| `melody_ext3` ＋ learned chord | .317 | .483 |

診斷：`melody_ext3` 在轉譜結果上幾乎不敢選音。每個 window 只選 6.9 個（skyline 22.5 個）；乾淨 MIDI 上它選 9.6–22 個。可見它是在乾淨音符分布上訓練的，遇到轉譜雜訊（多出的泛音、碎音、時間偏移）就失效。

後續診斷（12-13）：

| 錄音輸入（節拍修正後），12 首 | MA_h | CA_h | 每拍音數 |
|---|---|---|---|
| mlp8k8 ＋ skyline（預設） | **.489** | **.854** | 3.97 |
| mlp8k8 ＋ `melody_ext4n`（模擬雜訊 fine-tune） | .331 | .507 | **1.34** |
| `fin_tmel_s3k_d` ＋ skyline | .452 | .761 | 4.03 |
| `fin_tmel_s3k_d` ＋ `melody_ext4n` | .341 | .754 | 2.37 |

1. **mlp8k8 碰到 learned melody 就崩潰**：同一段 4 小節，skyline 給 56 個音，learned melody 只給 3 個。原因是 mlp8k8 只看過 skyline 那種很密的旋律，旋律一稀疏就幾乎不彈。這和 README 「Whole songs」第 4 節是同一個現象，當時用 Stage 1 melody thinning（`s1_tmel`）修好。換成 tmel 模型後 CA 就不會崩（.754）。
   → **`tmel_mlp` 3000 步（中間結果）**：T1 .950 / .825，CSR .95 / .83 / .95。輸入 L（learned melody）時，MA_h / CA_h / 每拍音數 = .704 / .716 / 3.01；`mlp8k8` 給 L 時是 .714 / .670。也就是給 learned melody 時不再崩潰（CA +.046），但整體還沒訓練完（E 輸入 CA_h .738 vs .761）。延長到 6000 步中（`tmel_mlp_6k`）。
   → **`tmel_mlp_6k`**：T1 .963 / .896，CSR .94 / .85 / .96。輸入 L 時 MA_h / CA_h / 每拍音數 = **.721 / .745 / 3.20**（`mlp8k8` 是 .714 / .670 / 2.87，CA +.075），輸入 H 時 .932 / **.876**（目前所有模型最高），輸入 E 時 CA_h .761，和 `x4dq` 持平。
   melody thinning 治好了「給 learned melody 時變稀疏」的問題，而且沒有犧牲其他輸入。下一步：錄音 e2e 30 首配對測試（ext5bp ＋ `tmel_mlp_6k`）。
   → **錄音 e2e，30 首配對**（vs 預設 `mlp8k8`＋rule melody，± 為標準誤）：

     | 系統 | MA_h | CA_h | 每拍音數 |
     |---|---|---|---|
     | `mlp8k8` ＋ ext5bp | +.050 ± .008 | −.138 ± .016 | −1.64 |
     | `tmel_mlp_6k` ＋ rule melody | −.009 ± .005 | −.004 ± .009 | +.10 |
     | `tmel_mlp_6k` ＋ ext5bp | +.031 ± .007 | **−.035 ± .012** | −1.00 |

     tmel 把 CA 的損失從 −.138 縮到 −.035（少了 75%），但旋律的進步也從 +.050 縮到 +.031，密度還是少了約 1 個音／拍。
     **物理解釋**：模型把「旋律音數」當成整體密度的線索。ext5bp（thr .30）挑出來的旋律音比 rule 少，所以模型整體彈得比較少，和聲音跟著被省掉。
     → 實驗：調低 ext5bp 的門檻，讓它挑出更多旋律音（`--melody_thr`）：

     | thr | MA_h | CA_h | 每拍音數 |
     |---|---|---|---|
     | .30（調好的預設） | +.031 ± .007 | −.035 ± .012 | −1.00 |
     | .22 | +.039 ± .009 | −.028 ± .011 | −.84 |
     | .15 | **+.046 ± .007** | **−.020 ± .010** | −.72 |

     MA 和 CA 同時隨門檻下降而單調上升。**物理意義**：對編曲來說，旋律「漏抓」比「多抓」傷得重。多抓的音頂多被當成和聲；漏抓的音則會讓模型以為整首都該彈得稀疏。F1 調出來的門檻（.30）對下游來說太保守了。

     | thr | MA_h | CA_h | 每拍音數 |
     |---|---|---|---|
     | .08 | **+.052 ± .007** | −.017 ± .013 | −.60 |
     | .03 | +.042 ± .007 | −.010 ± .011 | −.39 |

     MA 在 .08 達到高峰（門檻再低就開始把伴奏音當成旋律），CA 則一路往 rule 收斂。
     **錄音輸入的選擇：`tmel` 系模型 ＋ ext5bp @ thr .08**：旋律 +.052（7 個標準誤），和弦 −.017（1.3 個標準誤，不顯著）。
     → 等 `tmeldq_mlp` 跑完後用它重跑；也在 MIDI 輸入上測同一組合（`--melody_midi`）。
   → **乾淨 MIDI 輸入，同一組合**（`tmel_mlp_6k` ＋ ext5bp @ .08，30 首配對 vs 舊預設）：**MA_h .761（+.111 ± .026）**、CA_h .757（−.012 ± .010，不顯著）、每拍 −.69 音。
     這是 Round 8 單項最大的進步：MIDI 上的旋律瓶頸是 rule skyline 擷取（MA_h .65），不是模型本身。
     → 完整流程測試：`tmel` 系 ＋ ext5bp @ .08 ＋ learned chord ＋ beam 2 × G8。
- **`tmeldq_mlp`**（`tmel_mlp_6k` ＋ quantile 難度目標 1500 步，`--p_lmel 0.5`）：
  - **CSR .956 / .892 / .969，平均 .939（目前最高**；`x4dq` 為 .925）
  - T1 .966 / .903、T2 CA .886（`x4dq` .921）
  - 輸入 H 時 .934 / **.886**（最高）；L 時 .724 / .743；**L ＋ Lc（learned melody ＋ learned chord）時 .723 / .790**
  - 和 `x4dq` 的取捨：在 rule 擷取（E）的輸入上，T2 CA 低 .035；但在 learned 輸入和人工輸入上更好、難度控制也更好。
  - → 完整流程 e2e（本機：`tmeldq` ＋ ext5bp @ .08 ＋ learned chord ＋ beam 2 × G8，MIDI 和錄音各 30 首）。
- **`x4tmel_mlp`**（`x4dq` ＋ `--p_lmel 0.5` ＋ quantile 目標，2000 步，沒有 tmel Stage 1）：
  - T1 .980 / .927、CSR .961 / .869 / .965（平均 .932）、T2 CA .915、**T3 CA .908（最高）**
  - 輸入 H 時 **.939** / .869；L 時 .730 / .710；L ＋ Lc 時 .727 / .754
  - 保住了 `x4dq` 在 rule 擷取輸入上的 CA，但對 learned melody 的穩健度不如 `tmeldq`（L ＋ Lc 時 CA .754 vs .790）。
  - **物理意義**：melody thinning 放在 Stage 1（表徵層）比只在 GRPO 階段（策略層）更能讓模型學會「旋律稀疏 ≠ 整體稀疏」。
  - → `x4tmel5_mlp`（lab4090）：同樣的 lmel_5bp08 再訓練。
- **完整流程 e2e：`tmeldq` ＋ ext5bp @ .08 ＋ learned chord ＋ beam 2 × G8**（lab4090，30 首，配對 vs 舊預設 `mlp8k8` ＋ rule）：

  | 輸入 | MA_h | CA_h | 每拍音數 |
  |---|---|---|---|
  | 乾淨 MIDI | **.765（+.115 ± .026）** | .778（+.010 ± .013） | 3.30 |
  | 錄音 | **.550（+.052 ± .007）** | .796（−.007 ± .010） | 3.63 |

  - 對照目前 `arrange.py` 的預設（`x4dq` ＋ rule melody ＋ learned chord ＋ beam；MIDI MA .652 / CA .802）：旋律 +.113，和弦 −.024，整體彈得較稀疏（3.30 vs 4.03 音／拍）。
  - 在錄音輸入上，和弦已經和舊預設沒有顯著差異，旋律則 +.052。
  - 門檻 .03：MIDI .773 / .786，錄音 .546 / .790。和 .08 的差距都在雜訊範圍內（±.01）；在完整流程裡，門檻已經不是主要因素。
  - `x4tmel`（GRPO-only 路線）在完整流程中：MIDI .769 / .748，錄音 **.574** / .752；每拍音數更少（3.04 / 3.36）。
    - 旋律最高，但和弦掉得多（錄音 −.051），和 oracle content 測試一致（L ＋ Lc 輸入時 CA .754 vs .790）。
    - 模型越稀疏，MA 越高、CA 越低：同一條 MA–CA 取捨曲線上的不同點。
  - **`tmeldq5` 對照組（`tmeldq` ＋ 1500 步、只用 rule melody）**：MIDI **.767 / .792**，錄音 **.568 / .799**。
    - 兩種輸入的 MA 和 CA 都高於 `tmeldq`，也就是把整條取捨曲線往上推了。
    - 對照目前 `arrange.py` 的預設（MIDI .652 / .802）：旋律 +.115，和弦只差 −.010。
  - **`tmeldq5b_mlp`**（`tmeldq` ＋ 1500 步，`--p_lmel 0.5`，lmel = ext5bp @ .08）：
    - T1 .968 / .919、div .511
    - 大 CSR .940 / .849 / .944（平均 .911，低於 `tmeldq` 的 .939）、T2 CA .904
    - oracle content：H 時 .936 / **.896**；L ＋ Lc 時 .757 / .804（L 用的是 ext5bp，和 `tmeldq` 的 ext3 數字不能直接比）
    - 對照組 `tmeldq5` 的大 CSR：.941 / .881 / .960（平均 .927）、T2 CA .899。
    - CSR 下降：在 learned melody 的 prompt 上，難度目標比較難達成（int −.04）。
    - 完整流程 e2e 跑完後再決定是否採用。
  - **`tmeldq5b` 完整流程**：MIDI .766 / .796，錄音 .557 / .807。和 `tmeldq5` 對照組的配對差距：MIDI MA −.002 / CA +.004，錄音 MA −.011 / CA +.009，全都在雜訊內。但它的 CSR 較低（.911 vs .927）。
  - **`x4tmel5b_mlp`**（`x4tmel` ＋ 1500 步、lmel_5bp08、`--p_lmel 0.5`）：
    - **T1 .979 / .945、T2 CA .930、diversity .534：三項都是目前最高**
    - CSR .944 / .891 / .923（平均 .919）
    - oracle content：Hchord .933（最高）；L ＋ Lc 時 .754 / .786
    - 每拍音數偏高（E 輸入 4.36）：x4 路線偏密，和 `tmel` 路線剛好相反。
    - 完整流程 e2e 排在 lab4090。
  - **`tmeldq6_mlp`**（`tmeldq5` ＋ 1500 步，同樣的 recipe）：T1 .973 / .924、div .504、CSR .950 / **.904** / .950（平均 **.935**）、T2 CA .914。每一項都比 `tmeldq5` 好，還沒飽和。
    - → 完整流程 e2e（lab4090）；繼續訓練 `tmeldq7`（lab5090-1，polite）。
    - **完整流程結果**：MIDI .770 / .779，錄音 .560 / .797。和 `tmeldq5` 配對比較：MIDI CA −.013 ± .006，錄音持平。CSR 和 T2 的進步沒有反映到 e2e → 預設維持 `tmeldq5`。
    - **`tmeldq7_mlp`**（`tmeldq6` ＋ 1500 步）：T1 .976 / .930、div .475、CSR .942 / .908 / .944（平均 .931）、T2 CA .920。segment 指標已經持平，延長路線到此為止。e2e 排在 `llc` 之後，只做確認。
    - → `tmeldq5_s2`（lab5090-1）：預設 recipe 換 seed 再訓練一次，用來量測模型之間的 e2e 變異，判斷 ±.01 的差距是不是訓練雜訊。
    - **`tmeldq5_llc`**（`tmeldq5` ＋ 1500 步，`--p_lmel 0.5 --p_lchord 0.5`，lmel = ext5bp @ .08）：
      - 大 CSR .958 / .903 / .960，**平均 .940（Round 8 最高**；`tmeldq5` 為 .927），T2 CA .904
      - 部署輸入（LLc @ .08）時 MA_h / CA_h：`tmeldq5` .780 / .799，`tmeldq6` .784 / .793，**`tmeldq5_llc` .784 / .804**
      - 完整流程 e2e：MIDI .768 / .795，錄音 .573 / .800；和 `tmeldq5` 配對比較全部在 ±.005 以內。
      - **→ 新預設**（`p2g_llc.pt`）：e2e 品質相同，難度控制更好，而且訓練輸入和部署輸入一致。
      - **觀察**：`tmeldq5`、`tmeldq6`、`llc` 的 e2e 都停在 MIDI 約 .77 / .79、錄音約 .57 / .80。這個天花板來自輸入擷取本身：LLc 輸入時 MA .78，人工輸入 H 時 MA .93。下一個槓桿是 melody extractor 和 chord recogniser 的品質，而不是編曲模型。
    - `tmeldq7` 完整流程：MIDI .772 / .785，錄音 .558 / .795；和 `llc` 比，錄音 MA −.015 ± .004，其餘持平。確認延長路線沒有 e2e 收益。
    - **旋律擷取 v6**（lab4090，8 epochs，以 clean ＋ 轉譜資料從頭訓練）：

      | extractor | dev F1（clean） | dev_bp（轉譜） | test F1（clean，P / R） |
      |---|---|---|---|
      | ext5bp | .792 | .678 | .812（.802 / .822） |
      | `ext6_ctx8`（8 小節，d384 × 6） | .787 | .740 | .815（.779 / .854） |
      | **`ext6_big`**（4 小節，d512 × 8） | **.793** | **.759** | .814（.789 / .842） |

      - 轉譜資料上 +.06 到 +.08（先前的 ext5bp 是從 ext3 fine-tune 4 個 epoch）。clean F1 持平。
      - 加大模型比加長 context 有效。
      - **完整流程 e2e**（編曲模型 `tmeldq5_llc`，配對 vs ext5bp @ .08）：
        - MIDI：`ext6_big` @ .05 MA +.019 ± .011、@ .08 +.013 ± .010；CA −.008 / −.001。`ext6_ctx8` +.010 左右。全都不到 2 個標準誤。
        - 錄音：`ext6_big` 的 MA 為 −.006 / −.004（持平）；`ext6_ctx8` 為 **−.016 到 −.029**。
        - 門檻 .15 時更稀疏，CA −.02 到 −.03。
      - **解讀**：
        - clean test F1 沒有變（.814 vs .812），所以 MIDI 上本來就不該有大差距。clean melody F1 約 .81 就是 MIDI 上 MA 約 .78 的上限。
        - 轉譜 dev 上的 +.08 是在 oracle tempo 下量的；e2e 錄音用的是估計的節拍。
        - 另外，編曲模型是用 ext5bp 的旋律訓練的。
      - **→ 維持 ext5bp @ .08。**
      - **oracle 節拍診斷**（錄音，30 首，`tmeldq5_llc`）：
        - ext5bp @ .08：MA .610、CA .811；ext6_big @ .05：MA .623、CA .826（配對 +.013 ± .011 / +.015 ± .018，不顯著）。
        - 同樣用 ext5bp，oracle 節拍比估計節拍（refine）高 **MA +.038 ± .013**、CA +.011。
        - → 錄音路徑上，節拍估計的損失（約 .04）比擷取器版本之間的差距（約 .01）大。錄音輸入的下一個槓桿是節拍／小節估計。
      - **Seed replicate `tmeldq5_s2`**（相同 recipe，seed 2）：
        - 大 CSR .967 / .886 / .969，平均 .941（seed 1 為 .927）；T2 CA .892（seed 1 為 .899）。
        - → CSR 平均的 seed 間差距約 .014，和 `tmeldq5_llc` 的 +.013 一樣大。
        - **`llc` 在 CSR 上的優勢在 seed 噪音以內**；選它當預設的理由只剩「訓練輸入＝部署輸入」，以及 LLc CA +.005。
        - e2e（30 首完整流程）：MIDI .764 / **.772**，錄音 .553 / .797。
          - vs seed 1：MIDI CA **−.020 ± .005**，錄音 MA −.016 ± .006。
          - vs `llc`：MIDI CA −.023 ± .008，錄音 MA −.020 ± .004。
        - → **seed 間 e2e 差距可達 .02**，而且 CSR 較好的 seed 2 e2e 反而較差（CSR 和 e2e 再次不一致）。
        - 單一 seed 的 e2e 比較，差距小於約 .02 就不可信；`llc` vs `tmeldq5` 的 ±.005 屬於「相同」。
        - 後續要宣稱改善，需要 ≥ 2 seeds 或更大的 e2e 集合。
      - **節拍網格診斷**（`scripts/beat_diag.py`，30 首，對 oracle 網格；`results/beat_diag.json`）：

        | 網格 | 拍點中位誤差 | 拍點 35 ms 內的比例 | 小節相位正確 |
        |---|---|---|---|
        | librosa 原始 | 47 ms | .08 | .37 |
        | **refine（現用）** | 15 ms | **.96** | **.73** |
        | hop128 | 15 ms | .93 | .62 |
        | 局部平滑 ±8 拍 | 16 ms | .89 | .61 |
        | 全域直線 | 34 ms | .84 | .60 |

        - 現用的 refine 已經是最好的；其他變體都會破壞小節相位判斷。
        - **但是**，網格幾乎完美的歌（誤差 6–10 ms、相位對）也掉 MA .05–.12（如 540、600、550、580）。小節相位錯的 8 首平均 dMA −.053，相位對的 22 首 −.032。
        - → 錄音路徑的 MA 損失大部分**不是**拍點誤差。
        - 懷疑：refine 把網格往前補整小節，score 前面多出空小節，所有 4 小節窗相對 oracle 錯開一小節。
        - 驗證：`audio_oracle_pad1`（oracle ＋ 1 個空小節）和 `audio_refine_trim`（去掉前導空小節），排在 lab4090。
      - **206M `big_llc`**（`big_lr1e5_6k` ＋ GRPO 1400 步，lmel ＋ lchord 各 .5；lab5090-0 重開機前的 best）：
        - 大 CSR .976 / .877 / .953，平均 .935；T2 CA .922。
        - 部署輸入（LLc @ .08）：MA_h / CA_h **.775 / .798**；`big_lr1e5_6k` 為 .747 / .740，`tmeldq5_llc`（85M）為 .784 / .804。H .942 / .888。
        - → GRPO 階段的 learned-input prompt 修好了 206M 在部署輸入上的崩壞（CA +.058），但**沒有超過 85M**。
        - 206M 的優勢只在 rule / human 輸入（T2 CA .922 vs .904）。部署時瓶頸在輸入擷取，模型容量不是槓桿。
        - 接續 1200 步（`big_llc_c`）排在 msuff 之後，低優先。
      - **網格診斷第 1 輪**（`results/e2e30_grid_llc.json`，錄音 30 首）：

        | 網格 | MA | CA |
        |---|---|---|
        | oracle | .610 | .811 |
        | oracle ＋ 1 個空小節 | .620 | .819 |
        | refine | .573 | .800 |
        | refine 去前導空小節 | .569 | .810 |

        - pad1 − oracle：+.010 ± .012；trim − refine：−.004 ± .005。
        - → **前導空小節 / 4 小節窗錯開不是原因**（假設否定）。
        - 新懷疑：GRID = 12（每 1/12 拍約 50 ms），snap 邊界在 ±25 ms。refine 網格的逐拍抖動（±12 ms，hop 23 ms 量化）和相位位移，會把部分 onset 推到相鄰格（16 分音符變成三連音位置）。
        - 第 2 輪（lab4090）：`oracle_refine`（完美網格 ＋ refine 的相位決策）、`refine_smooth`（去抖動），以及重跑 oracle 估計 run-to-run 噪音。
      - **網格診斷第 2 輪**（`results/e2e30_grid2_llc.json`，錄音 30 首）：

        | 網格 | MA | CA |
        |---|---|---|
        | oracle | .610 | .811 |
        | oracle 重跑 | .622 | .835 |
        | oracle ＋ refine 的相位決策 | .622 | .816 |
        | refine | .573 | .800 |
        | **refine ＋ 去抖動（±8 拍局部直線）** | **.595** | **.825** |

        - 重跑 − oracle：+.012 ± .010 / +.024 ± .015，即 run-to-run 噪音。
        - refine 的相位／小節相位決策本身不傷：+.012 ± .014。
        - **smooth − refine：MA +.022 ± .005、CA +.026 ± .009** → 原因是**逐拍抖動**。librosa hop 23 ms 讓 100 BPM 變成 25 / 26 格交替的鋸齒；GRID = 12 時每格 50 ms，onset 被推到隔壁格。
        - 剩下的差距：smooth − oracle MA −.015 ± .013（不顯著）。
        - → `e2e.smooth_beats()`；**demo 的錄音預設改為 `track_refine_smooth`**。
        - 視窗比較（vs refine，MA / CA）：±4 拍 +.011 / +.011，**±8 拍 +.022 / +.026**，±16 拍 +.007 / +.012。
          - ±8 最好，但各視窗的差距和 run-to-run 噪音（約 .01）同級，所以維持 ±8。
          - **90 首確認**（`results/e2e90_beats_llc.json`）：
            - refine .561 / .782，**smooth8 .591 / .799**，oracle .623 / .811。
            - **smooth − refine：MA +.030 ± .003、CA +.017 ± .005（確認，10 個標準誤）**。
            - oracle − smooth：MA +.032 ± .004、CA +.012 ± .006 → 還剩約一半的節拍損失（在 90 首上顯著）。
            - **90 首 beat_diag**（`results/beat_diag90.json`）：refine_smooth8 小節相位正確率 .72；拍點中位誤差 25 ms（6 首 > 40 ms）；4 首被抓成兩倍或一半的速度。
              - oracle − smooth8 剩餘差距：相位對的 65 首 MA +.032 / CA +.007，相位錯的 25 首 MA +.033 / CA +.025。
              - → **小節相位只解釋 CA 的剩餘損失，不解釋 MA**（兩組 MA 差距相同）。
              - 拍點誤差 > 40 ms 的 6 首損失最大（MA +.074），但人數少。
              - **snap_mis**（onset 落在和 oracle 不同 1/12 格的比例，扣掉最佳整拍偏移）：refine .204 → smooth8 .178；中位數僅 .039（分布偏斜，少數歌很糟）。
                - 和 MA 剩餘差距的相關 .43。格位錯得少的一半歌 MA 差 .021，錯得多的一半 .043。
                - → 剩餘 MA 損失約一半來自少數網格很糟的歌（速度錯成兩倍或一半、拍點誤差大），一半是普遍的小幅格位錯。
              - **用 chord recognizer 重選小節相位**（`results/beat_diag90_phase.json`；90 首中相位正確的首數）：
                - smooth8：65。
                - `chordconf`：35 → **失敗**。後驗信心不分辨相位，模型在任何相位都一樣有把握。
                - **`chordchange`：70**（修正 9 首、弄壞 4 首）→ 和弦變化落在下拍是可靠的相位線索。
                - `chordmix`（chordchange ＋ 0.5 × refine 自己的相位分數）：69（修正 7 首、弄壞 3 首）；和 chordchange 同級。
                - **90 首 e2e**（`results/e2e90_phase_llc.json`，vs smooth8）：cc MA +.003 ± .002 / CA +.001 ± .004；ccmix +.000 / +.002。
                  - 被修正相位的 9 首 CA +.014，被弄壞的 4 首也 +.010（噪音）。
                - → **小節相位修正對 e2e 沒有可測的收益，不採用**（維持較簡單的 smooth8）。
                - 剩餘 oracle − smooth8 約 MA .03 / CA .01，分散在許多小的網格誤差上；節拍這條線的報酬已遞減。
      - **GPU 規則（12-15）**：
        - 每張卡最多約用 50%（同學要求）。`polite.py` 傳 `P2G_MEM_FRACTION=0.5`，`p2g/__init__.py` 用 `torch.cuda.set_per_process_memory_fraction` 設上限。
        - 與 msuff 合計 ≤ 50%。
        - lab5090-0：msuff 的 E3m2 先跑，我們同時只跑 0.25 的小評估（`big_llc_c` 的 CSR 與 oracle content）；之後 `llc6`、`llc_s3` 以 0.5 跑（`x_l0.sh`）。
      - **12-15 結果**：
        - **`llc_s2`（預設配方換 seed 2）**：
          - CSR（T2）.928，`tmeldq5_llc` 為 .940。
          - 每難度 CA .904 / .903 / .905。
          - 90 首 e2e，s2 − s1（配對，±SE）：
            - MIDI：MA −.006 ± .002，CA +.001 ± .005。
            - audio_refine_smooth8：MA −.003 ± .003，CA −.002 ± .005。
          - 結論：seed 間差異約 .005；預設的 e2e 數字可以重現。
        - **`big_llc_c`（206M，接續到 1200 步）**：
          - CSR .921，較 `big_llc` step 1400 的 .935 低。
          - LLc .780 / .806，85M 為 .784 / .804。
          - 206M 再訓練仍未超越 85M。模型大小不是目前的瓶頸，瓶頸在輸入品質（L 旋律 F1 .82、和弦 .81）。
        - **`llc_p1`（只用學習到的旋律與和弦輸入，p_lmel = p_lchord = 1.0）**：
          - CSR .931。
          - LLc .790 / .812；預設 .784 / .804，`llc_s2` .785 / .796。
          - 90 首 e2e，p1 − s1：
            - MIDI：MA +.003 ± .002，CA +.000 ± .005。
            - 錄音：MA −.001 ± .002，CA +.004 ± .004。
          - 結論：與 seed 間差異同級。訓練輸入分布完全改成部署時的分布也沒有幫助，模型這一端已經飽和。
        - **`llc6`（ext6_big @ .05 旋律重練）**：CSR .929；e2e 與 LLc 結果待補（`x_e6.sh`、`x_oc6.sh`）。
        - **整體判斷**：
          - seed、模型大小、訓練輸入分布都沒有帶來差異。
          - e2e 最大的落差在轉譜：MIDI MA .79 → 錄音 .59。
        - **`llc6` 與 ext6_big @ .05 的 e2e（90 首；對照為預設模型 ＋ ext5bp @ .08）**：
          - `llc6` ＋ ext6：MIDI MA +.014 ± .006、CA +.005；錄音 MA −.008 ± .003、CA −.006。
          - 預設模型 ＋ ext6：MIDI MA +.014 ± .006、CA −.002；錄音 MA −.001、CA −.006。
          - LLc（ext6）：`llc6` .797 / .810，預設 .799 / .806。
          - 結論：ext6 只對 MIDI 的旋律有幫助（約 2 SE），重訓（`llc6`）沒有額外好處。不改預設。
        - **鋼琴專用轉譜器 Kong et al. 2021（`P2G_TRANSCRIBER=kong`）**：
          - 90 首轉譜：note F1 .752 → **.912**，pc F1 .783 → .919。
          - Kong 轉出的音數是參考的 .89 倍，Basic Pitch 是 1.06 倍。
          - 90 首 e2e，預設模型 ＋ ext5bp，相對於 Basic Pitch（配對）：

            | 模式 | MA | CA |
            |---|---|---|
            | audio_refine_smooth8 | **+.040 ± .008** | **−.042 ± .009** |
            | audio_oracle（.660 / .768 vs BP .623 / .811） | +.037 | −.043 |

          - ext6_big 的結果幾乎相同（+.034 / −.045）。
          - **物理解釋**：
            - 旋律變好，因為轉譜準。
            - 和弦變差，而且 oracle 節拍下也一樣，所以不是節拍的問題，是和弦辨識吃不到足夠的音。
            - 可能原因 1：Kong 的音在放鍵時就結束，延音踏板另外以 CC64 表示，被我丟掉了。和弦辨識因此看到的是被截短的音。
            - 可能原因 2：漏掉小聲的伴奏音（音數只有 .89 倍）。
          - **正在跑（12-16）**：
            - `kp`：`kong_pedal`，用踏板延長音長，lab4090。
            - `kpl`：`kong_pedal` ＋ onset 門檻 .2，lab5090-0。
          - 若 CA 回來：Kong 成為錄音預設，再用 Kong 轉譜重訓旋律抽取器與和弦辨識。
          - 若 CA 沒回來：改用混合方案，旋律取自 Kong，和弦取自 Basic Pitch。
      - **節拍線的結論**：
        - 錄音路徑唯一確定的收益是去抖動（90 首 MA +.030 / CA +.017），已部署。
        - 小節相位、前導空小節、平滑視窗大小都不是槓桿。
      - 機器（12-14 22:40）：
        - lab4090 空出來了，預設 recipe 的 seed 2（`llc_s2`）改在 lab4090 跑（`x_llcs2.sh`），之後跑兩個 seed 的 90 首 e2e。
        - lab5090-2 的佇列改成 `llc6` ＋ `llc_s3`（seed 3）。
        - `big_llc_c` 在 lab5090-0 被別人的 process 觸發 YIELD 後，**從第 600 步 resume 成功**（--resume 實戰驗證）。
        - 注意：這 30 首 render 都是固定速度；±8 拍（兩小節）的局部直線仍能跟上漸變的速度，但突然變速的歌未經測試。
      - 機器調度（12-14 14:25）：
        - lab5090-2 約 14:07 重開機，`llc6` / `llc_s2` 在第 10 步左右中斷，已重新啟動（`x_l2.sh`）。
        - lab5090-0 和 msuff session 協議：`big_llc` 評估完成後，msuff 的 gate pilot（約 9 GPU-h）優先；我們的 `big_llc_c` 等到 `logs/MSUFF_RELEASED` 出現才開始（`x_bigc2.sh`）。
      - 機器調度（12-14 下午）：
        - lab5090-0 斷線（ssh connection refused），`big_llc` 在約 1500 / 3000 步時中斷，206M checkpoint 只存在那台。
        - lab5090-2 恢復連線（2 × 5090）。
        - `polite.py` 改成只看 `CUDA_VISIBLE_DEVICES` 指定的那張卡（多卡機器上我們自己的兩個 job 不會互相讓出）。
        - `llc6` 從 lab4090 移到 lab5090-2 GPU0；GPU1 跑 `llc_s2`（預設 recipe，seed 2）。
        - lab5090-1 在 seed replicate 之後接 `llc_p1`（p_lmel = p_lchord = 1.0）。
      - 診斷（lab4090）：(1) 錄音 ＋ oracle 節拍下比較 ext5bp 和 ext6_big；(2) `llc6`：用 ext6_big @ .05 的 lmel 重練 llc 這一步，再跑 e2e。
    - **206M `big_lr1e5_6k`**（在約 2735 步停止、取 best）：T1 .973 / .934、CSR .959 / .877 / .955（平均 .930）、T2 CA .928、Hchord .931、H .936 / .856。
      - 部署輸入 L ＋ Lc（ext5bp @ .30）時只有 **.747 / .740**：沒有 melody thinning 時，大模型一樣會崩。
      - → `big_llc`（lab5090-0，polite）：206M ＋ `--p_lmel 0.5 --p_lchord 0.5` ＋ quantile 目標，3000 步。
      - 另外：`train_grpo` 現在若設了 `--p_lmel` / `--p_lchord` 卻沒有載入對應資料，會直接報錯（lab5090-0 原本缺 `lchord_pop909.pkl`，已補上）。
    - → `tmeldq5_llc`（lab4090）：直接用部署輸入訓練（`--p_lmel 0.5 --p_lchord 0.5`，lmel = ext5bp @ .08）；oracle content 新增 LLc @ .08 欄位（`--melody_thr`），接著跑 e2e。
  - **新預設（12-14）：`tmeldq5_mlp` ＋ ext5bp @ .08 ＋ learned chord ＋ beam 2 × G8**（`arrange.py` 和 `demo_app.py`；release `p2g_tmeldq5.pt`）。
    - 對照前一個預設（`x4dq` ＋ rule melody）：MIDI 旋律 .652 → .767（30 首中 25 首進步），和弦 .802 → .792；錄音旋律 .499 → .568。
    - 結論：在 MIDI 上，旋律的瓶頸是 skyline 擷取，不是編曲模型。learned melody 必須搭配用 melody thinning 訓練過的模型，否則整體會跟著變稀疏。
  - → 等 `tmeldq5b`（用 lmel_5bp08 訓練）看能不能補回 CA 和密度，再決定要不要換掉 `arrange.py` 的預設。
  - 執行環境：e2e 從 Mac 移到 lab4090（`p2g_e2e` env：basic-pitch 0.4、fluidsynth、ffmpeg、pandas 2.2.3／numpy 1.26），30 首 × 2 種輸入只要約 20 分鐘（Mac 上約 12 小時）。
- **Bug（12-14）：第一次的 `tmeldq5` / `x4tmel5` 其實沒有用到 learned melody。**
  - `precompute_lmel.py` 用 feat=1 做 featurize，但 ext5bp 是 feat=2 → `KeyError: below_max`，pkl 沒有產生。
  - runner 找不到檔案時又會默默略過 lmel，所以 `--p_lmel 0.5` 實際上沒有作用。
  - 修正：precompute 改用 extractor 自己的 feat / max_notes；設定了 `P2G_LMEL` 但檔案不存在時直接報錯。
  - 重跑：`tmeldq5b_mlp` → `x4tmel5b_mlp`（lab4090，`x_lmel5.sh`）。
  - 舊的 `tmeldq5_mlp` 改當作對照組：`tmeldq` 再訓練 1500 步、只用 rule melody。結果 T1 .971 / .917（↑ 從 .966 / .903），小 CSR .95 / .87 / .95（↓），diversity .48（↓）。
  - → `tmeldq5_mlp`（lab5090-1）：用 ext5bp @ .08 重新計算 POP909 的 learned melody（`P2G_LMEL=_5bp08`），再訓練 1500 步，消除訓練和推論用的擷取器不一致。
   原本的計畫 `tmel_mlp`：從 `s1_tmel` 出發，套目前的 reward recipe，`--p_lmel 0.5`，3000 步（lab4090，排在 beam search 測試之後）。
2. **擷取模型在真實轉譜上只比 skyline 好一點**。評估方式：dev 歌曲用 Basic Pitch 轉譜，節拍已知，與人工 melody 比 note F1（`scripts/melody_bp_eval.py`）。

| 擷取方法 | F1 | P | R | 每個 window 選的音數（人工 19.9） |
|---|---|---|---|---|
| skyline | .511 | .417 | .661 | 31.5 |
| `melody_ext3`（thr .3） | .464 | .669 | .355 | 10.5 |
| `melody_ext3`（thr .05） | .519 | .584 | .466 | 15.9 |
| `melody_ext4n`（thr .05） | **.538** | .539 | .538 | 19.9 |

   擷取模型的 precision 高但不敢選音。模擬雜訊只修好一部分。
   → **`melody_ext5bp`（完成）**：從 ext3 出發，用乾淨 window 加上真實轉譜 window fine-tune 4 epoch，以「乾淨 dev 與轉譜 dev 的平均」挑 threshold。

| 真實轉譜（節拍已知）vs 人工 melody | dev F1 | test F1 | test P / R | 每個 window 選的音數（人工 19.1） |
|---|---|---|---|---|
| skyline | .511 | .513 | .418 / .664 | 30.4 |
| `melody_ext3` | .464 | .429 | .647 / .321 | 9.5 |
| `melody_ext4n`（模擬雜訊） | .492 | .459 | .639 / .357 | 10.7 |
| **`melody_ext5bp`（真實轉譜）** | **.678** | **.666** | .701 / .635 | 17.3 |

   在乾淨 MIDI 上也沒有退步：test F1 .812（ext3 .801）。真實雜訊比模擬雜訊有效得多（+.15 vs skyline）。端到端測試（mlp8k8 ＋ ext5bp、tmel ＋ ext5bp）在本機進行中。
   原本的做法：本機把 POP909 全部渲染再轉譜（`scripts/build_bp_pop909.py`），用真實轉譜資料 fine-tune，並以「乾淨 dev 與轉譜 dev 的平均」挑 threshold。轉譜資料做完會自動在 lab4090 開跑。

### 2.10 大 CSR test（n_cond 1000）與連續難度目標（2026-12-13）

每個 level 的 CSR 標準誤約 ±.01，原本 n_cond 200 時約 ±.02。

| 系統 | CSR beg / int / adv | D beg / int / adv | T2 MA / CA | T3 CA | 密度 beg / int / adv |
|---|---|---|---|---|---|
| `mlp8k8`（預設） | .953 / .842 / .950 | .38 / .68 / 1.11 | .967 / .884 | .856 | 3.47 / 3.48 / 3.84 |
| `p4_lr1e5_mlp` | **.964** / .851 / .919 | .37 / .69 / 1.04 | .970 / .887 | .871 | 3.41 / 3.50 / 4.00 |
| `x4_mlp`（12k 步） | .944 / .858 / .937 | .38 / .67 / 1.14 | **.972 / .913** | **.886** | 3.37 / 3.62 / 4.02 |
| `dq_mlp`（quantile 難度目標，1000 步） | .938 / **.877** / .865 | .40 / .69 / .97 | .967 / .900 | .870 | 3.63 / 3.66 / 4.24 |

觀察：
- 在大 test 上，`x4_mlp` 的 CSR 平均（.913）和 `mlp8k8`（.915）在誤差內，但 T2 / T3 的 CA 高約 .03；之前對人工標註也是 .651 / .761 vs .649 / .755。它是取代預設的候選，等 `lc_mlp` 的結果一起決定。
- 純 quantile 難度目標：int CSR +.035，但 adv −.085。原因是 adv 的目標把 D 往下拉向 band 邊緣（1.11 → .97），常常掉出 band。
- **對照組 `e_mlp` 的 step 1000**（同樣從 `x3_mlp_s1` 再訓練 1000 步，用原本的 band reward）：CSR .971 / .819 / .898，CA .886 / .862。光是多訓練就讓 adv −.05、int −.02，可見 CSR 在訓練中本來就會漂移。和正確的對照組比，quantile 目標的效果是 int +.058、adv −.033、beg −.033，平均持平（.893 vs .896），等於只是把達成率在難度之間重新分配。另外 CA 有 +.014 / +.008。
- **Bug（12-13 發現）**：開 `--diff_target` 時，T2 的 cond 多了 `dq`，原本的判斷 `set(c) == {"diff"}` 不成立，T2 的 per-level style matching 就被默默關掉了。所以 `dq_mlp` 的結果混了「沒有 style matching」的效果，例如 beg 密度 3.63（預設 3.47）。已修正 `train_grpo.py`，改在 lab4090 重跑：`dq3q_mlp`（純 quantile）和 `dq3h_mlp`（hybrid），各 1000 步，接大 CSR test。
- **修正後重跑 `dq3q_mlp`（純 quantile ＋ style matching）**：CSR .962 / .877 / .915（平均 .918），CA .887，密度 3.60 / 3.46 / 3.76，D .39 / .68 / 1.01。
  - 對照 `e_mlp` step 1000（.971 / .819 / .898，平均 .896）：int **+.058**、adv **+.017**、beg −.009，平均 +.022。
  - 對照 `mlp8k8`（.915）：int +.035，adv −.035，平均持平。
  - 所以連續目標確實修了最弱的 int，而且不再犧牲 adv。之前 `dq_mlp` 的 adv 退步，大部分是 style matching 被關掉造成的。hybrid 版 `dq3h_mlp` 跑完後再決定要用哪一個。
- **hybrid 版 `dq3h_mlp`**：CSR .949 / .865 / .884（平均 .900），CA .894、T3 CA .870。CA 略高，但 CSR 比純 quantile 低 .018。
  - **結論：採用純 quantile 目標**（`diff_mode quantile` ＋ `--diff_target`）。
  - → 預設候選 `x4dq_mlp` = `x4_mlp` ＋ 1500 步 quantile 目標（lab4090），接完整 eval、大 CSR test 和 Lc oracle content。
  → 原本的計畫 `dq2_mlp`：hybrid reward = band reward ×（.5 ＋ .5 × in-band quantile shaping），保留硬邊界，band 內才有密集梯度；adv 的目標 quantile 也往上調到 .72–.97。對照組 `e_mlp` 的 step 1000 等它跑完再測。

### 2.11 Learned chord 進 RL（`lc_mlp` vs 對照 `e_mlp`，各 2000 步）

| 輸入（200 segments）| `e_mlp` MA_h / CA_h | `lc_mlp` MA_h / CA_h |
|---|---|---|
| E（rule chord） | .648 / **.761** | .651 / .750 |
| Lc（learned chord） | .649 / **.818** | .650 / .814 |
| 人工 chord | .649 / .901 | .650 / .900 |
| 人工 melody ＋ chord | .923 / .824 | .925 / .827 |

標準 eval：T1 CA .906 vs .898；CSR .96 / .85 / .94 vs .97 / .86 / .94。

結論：
- **訓練時用 Lc 沒有額外好處**。只在推論時把 prompt 換成 Lc，就已經拿到全部的提升（.761 → .818，+.057）。
- 這也表示 reward 的參考換成 Lc 不會讓 RL 突破 proxy 天花板。模型其實已經會照 prompt 的和弦彈（給人工 chord 就是 .90），瓶頸在 chord 辨識本身。
- **處置**：`scripts/arrange.py` 預設改用 learned chord（`--chord_ckpt`，`p2g_chord.pt` 已上傳 release），不需要重訓。這條線關閉。
- 下一個槓桿是 chord recogniser 本身（Lc vs human chord_full .865）：可以試更大的模型，或 joint melody＋chord。

### 2.12 跨 segment beam search（`arrange_songs(beam=…)`，mlp8k8，40 首 test 歌）

| 選擇方式（每段生成數） | MA | CA | 接縫八度跳 | 段內八度跳 | 接縫大跳 |
|---|---|---|---|---|---|
| greedy G4（4） | .959 | .880 | .261 | .243 | .0088 |
| greedy G8（8） | .961 | **.896** | .245 | .232 | .0043 |
| beam 2 × G4（8） | .961 | .887 | .206 | .241 | .0063 |
| beam 4 × G4（16） | .960 | .879 | **.167** | .241 | **.0024** |

觀察：
- **beam 修好了接縫**。beam 4 的接縫八度跳（.167）甚至低於段內（.241），代表段落交界不再是 artefact 的來源。
- 代價是每段的品質：beam 保留的是整條路徑分數最高的，接縫項會壓過單段 reward，CA 比同 budget 的 G8 低 .01–.02。
- 候選加倍的結果：

| 選擇方式（每段生成數） | MA | CA | base（整體 reward） | 接縫八度跳 | 段內八度跳 | 接縫大跳 |
|---|---|---|---|---|---|---|
| beam 2 × G8（16） | .961 | .887 | **.915** | .199 | .230 | .0026 |
| beam 4 × G8（32） | .960 | .884 | **.915** | .172 | .229 | .0118 |

- CA 沒有補回來（.887 vs G8 的 .896），因為路徑分數裡的接縫項本來就會換掉一些單段 CA 較高的候選。但整體 reward 最高（.915），接縫八度跳比 G8 少 20%，接縫大跳也最少。
- **處置**：`arrange.py` 預設改為 beam 2 × G8、oct 1.0（生成量是舊預設的 4 倍；整首編曲是離線的）。`--beam 1 --G 4` 是快速模式。

### 2.13 錄音輸入的和弦（2026-12-13）

| 錄音輸入（12 首，節拍修正後） | MA_h | CA_h |
|---|---|---|
| rule melody ＋ rule chord（預設） | .489 | **.854** |
| rule melody ＋ learned chord（乾淨 MIDI 訓練） | .489 | .841 |
| rule melody ＋ `chord_bp`（加轉譜資料 fine-tune） | .489 | .851 |
| `melody_ext5bp` ＋ rule chord | .544 | .697 |
| `melody_ext5bp` ＋ learned chord | **.551** | .708 |

`chord_bp` 的逐拍正確率（test，完整和弦標籤）：

| 方法 | 乾淨 MIDI | 真實轉譜（速度已知） |
|---|---|---|
| rule E | .790 | .883 |
| `chord_bp` | .844 | **.906** |

觀察：
- **轉譜後的和弦反而比較好認**：rule E 從 .790 升到 .883。FluidSynth 渲染的殘響被 Basic Pitch 轉成比較長的音，每一拍響著的和弦音變多。
- 所以在錄音輸入上，learned chord 的進步空間只剩 +.023（乾淨 MIDI 上是 +.054），端到端看不出差別（.851 vs .854）。12 首的逐首差異有 ±.05，雜訊比效果大。
- **處置**：錄音輸入維持 rule chord；MIDI 輸入用 learned chord（`arrange.py` 預設）。
- `melody_ext5bp` 讓 MA_h +.06，但編曲變稀疏（每拍 2.4 個音，預設 4.0），CA 跟著掉。要靠 `tmel_mlp`（Stage 1 melody thinning）解決。
- e2e 測試只有 12 首，檢定力不足：之後的關鍵比較要擴大到 30 首以上。
- **30 首基準**（`results/e2e30_default.json`，mlp8k8，rule melody ＋ rule chord，± 為標準誤）：
  - 乾淨 MIDI：MA_h .650 ± .034、CA_h .768 ± .024
  - 錄音（節拍修正）：MA_h .499 ± .019、CA_h .803 ± .017
  - 以後的新組合都和這個比（配對比較，同一批歌）。
- **30 首配對：錄音 ＋ `melody_ext5bp`（mlp8k8）vs 基準**：MA_h **+.050 ± .008**、CA_h −.138 ± .016、每拍音數 −1.64 ± .09。旋律進步是真的，但 mlp8k8 在 learned melody 上變稀疏的副作用也是真的，要等 `tmel_mlp_6k` 再測。

### 2.14 206M 大模型 ＋ 目前的穩定 recipe（`big_lr1e5`，3000 步，lab5090-0）

| 系統 | 步數 | T1 MA / CA | CSR beg / int / adv | diversity |
|---|---|---|---|---|
| `p4_lr1e5_mlp`（85M） | 6000 | .977 / .899 | .97 / .85 / .93 | .486 |
| `x4_mlp`（85M） | 12k | .978 / .925 | .94 / .82 / .92 | .482 |
| **`big_lr1e5`（206M）** | **3000** | .967 / .893 | .92 / .82 / .94 | .475 |

dev 曲線（T1 CA）在相同步數下：206M 在 step 2000 是 .873，85M 是 .806。

觀察：
- 206M 用一半的步數就追上 85M 6000 步的 CA。之前 206M 只在 Stage 1 試過，因為當時 RL 不穩定；有了 masked_lp 之後，recipe 可以放大到大模型。
- 目前延長到 6000 步（`big_lr1e5_6k`），之後接完整 eval、大 CSR test，以及 E / Lc 輸入的 oracle content。

### 2.15 新預設：`x4dq_mlp`（2026-12-13）

`x4_mlp` ＋ 1500 步 quantile 難度目標。

| 系統 | T1 MA / CA | CSR beg / int / adv（n 1000） | CSR 平均 | T2 CA | T3 CA | diversity | Lc 輸入 MA_h / CA_h | 人工 chord 輸入 CA_h |
|---|---|---|---|---|---|---|---|---|
| `mlp8k8`（舊預設） | .974 / .895 | .953 / .842 / .950 | .915 | .884 | .856 | .48 | .649 / .814 | .897 |
| `x4_mlp` | .978 / .925 | .944 / .858 / .937 | .913 | .913 | .886 | .482 | | |
| `dq3q_mlp` | | .962 / .877 / .915 | .918 | .887 | .864 | | | |
| **`x4dq_mlp`** | **.978 / .929** | **.966 / .877 / .932** | **.925** | **.921** | **.898** | **.519** | .647 / **.826** | **.923** |

- 每一項都持平或更好：int CSR +.035、CA +.03–.04、diversity 也回升（.48 → .52）。
- **處置**：`arrange.py` 和 `demo_app.py` 的預設改為 `x4dq_mlp`，`p2g_x4dq.pt` 已上傳 release。
- **30 首整首歌配對 e2e**（vs `mlp8k8`，rule melody ＋ rule chord，greedy G4，± 為標準誤）：
  - MIDI：MA_h −.001 ± .003、CA_h +.009 ± .007、密度 +.11、D +.05
  - 錄音：MA_h ±.000、CA_h +.012 ± .009
  - 整首歌上 CA 的提升方向一致但很小（約 1.3 個標準誤），比 segment 層級（+.03–.04）小得多。也就是說，在整首歌的 e2e 裡，瓶頸是輸入端（E 的旋律和和弦），不是模型。和 2.11 的結論一致：給人工 chord 時 CA_h 是 .923。
- **`x5dq_mlp`（從 `x4dq` 再訓練 2000 步）**：CSR .948 / .864 / .947（平均 .920 vs .925），T1 CA .925 vs .929；開發集 CA 在 +1000 步達到高峰 .940 後回落。
  - **結論：目前的 reward recipe 已經飽和**，預設維持 `x4dq_mlp`。
  - 下一個槓桿是讓模型對 learned melody 更穩健 → `x4tmel_mlp`（`x4dq` ＋ `--p_lmel 0.5` ＋ quantile 目標，2000 步，lab4090）。
- **目前 `arrange.py` 完整預設**（`x4dq_mlp` ＋ learned chord ＋ beam 2 × G8 ＋ oct 1.0），30 首 MIDI 配對 vs 舊預設（`mlp8k8`、rule chord、greedy G4）：MA_h .652（+.002 ± .002）、**CA_h .802（+.033 ± .011）**、密度 4.03。Round 8 的改動合起來，整首歌的 CA 進步約 3 個標準誤。

---

## 3. 未來需要做的實驗

### 3.1 Behavior 還不夠好的地方（已有量測到的差距）

| # | 問題 | 現況 | 參考 / 上限 | 打算做的實驗 |
|---|---|---|---|---|
| 1 | **End-to-end melody fidelity 低** | MA_h .649（E）/ .715（learned melody） | 給人工 melody 時 .920。MIDI-BERT per-note 97.1 %，我們 92.0 % | 用未標註的 piano MIDI 對 melody extractor 做 masked-note pre-training，再用 POP909 fine-tune。**需要新資料：Aria-MIDI 的授權（CC BY-NC-SA）要你同意** |
| 2 | **和弦：CA_h 離 oracle 還遠** | .755（E）、.814（Lc） | 人工 chord .897 | Lc 接入 RL（見 3.2 第 1 項）。另外試 extractor ＋ chord 的 joint model |
| 3 | **Rule reward 已到 proxy 天花板** | BoN N 32 的 CA_h 只 +.005，但 coverage@32 有 .821 | 更好的樣本存在 | 把 reward 的參考從 E 換成 learned E（Lc / L），看 BoN 是否重新有效。這是判斷「RL 還能不能再推」的前提 |
| 4 | **int 難度最弱** | CSR .84（beg .95 / adv .96） | | D 帶太窄，R_diff 是平坦的 band reward（約 60 % 飽和）。改成連續目標：取一個目標 quantile，reward −\|q(D) − target\| |
| 5 | **beginner 不夠稀疏** | notes/beat beg 3.50 ≈ int 3.52 | GAPS 3.30 / 3.70 / 4.25 | RL 主要靠手的位置來控制難度，不是靠音數。可以試 per-level 密度 matching 的權重，或把密度放進難度目標 |
| 6 | **int / adv 偏稀疏** | 3.52 / 3.82 | GAPS 3.70 / 4.25 | 同上；也和 #2 有關 |
| 7 | **Diversity 隨訓練下降** | T1 .477（Stage 1 .617）；T3 .23–.28 | | 確認是否影響使用者。可試 group 內 diversity bonus，或對 style matching 做 temperature annealing |
| 8 | **接縫 melody 八度跳** | 接縫 .263 vs 段內 .239 | | 目前是 greedy 選擇。改成跨 segment 的 Viterbi / beam（見 3.2） |
| 9 | **CSR 評估雜訊大** | adv CSR 在不同 checkpoint 之間落在 .92–.97 | | 更大的 CSR test（例如 1200 segments）。不解決的話新模型無法取代預設 |
| 10 | **沒有人的評估** | 全部都是 automatic metric | | listening test 和實際彈奏測試（可彈性、像不像原曲） |

### 3.2 還沒做的實驗

| # | 實驗 | 目的 | 狀態 / 前置條件 |
|---|---|---|---|
| 1 | **Learned chord 進 RL**：prompt 的 chord 改用 Lc，R_harm 的參考也改用 Lc | 讓模型在訓練時看到正確的和弦，並修正 reward 的 proxy 天花板（3.1 #2、#3） | 可以直接做。之後讓 arrange.py 預設用 Lc 並更新 release |
| 2 | 跨 segment 的 Viterbi / beam 選擇（AccoMontage 式） | 接縫，整體最佳化而非 greedy | 不需要訓練 |
| 3 | 連續難度目標 reward ＋ DAPO dynamic sampling | int CSR、R_diff 稀疏 | 一次短 run |
| 4 | Melody extractor 的 self-supervised pre-training | 3.1 #1 | 需要資料授權同意 |
| 5 | Stage 1 擴大資料（DadaGP 約 26k tabs） | MIDI-to-Tab 報告 pre-training 有 +4 pts | DadaGP 需要申請 |
| 6 | 更大的模型（206M）搭配 masked_lp 的穩定 recipe | 之前 206M 只在 Stage 1 試過，RL 當時還不穩定。現在 recipe 可以 scale，值得重測 | 需要 32 GB 卡（lab5090） |
| 7 | 輸入不乾淨的情況：用 transcription 的 MIDI（多音、漏音、時間不準）當輸入 | 研究計畫 v0.2 的問題 3，完全沒做 | 需要選一個 transcription model 和資料 |
| 8 | PBT（lr、style weight） | GRPO 是 non-stationary 的 | 需要多張卡 |
| 9 | `p4_b0_mlp` 的 test eval | β 0 ＋ masked 完整比較 | lab5090-0 目前連不上 |
| 10 | hand 系列的第二個 seed | 確認 T1 CA .846–.862 的落差是否只是雜訊 | 優先度低（這條線已經關閉） |

### 3.3 優先順序（2026-12-13）

排序原則：
- 先做能直接改善 behavior、而且已經量到差距的。
- 再做決定「預設換不換」所需的量測。
- 被資料授權或硬體卡住的放最後。

| 優先 | 實驗 | 為什麼排這裡 | 狀態 |
|---|---|---|---|
| **P0** | 人工評估（聽測） | 目前唯一完全沒有的人類證據。由同學作答 | 網頁：`listening_test/`。系統包含 Ours、Ours（音訊輸入）、B2、B1，另有難度排序、接縫、風格、注意力檢查 |
| **P0** | learned chord 進 RL（`--p_lchord 1`） | 量到最大的 behavior 槓桿（CA_h .755 → .814 只靠 inference），也是判斷 reward 天花板的前提 | **完成（2.11）**：訓練時用 Lc 沒有額外好處；arrange.py 預設在推論時用 Lc（CA_h +.057） |
| **P0** | 髒輸入（錄音 → 轉譜 → 編曲） | 研究計畫的問題 3，完全沒做；有工具就能自動化 已完成第一輪（2.9）：節拍修正把 CA_h .685 → .854。下一步：錄音輸入時的旋律擷取（`melody_ext3`）＋ learned chord |
| P1 | 更大的 CSR test set | 不做的話新 checkpoint（`p4_lr1e5_mlp`、`x4_mlp`）無法取代預設 | **完成（2.10）**：`x4_mlp` CSR 持平、CA +.03，是預設候選 |
| P1 | 跨 segment Viterbi / beam | 接縫八度跳，不需要訓練 | **完成（2.12）**：`arrange.py` 預設改為 beam 2 × G8 |
| P1 | 連續難度目標 ＋ dynamic sampling | int CSR .84 是最弱的條件 | `dq_mlp`：int +.035，adv −.085（2.10）。改試 hybrid（`dq2_mlp`，lab5090-2） |
| P1 | 206M 大模型 ＋ 穩定 recipe | 「不要把模型做太小」；masked_lp 之後才有意義 | 3000 步已追上 85M 6000 步（2.14）；延長到 6000 步中 |
| P2 | POP909 以外的曲子 | 泛化能力。可只用自動指標（MA/CA vs E、可彈性），但需要先選資料集並同意授權 | 等你決定資料集 |
| P2 | 其他 RL 演算法（DPO / 有 value 的 PPO） | 方法學完整度；預期對 behavior 的幫助小於 P0 / P1 | |
| P2 | 外部 baseline | 這個任務沒有現成開源系統。可以拼一個「piano reduction ＋ Fretting-Transformer 指法」的 pipeline，或用 MuseScore 自動轉 TAB | |
| P2 | GAPS 風格合不合適 | 要有流行吉他 tab（DadaGP 需申請）才能做對照。聽測裡已加「風格 / 適合度」題目，先拿人的判斷 | 聽測涵蓋一部分 |
| P3 | DadaGP 擴大 Stage 1、melody extractor pre-training | 卡在資料申請 / 授權 | 等你同意 |
| — | 不用 Stage 1、直接 GRPO | **其實已經做過**：A5（v1 recipe，800 步）MA .006，塌成約 4 個空弦音（README Results 表）。要的話可以用現在的 recipe 再跑一次補齊 | 低優先 |

**目前的 GPU 狀況（2026-12-13）：**
- 四張卡都恢復了。
- lab4090 和 lab5090-0 可長期使用。
- lab5090-1 和 lab5090-2 只能借用，透過 `polite.py` 執行，有人要用就立刻讓出。

### 聽測第一輪結果（12-16 整理；6 份，全部通過注意力題）

- **刺激的版本**：舊模型 `mlp8k8`，以及舊的錄音流程（Basic Pitch → librosa 節拍）。沒有學習式旋律 / 和弦抽取、refine / smooth、beam。**不是目前的預設。**
- **整體分數（1–5，平均 ± 95% CI，每系統 n = 30）**：

  | 系統 | 整體分數 |
  |---|---|
  | B2 規則 | **3.83 ± .42** |
  | B1 | 3.20 ± .40 |
  | Ours | 2.93 ± .43 |
  | Ours（錄音輸入） | **1.33 ± .22** |

  - 最喜歡哪個版本（共 30 次選擇）：B2 19、Ours 6、B1 5。
- **配對（同一人、同一首）Ours − B2**：

  | 項目 | 差值 | 較好 / 較差 |
  |---|---|---|
  | 整體 | −.90 ± .55 | 3 / 16 |
  | 旋律清楚 | −.97 ± .51 | — |
  | 和聲 | −.93 ± .56 | — |
  | 像吉他 | −.70 ± .54 | — |
  | 同一首歌 | −.53 ± .35 | — |

  5 首歌中，每一首都是 B2 ≥ Ours。
- **難度感知**：3 個版本完全排對的比例 .39（隨機 .17），兩兩排對 .63（隨機 .50）。
- **接縫**：平順 3.83，有 58% 的人注意到跳動。
- **解讀**：
  - 自動指標（MA / CA / CC）上 Ours 接近或贏 B2，但人聽起來是 B2 較好。
  - 旋律清楚 −.97 最明顯：B2 把旋律完整放在最上聲部，加上和弦形狀，聽感清楚飽滿。我們的編曲可能讓旋律被伴奏蓋過，或節奏太碎。
  - 錄音版 1.33 基本上是壞掉的，來自舊流程（無 refine / smooth / 學習式抽取）。
- **對繳交的影響**：這是目前最大的缺口。需要用目前的預設與錄音流程重做刺激（第二輪），並增加人數。

### 聽測補充版（12-16 上線：https://scf1030.asuscomm.com:18082/fix/）

- **重做範圍**：第一輪只有兩個系統用了舊版：Ours（`mlp8k8`）和 Ours-audio（舊錄音流程）。其他都有效：鋼琴參考、B1、B2、難度、接縫、風格。
- **補充版內容**：
  - 第一輪的 5 首 MOS 歌，每首 3 段：
    - `ours2`：目前預設模型（`tmeldq5_llc`，beam 2 × G 8），輸入與第一輪 Ours / B2 相同（標註旋律與和弦）。
    - `ours_audio2`：目前錄音流程（refine ＋ smooth、ext5bp @ .08、學習式和弦）。
    - 第一輪的 B2 原檔：當定錨，用來把兩輪放到同一把尺上。
  - 鋼琴參考也用第一輪原檔。
  - 約 5–8 分鐘，共 8 頁。
- **部署**：獨立的伺服器容器（`p2g_listen_fix`，8091），資料與 admin key 分開，同一個 Caddy 用 `/fix/` 路徑轉發，不需要新的路由器 port。第一輪網站與作答資料不受影響。
- **刺激檢查**（clip 內最高音與標註旋律的 pc F1，參考用）：
  - Ours-audio：r1 .37 → 新版 .51（5 首中 4 首變好）。
  - Ours（MIDI）：.48 → .46，持平。表示第一輪的 Ours 與現在的預設差不多，「B2 > Ours」的結論大致仍成立。
  - B2 的最高音最貼近旋律（.56），這可能就是「旋律清楚」分數高的原因。

## 12-16 Round-2 listening test, designed from round 1

**Correction survey withdrawn.** The `/fix/` survey (never sent, 0 responses) re-made only Ours and Ours-audio. But the current default plays almost the same notes as round 1's Ours (top-line melody .47 vs .48, 151 vs 157 notes per clip), so its result could be guessed in advance. `/fix/` now redirects to `/r2/`.

**What round 1 says listeners reward.** Across the 20 clips:
- Overall rating rises with melody as the top voice: r +.36, and r +.47 for "melody clear".
- Overall rating falls with note count: r −.38, and r −.47 for "natural guitar".
- B2 keeps every onset on the source rhythm (100%); Ours manages 89%.

`arrange.listener_terms` measures three things per segment:
- top: share of melody notes played as the highest note
- sync: share of output onsets on source onsets
- npq: notes per quarter note

**Re-ranking alone is not enough.** Picking among 8 candidates with weights from 0 to 3 cut notes per clip only from 144 to 130 (8 tuning songs). The weight barely matters because the candidates are too alike.

**GRPO with the listener reward (`--lis_w`).** Fine-tune of tmeldq5_llc, 600 steps, otherwise the same recipe.

| run | listener reward | notes per clip (8 tuning songs; B2 108) | T1 chord accuracy (default .92) | chord coverage (.97) | melody accuracy (.978) |
|---|---|---|---|---|---|
| llc_lis | top 1, sync 2, linear npq penalty 0.3 | 76 | **.56–.60** | .86 | .98 |
| llc_lis2 | same, but npq penalised only above 3.0 notes/quarter (weight 0.5) | 87 | .81 | .94 | .978 |
| llc_lis3 | npq penalised only above 3.4 (B2's level), sync 1, harmony weight 1.5 | 91 | **.88** (best ckpt, step 200) | .96 | .980 |

- A linear density penalty removes chord tones; a penalty only above a density target keeps most of them.
- llc_lis2 difficulty-condition satisfaction: beg .91 / int .87 / adv .97 (default .96 / .90 / .96).

**Round-2 survey** (`listening_test/build_round2.py`, `site_round2/`, `deploy_round2.sh`; live at `/r2/` for review, 0 responses).
- 5 round-1 songs, same passage as round 1. Clips in each song:
  - piano reference: round-1 clip
  - old Ours: round-1 clip, byte for byte, so it anchors the scale to round 1
  - new Ours: **llc_lis3** (swapped in 12-18, replacing llc_lis2) with re-rank weights picked on 8 other songs
  - B2: round-1 clip
  - on 2 songs, new Ours from the piano audio
- Four ratings per clip: melody, harmony, natural guitar, overall. Then a favourite per song.
- Attention check: the same clip twice; the answer must be "about the same".
- New Ours on the survey songs, mean over the 5 clips:

  | | notes per clip | top-line melody F1 | on source onsets | T1 chord accuracy |
  |---|---|---|---|---|
  | current default | 138 | .87 | 92% | .92 |
  | llc_lis2 | 82 | .94 | 96% | .81 |
  | llc_lis3 | 87 | .89 | 93% | .88 |
  | B2 | 106 | .99 | 100% | — |

- llc_lis3 was chosen for the survey: almost the same cut in notes as llc_lis2, with most of the harmony kept.
- llc_lis3 difficulty-condition satisfaction: beg .94 / int .88 / adv .98.
- The beginner vs advanced pairs were dropped: under llc_lis2 they differ by only 1–5 notes, so the answer is predictable.

## 12-18 Voicing reward on top of the listener reward (`x_llisv.sh`, lab5090-0)

The classmate's voicing reward (PR #3) penalises same-onset pitch-class doublings and rewards source chord-tone
coverage; it is ported into `--lis_w` (`doubling`, `chord_coverage`). Same init, steps and seed as llc_lis3.
Clip features follow the round-2 protocol (`listening_test/compare_ckpts.py`, `results/compare_ckpts.json`), as the
mean over 8 tuning songs | 5 survey songs.

| run | T1 CA | notes / clip | top-melody F1 | doublings / quarter | predicted overall |
|---|---|---|---|---|---|
| default tmeldq5_llc | .92 | 132 \| 130 | .88 \| .80 | .27 \| .26 | 3.27 \| 3.15 |
| llc_lis3 | .88 | 91 \| 88 | .92 \| .89 | .17 \| .11 | 3.67 \| 3.64 |
| llc_lisv (lis3 + doubling .5 + coverage 1) | .89 | 98 \| 97 | .88 \| .81 | .09 \| .04 | 3.56 \| 3.44 |
| llc_lisv2 (voicing, no density hinge) | .91 | 125 \| 126 | .88 \| .81 | .10 \| .05 | 3.33 \| 3.21 |
| B2 | — | 108 \| 106 | .98 \| .99 | .66 \| .73 | 3.64 \| 3.66 |

- Voicing removes doublings (−45–65 % vs lis3) and keeps CSR (lisv .95 / .89 / .96), but chord accuracy is no better
  than lis3. It leaves more notes and a less clear top melody, so its predicted rating is lower.
- Without the density hinge, voicing keeps CA .91 but hardly thins the texture.
- → llc_lis3 stays in the round-2 survey. Report: `report/report.md` § 4.6; demo `report/demo/` (D6).
- 12-19: `llc_lisv` added to every MOS song of the live round-2 survey (same protocol, clips from `compare_ckpts.py`); 4–5 versions per song, ~10–12 min; progress key `p2g_lt_r2d`; 0 responses at the time of the change.

- 12-19 round-2 survey revision (before any response): nickname now required (asks for the same nickname as round 1, 6/7 round-1 respondents gave one) plus a "did round 1?" question; the four rating questions reworded to name concrete things to listen for (melody audible vs. piano reference; count of wrong-sounding accompaniment notes; too busy / too sparse; want to hear again), same keys and 1–5 scale; rating page now says to listen to all versions first, warns about the later-is-better order effect, and allows ties. Store key bumped to p2g_lt_r2e so partial answers under the old wording restart. Round-2 MOS wording therefore differs from round 1: compare systems within a round, not absolute scores across rounds.

- 12-19 round-2 wording aligned with the arrangement literature (still before any response; store key p2g_lt_r2f): melody_clear → Faithfulness ("聽得出是同一首歌嗎", melody first), harmony_good → Harmonicity, natural_guitar → Naturalness ("像不像真人吉他手會做的改編", Q&A's human-arranger definition), overall → Overall musicality ("好聽嗎"). Data keys unchanged (server Q_MOS). Creativity left out on purpose: it is not a goal of a faithful arrangement and would add 25 % to the rating time. Playability is not asked of listeners (non-guitarists cannot judge it); it stays an automatic metric, and the guitar-skill background question allows a guitarist-only subgroup for Naturalness.

- 12-20 round 1 with all 7 responses (all pass the attention check; first-6 numbers reproduce the earlier table exactly): overall B2 3.86 ± .37, B1 3.31 ± .37, Ours 3.06 ± .40, Ours-audio 1.37 ± .20; paired Ours − B2 overall −.80 ± .49, melody −.89 ± .45, harmony −.77 ± .50, naturalness −.49 ± .50; B2 ≥ Ours on every song; favourite B2 19 / Ours 9 / B1 7; difficulty fully ordered 8/21 = 38 %. Conclusions unchanged. The round-1 fit (2.88 + 1.65·top_f1 − 0.008·notes) stays as fitted on the first 6, since it set the round-2 reward.

- 12-20 round 2, first 3 responses (rater A: did round 1, 5.9 min; rater B: new, 43 min; rater C: did round 1, 14 min; all pass the attention pair). Overall MOS: B2 3.73, lis3 3.07, lisv 2.93, old Ours 2.67, audio_new 2.17 (2 songs). Paired: lis3 − old +.40 ± .50 (7/5/3; every rater higher), lis3 − B2 −.67 ± .76, old − B2 −1.07 ± .59, lisv − lis3 −.13 (naturalness −.40). Without the 5.9-min rater: lis3 − old +.40, lis3 − B2 −.40. Favourite B2 10/15, lisv 3, lis3 1, old 1. Position means flat. Test-retest on identical clips: rater C within .2–.6 of round 1; rater A old Ours 3.0 → 1.8. Directional improvement, not significant at n = 3 (sign test p ≈ .34). Report § 4.7, R8/R9 rows updated.

## 12-20 改動 → 指標明顯進步（一覽）

已改寫成給非音樂背景讀者的完整說明，放在 [guide_zh.md](guide_zh.md)：
- 音樂概念先換成資料結構（note、pitch class、melody、chord、content、tab、難度 D）；
- 評估方法（客觀指標＋聽測）放在最前面，每個指標都有算法、範圍、越接近哪個值越好；
- 每個優化手段都寫「動機 → 做法 → 效果」。

PDF：`python3 report/zh/build_summary_zh.py` → report/zh/p2g_summary_zh.pdf。
