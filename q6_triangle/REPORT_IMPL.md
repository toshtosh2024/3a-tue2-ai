# 第6問 実装・検証報告書 (`REPORT_IMPL.md`)

## 1. 実装内容の概要

`docs/spec_q6.md` の仕様に従い、`q6_triangle/` 配下に GA による画像の三角近似システム一式（表現・バッチ描画・知覚適合度・進化オペレータ・比較アルゴリズム・実験ランナー・図表生成・IEC ツール・テストスイート）を実装した。

### 実装ファイル一覧
- [tri_ga/representation.py](../q6_triangle/tri_ga/representation.py): 可変長三角形リスト個体 `Individual`（1 三角形 = 10 実数遺伝子 `x1,y1,x2,y2,x3,y3,r,g,b,α`）、値域クランプ、マルチスケール初期化、パディング＋有効マスク `(P, N_max)` への変換、JSON シリアライズ。
- [tri_ga/rasterizer.py](../q6_triangle/tri_ga/rasterizer.py): PyTorch GPU/CPU 対応バッチラスタライザ。`(P, N, H, W)` を一括確保せずキャンバス `(P, H, W, 3)` に対し層 $t = 0 \dots N_{\max}-1$ をループして辺関数マスク＋$\alpha$ 合成を実行。$2\times 2$ スーパーサンプリング（`--ssaa 2`）、チャンク分割、およびシグモイド緩和による微分可能ソフトラスタライズ（`soft=True`）を実装。
- [tri_ga/images.py](../q6_triangle/tri_ga/images.py): `skimage.data` 標準画像（`astronaut` 顔クロップ・全体、`chelsea`, `coffee`, `rocket`）、合成幾何図形（`geometric`, `circles`, `squares`, `gradient`）、ノイズ付与（ガウス・ごま塩）、E5(b) 用の類似画像ペア生成（色相変換 `recolor`・微小並進＋色相変換 `shift_recolor`）。
- [tri_ga/fitness.py](../q6_triangle/tri_ga/fitness.py): 画素数×チャンネル数で正規化したプラガブル適合度クラス `FitnessEvaluator`。`l2`, `l1`, `lab`（CIELAB $\Delta E$）, `edge_l1`（Sobel 勾配重み）, `ssim`（桁落ちフリー DSSIM）, `ms_l1`（ガウシアンピラミッド 4 階層 L1）, `saliency_l1`（スペクトル残差顕著性重み）、およびオプションの `lpips` / `clip` ラッパーと三角形数罰則 $\text{err} + \lambda N$ を実装。
- [tri_ga/operators.py](../q6_triangle/tri_ga/operators.py): トーナメント選択、交叉 3 種（`none` / `uniform` 添字一様 / `spatial` 直線 2 分割・重心判定・元描画順マージ空間交叉）、突然変異（コサイン減衰 / 定数 / 自己適応 $\sigma$、頂点摂動＋剛体平行移動、描画順入替・追加・削除の構造変異、E5(b) 用の頂点凍結 `freeze_shapes=True`）。
- [tri_ga/ga.py](../q6_triangle/tri_ga/ga.py): 評価個体数カウンタ `EvaluationBudget` による厳密な予算管理を備えた単目的／可変長 GA エンジン。
- [tri_ga/nsga2.py](../q6_triangle/tri_ga/nsga2.py): 非優越ソート・重複個体抑制付き混雑度距離・外部アーカイブを備えた多目的 **NSGA-II**（近似誤差 vs 三角形数 $N$）。
- [tri_ga/baseline_greedy.py](../q6_triangle/tri_ga/baseline_greedy.py): サンプル `materials/triangleGA2.ipynb` に相当する「1 枚ずつ貪欲に重ねる層別 GA」（$\alpha=0.5$ 固定版・可変版）の同一予算再実装。
- [tri_ga/memetic.py](../q6_triangle/tri_ga/memetic.py): E6 用のソフトラスタライズ＋Adam 直接最適化、および GA と局所勾配降下を組み合わせたメメティック GA（獲得形質を書き戻す**ラマルク型**／書き戻さず選択評価にのみ用いる**ボールドウィン型**）。
- [iec.py](../q6_triangle/iec.py): E7 用の対話型進化計算（IEC）CLI ツール（9 候補の PNG・グリッド画像・HTML ギャラリー・`state.json` 書き出しと、選択番号入力による次世代生成 `init` / `step` / `interactive` サブコマンド）。
- [run_exp.py](../q6_triangle/run_exp.py) / [plot_results.py](../q6_triangle/plot_results.py): E1〜E7 の実験実行スクリプトと、保存済み CSV/JSON/PNG から図表を別生成するプロットスクリプト。
- `tests/` ([test_rasterizer.py](../q6_triangle/tests/test_rasterizer.py), [test_fitness.py](../q6_triangle/tests/test_fitness.py), [test_operators.py](../q6_triangle/tests/test_operators.py), [test_algorithms.py](../q6_triangle/tests/test_algorithms.py)): 全 41 件のユニット・統合テスト。

---

## 2. 不明点に対する合理的な設計判断の記録

1. **透過率の範囲 $[\alpha_{\min}, \alpha_{\max}]$**
   - デフォルトを `[0.05, 0.95]` に設定した。$\alpha_{\min} = 0.05 > 0$ とすることで、実質的に見えない不可視三角形（イントロン）が蓄積して可変長評価や固定枚数比較を歪めるのを防ぎ、$\alpha_{\max} = 0.95$ により背面層の色情報が完全に遮蔽されにくくした。
2. **頂点の回転方向（CW / CCW）の扱い**
   - 遺伝子摂動により 3 頂点の並び順が時計回り・反時計回りのいずれにもなり得るため、符号付き倍面積 $2S$ の符号で半平面辺関数を正規化し、向きによらず内部画素が正しく塗られる仕様とした（共線・面積ゼロの縮退三角形はマスク 0 として除外）。
3. **固定長モードにおける空間交叉の枚数維持方法**
   - 直線分割で親 A/B から三角形を集めると合計枚数が $N$ から前後する場合がある。固定長実験（E1〜E3 等）で厳密に $N$ 枚を保つため、枚数超過時は「分割直線に重心が最も近い（重複しやすい）三角形」から削り、不足時は「非採用側のうち分割直線に最も近い（隙間を埋める）三角形」から補う境界優先調整を導入した。
4. **適合度スケールの統一と SSIM 数値安定化**
   - 全指標を最小化形式かつ $[0, 1]$ 近傍のスケールに揃えた。特に CIELAB $\Delta E$ は白色点基準の明度幅 $100$ で正規化し（黒 vs 白で誤差 $1.0$）、重み付き誤差（`edge_l1`, `saliency_l1`）は画素重みマップの平均が厳密に $1.0$ になるよう正規化した。SSIM は $\text{DSSIM} = (1 - \text{SSIM})/2$ を用い、分子を $(\mu_X-\mu_Y)^2 C + B \cdot \text{Var}_G(X-Y)$ と代数変形することで float32 での桁落ちを防ぎ自己距離 `0.0` を厳密達成した。
5. **ソフトラスタライズの温度スケーリング（E6）**
   - 単純に辺関数値へシグモイドを適用すると小さい三角形ほど辺関数値が小さくなり過度にぼけるため、各辺の長さ $\|V_b - V_a\|$ で割った符号付きユークリッド距離 $d_{ab}(x,y)$ に対して $\sigma(d_{ab}/\tau)$（標準 $\tau \approx 1/\max(H,W)$）を適用し、三角形サイズに依存しない 1 ピクセル幅程度の滑らかな境界勾配を実現した。
6. **評価予算における勾配ステップの換算（E6）**
   - 異種手法間で予算管理を統一するため、`run_adam_soft` および `run_memetic_ga` では 1 個体に対する 1 回のソフト描画・誤差評価ステップを 1 評価（`evals += 1`）としてカウントし、併せて実計算時間 `elapsed_sec` も CSV に記録して評価回数軸・時間軸の両面から比較できるようにした。
7. **`astronaut` 画像の顔領域クロップ**
   - 仕様書の「astronaut 顔」の記述に基づき、`astronaut` 指定時は `skimage.data.astronaut()` の顔中心領域 `[15:255, 95:335]` を正方形クロップして指定解像度へリサイズする仕様とし、全体画像も `astronaut_full` として選択可能にした。

---

## 3. テスト（pytest）実施結果

`<repo>/.venv/bin/python -m pytest -v` を実行し、**40 passed, 1 skipped（所要 2.54 秒）** を確認した（スキップされた 1 件は実機 CUDA デバイス不在時の CPU-CUDA 出力一致テストであり、Colab GPU 上では自動的に実行される）。
- 既知の直角三角形の描画画素面積と解析面積（$0.24$）の一致、CW/CCW 不変性、$\alpha$ 合成および描画順依存性、パディング無効スロットの非干渉、$2\times 2$ SSAA、ソフトラスタライズの勾配伝播を検証済み。
- 全 7 種のコア適合度指標について、自己距離 $0$（$< 10^{-6}$）、線形補間に対する厳密な単調増加性、解像度正規化、自動微分可能性を検証済み。
- 全交叉・変異オペレータ適用後の値域 $[0,1]$ / $[\alpha_{\min},\alpha_{\max}]$、可変長範囲 $[N_{\min}, N_{\max}]$、`freeze_shapes=True` 時の頂点不変性、NSGA-II の非優越性、IEC の HTML/状態遷移を検証済み。

---

## 4. ローカル小規模動作確認結果（CPU, 64x64）

### 4.1 E1 縮小版（64x64, $N=35$, 集団 40, 予算 2,400 評価, 2 画像 × 7 指標 = 14 実行）
- **実行時間**: 全 14 実行＋全指標交差評価＋図表生成の合計 **53.03 秒**（1 実行あたり平均約 2.5〜4.4 秒、SSIM のみ約 9.8 秒。仕様の「1 回あたり 1 分以内」を十分に満たす）。
- **主な定量確認事項**（[cross_eval_summary.csv](../q6_triangle/results/E1/cross_eval_summary.csv) より）:
  - 各適合度で進化させた個体がそれぞれの対応評価軸で最良または上位を達成する明確な対角優位性を確認した（例: `astronaut` において CIELAB $\Delta E$ 最小は `lab` 学習時の `0.2054`、DSSIM 最小は `ssim` 学習時の `0.3187`、エッジ重み L1・マルチスケール L1・PSNR 最良は `edge_l1` 学習時の `14.74 dB`）。
  - 一方、純粋な `ssim` 単体目的では平坦背景に対する未整列エッジの分散増大ペナルティにより画素 PSNR が低下する（`geometric` で `12.37 dB` vs `l1` の `15.59 dB`）という視覚指標特有の興味深い性質も観察された。

### 4.2 E2〜E7 スモーク動作確認（64x64, 予算 240〜360 評価）
- E2（1.92 秒）、E3（1.08 秒）、E4（1.31 秒）、E5a/b（5.10 秒）、E6（4.28 秒）、E7（0.18 秒）のすべてがエラーなく完走し、`plot_results.py --exp all` により全 14 枚の図表生成を確認した。特に E6 ではわずか 240 評価でソフトラスタライズ＋Adam が L1 誤差 `0.0691`、ラマルク型メメティック GA が `0.0993`（標準 GA `0.1806`）へ急激に収束することを確認した。

### 4.3 生成された主な結果・画像ファイルパス
- E1 結果データ: [cross_eval_runs.csv](../q6_triangle/results/E1/cross_eval_runs.csv), [cross_eval_summary.csv](../q6_triangle/results/E1/cross_eval_summary.csv)
- E1 比較グリッド・交差評価表図:
  - [e1_grid_astronaut.png](../q6_triangle/results/E1/figures/e1_grid_astronaut.png)
  - [e1_cross_eval_astronaut.png](../q6_triangle/results/E1/figures/e1_cross_eval_astronaut.png)
  - [e1_grid_geometric.png](../q6_triangle/results/E1/figures/e1_grid_geometric.png)
  - [e1_cross_eval_geometric.png](../q6_triangle/results/E1/figures/e1_cross_eval_geometric.png)
- E2〜E6 スモーク検証図表:
  - [e2_convergence_geometric.png](../q6_triangle/results/E2/figures/e2_convergence_geometric.png), [e2_n_progression_geometric.png](../q6_triangle/results/E2/figures/e2_n_progression_geometric.png)
  - [e3_convergence_geometric.png](../q6_triangle/results/E3/figures/e3_convergence_geometric.png), [e3_grid_geometric.png](../q6_triangle/results/E3/figures/e3_grid_geometric.png)
  - [e4_pareto_geometric.png](../q6_triangle/results/E4/figures/e4_pareto_geometric.png), [e4_gallery_geometric.png](../q6_triangle/results/E4/figures/e4_gallery_geometric.png)
  - [e5a_train_test_geometric.png](../q6_triangle/results/E5/figures/e5a_train_test_geometric.png), [e5b_transfer_geometric.png](../q6_triangle/results/E5/figures/e5b_transfer_geometric.png)
  - [e6_convergence_geometric.png](../q6_triangle/results/E6/figures/e6_convergence_geometric.png), [e6_grid_geometric.png](../q6_triangle/results/E6/figures/e6_grid_geometric.png)
- E7 IEC HTML ギャラリー: [index.html](../q6_triangle/results/E7/session_astronaut/index.html)

---

## 5. Colab（NVIDIA L4 GPU）本番推奨設定と所要時間見積り

### スループット根拠
- CPU（64x64, $N=35$, 集団 40）で実測約 `980 evals/sec`（L1/L2/Edge-L1）。
- レビュー前の実装では NVIDIA L4（128², N=50, pop=80）で単一プロセス約 **870 evals/sec**、6 プロセス合計約 **2,600 evals/sec** と実測され、当初の 5,000〜15,000 evals/sec という推定は過大だった。レビュー第1回対応で固定長 GA をデバイス常駐テンソル化した。新実装の L4 目標は単一プロセス 5,000 evals/sec 以上だが、ローカル環境に CUDA がないため、最終値は Colab の `bench.py` で確認する。

### 推奨実験規模（合計 約 1.6〜2.2 時間 — L4 で 2〜3 時間以内に余裕をもって完走）
共通設定: `--device cuda --size 128 --seeds 0 1 2`（3 シード統計）

| 実験 | 推奨設定・スイープ規模 | 総実行本数 | 総評価個体数 | L4 予想時間 |
| :--- | :--- | ---: | ---: | ---: |
| **E1** (適合度比較) | 4 画像 (`astronaut`, `chelsea`, `coffee`, `geometric`) × 7 指標 (+任意 `lpips`), $N=50$, `pop=80`, `budget=40000` | 84〜96 本 | 3.36M〜3.84M | **15〜22 分** |
| **E2** (感度分析) | 2 画像 (`astronaut`, `geometric`) × 14 条件 (`pop` 4種 + `mut` 5種 + `N` 5種 `[10..200]`), `budget=32000`, `--metric lab` | 84 本 | 2.69M | **18〜25 分** |
| **E3** (交叉・貪欲法) | 3 画像 (`astronaut`, `chelsea`, `geometric`) × 5 手法, $N=50$, `pop=80`, `budget=40000`, `--metric lab` | 45 本 | 1.80M | **8〜12 分** |
| **E4** (可変長・NSGA-II) | 3 画像 × (6 $\lambda$ 値 + NSGA-II), `n_max=150`, `pop=80`, `budget=40000`, `--metric lab` | 63 本 | 2.52M | **18〜24 分** |
| **E5** (ノイズ・転移) | (a) 2 画像 × 3 ノイズ × 6 $N$ 値 (`budget=30000`) + (b) 2 画像 × 2 ペア × 4 実行 (`budget=32000`), `--metric l1` | 156 本 | 4.78M | **25〜35 分** |
| **E6** (任意: 勾配・メメティック) | 2 画像 × 4 手法 (`darwin`, `adam`, `baldwin`, `lamarck`), $N=50$, `budget=16000` | 24 本 | 0.38M | **10〜16 分** |
| **合計 (E1〜E6 + 作図)** | `README.md` 第 3 節のコマンド群を順次実行 | **456〜468 本** | **約 15.5M** | **約 95〜135 分 (1.6〜2.25 時間)** |

※ 本番実行前にローカルの小規模検証用 `results/` を別フォルダ（または `--out-dir results_colab`）へ切り替えるだけでクリーンに本番結果を格納できる。

---

## 6. 未解決事項・本番実験時の留意点

1. **CUDA 実機での最終一致テスト**: ローカル環境は macOS（CUDA 非搭載）のため、`tests/test_rasterizer.py::test_cpu_cuda_consistency` は自動スキップされている。Colab 上で実験開始前に一度 `pytest -v` を実行し、CUDA テストを含む全 41 件のパスを確認することを推奨する。
2. **深層知覚距離（`lpips` / `clip`）の利用**: ローカル環境はネットワーク接続なしのため未導入・自動スキップとしている。Colab で E1 に含める場合は `pip install lpips` 実行後に `--include-deep` フラグを付与する（`lpips` は VGG/SqueezeNet 特徴抽出を伴うため `budget=20000` 程度に抑えると時間枠内に収まりやすい）。
3. **純粋 SSIM 単独最適化の特性**: 小規模実験で確認された通り、`ssim` 単体では初期平坦キャンバス上で未整列な三角形のコントラスト増加が不利に働く場合がある。これ自体が E1 の考察ポイント（「なぜピクセル L1 やマルチスケール／エッジ重み L1 の方が安定して構造を捉えるか」）として非常に有用である。

---

## 7. レビュー第1回への対応

### 7.1 変更点

1. **固定長 GA のテンソル化**
   - `tri_ga/ga.py` に CPU/CUDA 共通のデバイス常駐テンソル経路を追加した。集団 `(P,N,10)`、誤差、適合度、自己適応 σ を世代間でデバイス上に保持し、トーナメント選択、エリート抽出、`none` / `uniform` / `spatial` 交叉、突然変異、置換をバッチ演算にした。
   - 世代ごとの `Individual` ループ、`pack_population`、NumPy↔PyTorch 往復を固定長経路から除いた。可変長 E4 と明示的な `tensor_ga=False` は従来経路を維持した。
   - `tri_ga/rasterizer.py` の層ループから `bool(v_t.any())` を除き、有効マスクをデバイス上で適用するよう変更した。`torch.compile` は使用していないため、compile 非対応環境向けフォールバックは不要である。
   - 評価予算、エリート保存、三角形行単位の一様交叉、半平面と境界補正を使う空間交叉、値域クランプ、形状固定を維持した。PyTorch RNG を使うため、同じ seed の個体列は従来経路と一致しない点を README に記載した。

2. **サンプル効率の選択肢**
   - `GAConfig` と CLI に `mut_mode=per_triangle|one_triangle`、`replacement=generational|plus` を追加した。
   - `one_triangle` は子ごとにパラメータ変異対象を厳密に 1 行選び、描画順移動は従来どおり独立した構造変異とした。
   - `plus` は評価済み親と新規評価した子の上位 μ を残し、親を再評価しない。E2 の mutation sweep に `one_triangle` と `plus_replacement` を追加した。

3. **並列実行**
   - `run_parallel.py` を追加した。image、seed、分離可能な条件を shard 化し、`spawn` worker が専用ディレクトリへ出力する。全 shard 成功後に CSV を結合して summary を再計算し、成果物衝突と論理キー重複を検査してから最終ディレクトリへ公開する。
   - E1〜E6・E8、`--workers K`、`--dry-run`、`--overwrite` に対応した。

4. **E8 ショーケース**
   - `run_exp.py` に E8 を追加した。標準 GA とラマルク型メメティック GA、`N={20,50,100}`、既定 300,000 評価を比較する。
   - 1k、10k、100k、最終の genotype / PNG、最終 genotype の 512² hard render、runs/history/snapshots/summary を保存する。
   - `plot_results.py` に進化途中グリッドと高解像度最終比較を追加した。

5. **本番実行とベンチ**
   - `bench.py` に device、解像度、N、pop、予算、交叉、変異、置換の引数を実装し、CUDA 計測前後を同期するようにした。`--compare-legacy` で同条件比較ができる。
   - `experiments/production.sh` を追加した。先頭に全予算をまとめ、既定 `WORKERS=8` で E1〜E6・E8 を `run_parallel.py` から実行し、最後に全図を生成する。既定予算は新テンソル経路の L4 合計スループットを前提に約 1.5〜2 時間を狙う値とし、すべて環境変数で変更できる。`SMOKE=1 DRY_RUN=1` も用意した。

### 7.2 ローカル CPU ベンチ結果

指定 venv の Python で次を実行した。

```bash
<repo>/.venv/bin/python bench.py \
  --device cpu --size 64 --n-triangles 30 --pop-size 32 --budget 320 --compare-legacy
```

結果:

| 経路 | 評価数 | 秒 | 評価/秒 |
|---|---:|---:|---:|
| 固定長テンソル GA | 320 | 0.2949 | **1,085.16** |
| 従来 `Individual` GA | 320 | 0.3172 | **1,008.81** |

この短い CPU 測定ではテンソル経路は従来経路の **1.08 倍**だった。主目的は CUDA 上で Python と転送のオーバーヘッドを除くことであり、L4 の 5,000 evals/sec 目標は未計測である。絶対速度はホスト負荷と初回キャッシュに依存するため、Colab では下記コマンドで再測定する。

### 7.3 テスト結果

```text
50 passed, 1 skipped in 2.28s
```

スキップ 1 件は CUDA 非搭載時の CPU/CUDA ラスタライザ一致テストである。新規テストではテンソル GA の3交叉、端数評価予算、値域・固定長、`one_triangle`、`plus`、従来経路、E2 の追加感度条件、並列 shard 計画と merge、E8 の通常/ラマルク snapshot・高解像度出力・作図を確認した。`experiments/production.sh` は `bash -n` と `SMOKE=1 DRY_RUN=1` も通過した。

### 7.4 Colab L4 実行コマンド

```bash
# 先に CUDA 一致テストと単一プロセス速度を確認
python -m pytest -q
python bench.py --device cuda --size 128 --n-triangles 50 --pop-size 80 \
  --budget 20000 --mut-mode one_triangle --replacement plus --compare-legacy

# 予算は環境変数で調整可能。既定は workers=8
WORKERS=8 RESULTS_DIR=results/production ./experiments/production.sh
```

### 7.5 未解決事項

- macOS のローカル環境には CUDA がないため、L4 の単一プロセス 5,000 evals/sec 達成、CPU/CUDA 出力一致、8 worker 時の合計速度と 24 GB VRAM 使用量は未確認である。
- メメティック GA はソフト描画と backward を含むため、通常 GA と同じ「候補評価数」でも実時間が長い。E8 を含む総所要時間は L4 の `bench.py` と最初の shard 群の実測を見て予算または `WORKERS` を調整する必要がある。
- 固定長テンソル経路は演算上の意味論を維持するが、乱数生成順が NumPy 実装と異なるため、同じ seed の genotype はビット一致しない。

---

## 8. レビュー第2回への対応

### 8.1 変更点

- ハードラスタライズを `torch.compile` 対象にした。コンパイル対象カーネルは引数として受け取る格子テンソルだけを使い、`lru_cache` の `_pixel_grid` を呼ばない。適合度も target 側の補助表現を eager で初期化後、別の compiled evaluator として実行する。失敗時は `RuntimeWarning` を一度だけ出し eager に戻る。
- `GAConfig` に compile 方針を追加し、固定長テンソル GA の初期・子評価を `pop_size` へパディングした。端数の複製候補は結果から捨て、実候補数だけを `EvaluationBudget` に加算する。
- `bench.py` は compile/warm-up と定常状態の実行を分け、`--check-equivalence` で eager/compiled の平均絶対差と `1e-3` 超過画素率を表示する。
- IEC は `--init-from` と `--init-mutation-strength` を追加した。候補 0 は読み込んだ genotype を保持し、残りは変異体にする。`history.json` へ各選択時の世代、番号、候補全体の L1 を追記する。
- `production.sh` は共有 `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR`、`COMPILE`、`TORCH_COMPILE_MODE` を設定する。

### 8.2 CPU 小規模確認と Colab コマンド

macOS CPU では `--compile auto` は eager を選ぶため、通常のテスト・IEC 種まき・小規模ベンチを数十秒以内で確認する。compile 一致テストは CPU 上での Inductor 起動コストを避けるため `RUN_COMPILE_TESTS=1` のときだけ実行する。L4 では次を実行し、平均絶対差 `< 1e-3` と閾値超過画素率 `< 0.5%` を受入条件とする。

```bash
python -m pytest -q
python bench.py --device cuda --size 128 --n-triangles 50 --pop-size 80 --budget 20000 \
  --compile on --compile-mode default --check-equivalence --compare-legacy
COMPILE=on TORCH_COMPILE_MODE=default WORKERS=8 RESULTS_DIR=results/production ./experiments/production.sh
```

### 8.3 未解決事項

ローカルには CUDA がないため、L4 上の Inductor 初回コンパイル時間、共有キャッシュの worker 間再利用率、`max-autotune-no-cudagraphs` の境界画素差は未測定である。`--check-equivalence` が受入条件を満たさないコンパイルモードは `default` または eager に戻す。
