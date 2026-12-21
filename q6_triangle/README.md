# 第6問：遺伝的アルゴリズム（GA）による画像の三角近似システム

本ディレクトリ（`q6_triangle/`）は、半透明三角形の重ね合わせによって対象画像を近似する進化的計算フレームワークの実装です。単純なピクセル二乗誤差だけでなく、**人間の視覚特性・感性・構造的な美しさ（少数の幾何プリミティブによる抽象化）** に適合する近似の獲得を目指し、知覚適合度関数・空間交叉・可変長染色体／多目的進化（NSGA-II）・微分可能ソフトラスタライズとのハイブリッド（メメティック進化）・対話型進化計算（IEC）を備えています。

---

## 本文の数値を再現する（2026 年 12 月の追試・再集計）

初期実装の小規模な動作確認と、提出用の実験は別物です。第6章で使ったデータは以下です。

- **E1〜E4**: `colab_results/results/production/E*/`。E4 は 1.5 万評価、seed 0、可変長 3〜150 枚。下記の「本番実験コマンド例」は規模の例であり、提出用の実績は本文の表 6-1 が基準です。
- **E5a・E5b、E6、E8**: `colab_results/e{5,6,8}_shards/*/` 内の完了済み CSV。各 `task.log` 冒頭に実行コマンドがあります。タイムアウトによる欠測をゼロや他の実験で埋めていません。E5a の 28 試行はノイズ条件ごとに同じ観測画像を共有します。E5b は B で再学習するため、未見画像でのテストではありません。
- **E5c（追加）**: `results/E5c/runs.csv`。CPU での 20 試行です。96×96 の中心サンプル 1,024 画素を学習に、残り 8,192 画素を評価に使います。学習点で平均化や平滑化をするとテスト画素が混ざるので、各 3×3 区画の中心をそのまま抽出しています。2 画像の各条件に 5 seed を対応させており、独立な 20 枚の評価ではありません。
- **E7**: `colab_results/iec_chelsea{,_low}/history.json`。VLM が選んだ既存の履歴です。人による評価ではありません。新規セッションの HTML は初期設定で L1 と枚数を隠します（表示する場合は `init --show-metrics`）。測定値は `state.json` に残ります。新規セッションでは参照画像を `target.npy` でも保存し、初回と 2 回目以降で読込精度が変わる問題を修正しました。過去の記録は変更していません。

以下は **`q6_triangle/` から** 実行してください。追試時の CPU 環境は Python 3.12、torch 2.8.0+cpu、NumPy 2.5.4、scikit-image 0.26.0、opencv-python-headless 5.1.0.95、pandas 2.2.3 です。乱数 seed を固定してもライブラリやハードウェアにより同点の個体の順序や浮動小数点の計算が変わることがあります。

```bash
# 環境を新規に用意する場合（CPU 版の例）
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy scikit-image opencv-python-headless pandas matplotlib pytest

# 保存済みのデータから表と図 6-2 を再生成（GPU 不要）
python ../report/analysis/q6_tables.py
python ../report/analysis/q6_noise.py

# E5c の全 20 試行を、同梱した CSV と別の場所に再実行
python holdout.py --out-dir results/recheck_E5c

# E5a の動作確認（本実験の 128²・4 万評価とは別）
python run_exp.py --exp E5a --device cpu --size 32 --budget 6000 --pop-size 20 \
  --e5-n-list 25 --seeds 300 --images geometric --metric l1 --mut-mode one_triangle \
  --replacement plus --compile off --e5-noises gaussian_0.2 --out-dir results/recheck_E5a

# 既定は CUDA とコンパイルのテストを環境に応じてスキップ
python -m pytest -q
# ローカルの C++ コンパイラと torch.compile が使用可能なら明示的に有効化
RUN_COMPILE_TESTS=1 python -m pytest -q -rs
```

追試環境ではコンパイル確認を有効にして **57 件合格・CUDA 専用 1 件スキップ**。新規テストでは、未観測画素を変えても学習結果が変わらないこと、再描画時の中心点の一致、IEC のエリートの評価値が世代を越えて変化しないことなどを確認しました。元の L4 GPU 実験の再実行はしていません。

---

## 1. ディレクトリ・モジュール構成

```text
q6_triangle/
├── tri_ga/
│   ├── __init__.py
│   ├── representation.py    # 個体表現 (N×10 実数遺伝子), パディング＋有効マスク変換, マルチスケール初期化
│   ├── rasterizer.py        # PyTorch GPU バッチラスタライザ (辺関数マスク, 2x2 SSAA, 微分可能ソフトラスタライズ)
│   ├── fitness.py           # プラガブル適合度関数群 (画素数×チャンネル数正規化) + 三角形数罰則 λ·N
│   ├── operators.py         # トーナメント選択, 交叉 (なし/一様/空間), 変異 (減衰・自己適応・構造変異・形状固定)
│   ├── ga.py                # 固定長のデバイス常駐テンソル GA／可変長の従来 GA（厳密な評価予算）
│   ├── nsga2.py             # 多目的進化 NSGA-II (近似誤差 vs 三角形数 N の Pareto フロント一括獲得)
│   ├── baseline_greedy.py   # サンプル (triangleGA2) 相当の 1 枚ずつ重ねる貪欲層別 GA ベースライン
│   └── memetic.py           # ソフトラスタライズ + Adam 勾配法・メメティック GA (ラマルク型 / ボールドウィン型)
├── iec.py                   # E7: 対話型進化計算 (IEC) CLI & HTML ギャラリー出力 / VLM 外部判定連携 I/F
├── run_exp.py               # E1〜E8 実験実行 CLI (E8: 大予算ショーケース＋途中画像＋512²再描画)
├── run_parallel.py          # image×seed×条件シャードを spawn 並列実行し結果を安全にマージ
├── bench.py                 # 固定長テンソル GA と従来 GA の評価/秒ベンチ
├── experiments/production.sh # Colab L4 用 E1〜E6・E8 本番スクリプト
├── plot_results.py          # E1〜E6・E8 の保存済み結果から図を再生成
├── tests/                   # pytest ユニット・統合テストスイート
│   ├── test_rasterizer.py
│   ├── test_fitness.py
│   ├── test_operators.py
│   ├── test_algorithms.py
│   ├── test_parallel.py
│   ├── test_review_r1.py
│   └── test_review_r2.py
├── README.md                # 本ドキュメント
└── REPORT_IMPL.md           # 実装記録・判断事項・小規模検証結果・Colab 本番見積り
```

---

## 2. 基本的な使い方

### 2.1 テストの実行
```bash
<repo>/.venv/bin/python -m pytest -v
```

### 2.2 ローカル CPU での小規模動作確認（64x64・1 分以内）
```bash
# E1（全適合度関数の比較＋交差評価）の小規模実行
<repo>/.venv/bin/python run_exp.py \
  --exp E1 --device cpu --size 64 --n-triangles 30 --pop-size 32 --budget 1280 \
  --seeds 0 --images astronaut geometric

# 保存された CSV/PNG から図表を生成
<repo>/.venv/bin/python plot_results.py --exp E1 --results-dir results
```

### 2.3 対話型進化計算（IEC: `iec.py`）の使い方
人間がブラウザ上で `index.html` を見ながら好みの個体番号を選んで進化させることも、外部 VLM スクリプトが `state.json` と候補 PNG を読んで非対話的にステップ実行することも可能です。

```bash
# 1) 初期世代（9 個体）の生成と HTML 出力
python iec.py init --session-dir results/E7/my_art --image astronaut --size 128 --pop-size 9 --n-triangles 40

# 2) 好みの個体番号（例: 2番と5番）を指定して次世代を生成（VLM 連携時は --selected-file choice.json も可）
python iec.py step --session-dir results/E7/my_art --selected 2,5

# またはターミナル対話ループで連続実行
python iec.py interactive --session-dir results/E7/live_session --image chelsea --size 128
```

---

## 3. Google Colab（NVIDIA L4 GPU）本番実験コマンド例

本番環境（CUDA GPU）では `--device cuda` を指定します。実験結果はすべて `results/<exp>/` 配下に CSV / JSON / PNG として保存され、後から `plot_results.py` で一括して論文・レポート用の高解像度図を生成できます。

```bash
# 必要に応じて深層知覚指標 (オプション) を導入する場合:
# pip install lpips open_clip_torch

# E1: 適合度関数の比較と全指標交差評価 (128x128, N=50, 3 seeds)
python run_exp.py --exp E1 --device cuda --size 128 --n-triangles 50 \
  --pop-size 80 --budget 40000 --seeds 0 1 2 \
  --images astronaut chelsea coffee geometric

# E2: パラメータ感度 (集団サイズ [20,50,100,200], 変異率/σ/自己適応, N=[10,25,50,100,200])
python run_exp.py --exp E2 --device cuda --size 128 --n-triangles 50 \
  --pop-size 80 --budget 32000 --seeds 0 1 2 \
  --images astronaut geometric --metric lab

# E3: 交叉の比較 (なし / 添字一様交叉 / 空間交叉 / 貪欲層別法 α=0.5 & α可変)
python run_exp.py --exp E3 --device cuda --size 128 --n-triangles 50 \
  --pop-size 80 --budget 40000 --seeds 0 1 2 \
  --images astronaut chelsea geometric --metric lab

# E4: 可変長染色体 (λ スイープ vs NSGA-II による誤差-三角形数 Pareto フロント獲得)
python run_exp.py --exp E4 --device cuda --size 128 --e4-n-max 150 \
  --pop-size 80 --budget 40000 --seeds 0 1 2 \
  --images astronaut geometric --metric lab

# E5: 汎化性能と正則化
#   (a) ガウスノイズ (σ=0.1, 0.2) / ごま塩ノイズからの学習とクリーン画像 Test 誤差曲線
#   (b) 画像 A の進化形状を固定して類似画像 B の色のみ再適合 vs 新規探索
python run_exp.py --exp E5 --device cuda --size 128 --n-triangles 50 \
  --pop-size 80 --budget 32000 --seeds 0 1 2 \
  --e5-n-list 5 10 20 40 80 150 \
  --images astronaut geometric --metric l1

# E6 (発展): 微分可能ソフトラスタライズ + Adam / ラマルク型・ボールドウィン型メメティック GA
python run_exp.py --exp E6 --device cuda --size 128 --n-triangles 50 \
  --pop-size 60 --budget 16000 --seeds 0 1 2 \
  --images astronaut geometric --metric l1

# E7 (発展): IEC セッション初期化・サンプル遷移出力
python run_exp.py --exp E7 --device cuda --size 128 --n-triangles 40 --images astronaut

# 全実験の図表を一括生成 (results/<exp>/figures/*.png)
python plot_results.py --exp all --results-dir results
```

---

## 4. 設計上の創意工夫（レポート執筆用詳細メモ）

- **メモリ効率に優れた GPU バッチ辺関数ラスタライザ (`tri_ga/rasterizer.py`)**
  - 個体数 $P$・最大三角形数 $N_{\max}$・解像度 $H \times W$ に対して $(P, N_{\max}, H, W)$ テンソルを一括確保すると GPU メモリが爆発する問題を避けるため、キャンバス $(P, H, W, 3)$ を保持して描画層 $t = 0, \dots, N_{\max}-1$ についてループし、各層で全個体の第 $t$ 三角形を同時に半平面辺関数 $E_{ij}(x,y) = \Delta x_{ij} y - \Delta y_{ij} x + (x_i y_j - x_j y_i)$ でマスク化して $\alpha$ 合成する設計とした。
  - ランダム変異や交叉で三角形の頂点順序が時計回り（CW）・反時計回り（CCW）のどちらになっても消失しないよう、符号付き面積 $2S = (x_2-x_1)(y_3-y_1)-(y_2-y_1)(x_3-x_1)$ の符号で辺関数を正規化し、縮退三角形（$|2S| \le 10^{-10}$）は安全にスキップする。
  - 可変長個体はゼロパディング＋ブール有効マスク `(P, N_max)` で表現し、バッチサイズが大きい場合も `chunk_size` 単位で自動分割するためピークメモリを抑える。さらにオプションで $2\times 2$ スーパーサンプリング（`--ssaa 2`）によるサブピクセル・アンチエイリアス描画に対応する。
  - 背景色は固定グレー（128）ではなく、**対象画像の平均 RGB 色**で初期化する（第 0 層から大域的な色調バイアスを除去し、三角形リソースを構造表現に集中させる工夫）。

- **人間の知覚・構造美に寄り添う正規化済みプラガブル適合度群 (`tri_ga/fitness.py`)**
  - RGB 誤差は画素・チャンネル平均、色差は $\Delta E/100$ の画素平均を用いる。単位は指標間で異なるため、枚数罰則の係数は指標別に調整する。
  - **L2 / L1**: 二乗誤差（外れ値に敏感だが平滑化しやすい）と絶対値誤差（エッジの不連続性を保ちやすい中央値推定に対応）の対比が可能。
  - **CIELAB $\Delta E$ (`lab`)**: sRGB 非線形ガンマ解除 $\to$ CIE XYZ (D65) $\to$ CIELAB 変換を純 PyTorch（GPU・自動微分対応）で実装。RGB ユークリッド距離では捉えられない人間の知覚的等色差（肌や顔の微妙な色相・明度変化）を正確に評価する。
  - **Sobel エッジ重み付き L1 (`edge_l1`)**: 目標画像の輝度勾配強度 $M(x,y)$ から平均 1 に正規化した重みマップ $\tilde{w}(x,y) = (1 + 4 M_{\text{norm}}) / \overline{w}$ を事前計算し、輪郭・目鼻立ちなどの構造境界に三角形を優先配置させる。
  - **桁落ちフリー SSIM (`ssim`)**: $1 - \text{SSIM}$ の分子を $(\mu_X - \mu_Y)^2(\sigma_X^2 + \sigma_Y^2 + C_2) + (2\mu_X\mu_Y + C_1)\text{Var}_G(X - Y)$ と代数変形して実装したことで、float32 でも自己距離 `err(I, I) == 0.0` を厳密に満たしつつ局所輝度・コントラスト・構造相関を同時に評価できる。
  - **マルチスケール L1 (`ms_l1`)**: ガウシアンピラミッド（4 階層）の各解像度で L1 誤差を平均することで、探索初期の大まかな色面配置から終盤の細部整合まで滑らかな適応度地形を提供する。
  - **スペクトル残差顕著性重み付き L1 (`saliency_l1`)**: Hou & Zhang (2007) の 2 次元 FFT 対数振幅スペクトル残差法により、外部学習済みモデル無しで視覚的注目領域（顕著性マップ）を自動抽出し重み付けする。

- **画面構造と描画順序を壊さない「空間交叉（Spatial Crossover）」 (`tri_ga/operators.py`)**
  - 従来の添字ベース交叉では、親 A と親 B で同じ添字 $t$ の三角形が全く異なる画面位置を受け持っているため、交叉によって特定領域の重複や空白（遺伝子座の役割不一致：Competing Conventions 問題）が生じやすい。
  - そこで画像空間 $[0, 1]^2$ をランダムな直線 $(p - p_0)\cdot \mathbf{n} = 0$ で 2 分割し、三角形の重心が正側にあるものは親 A から、負側にあるものは親 B から継承し、**元の正規化描画順位 $t/N$ でソートしてマージする空間交叉**を実装した。
  - さらに固定長 $N$ モードでは、個数の過不足が生じた際に「分割直線からの距離 $|(c - p_0)\cdot\mathbf{n}|$ が最も小さい境界近傍の三角形」から優先的に間引き／補充する境界調整ヒューリスティックを導入し、画面内部の局所構造を一切壊さず正確に $N$ 枚を維持する。

- **マルチスケール初期化と構造・パラメータ協調変異 (`tri_ga/representation.py`, `tri_ga/operators.py`)**
  - 3 頂点を独立一様乱数 $[0, 1]^2$ で選ぶと巨大な三角形ばかりが生成され細部表現が遅れる問題に対し、重心＋スケール半径 $r$（背面層ほど大きく、前面層ほど小さい範囲）から頂点を生成する**マルチスケール初期化**を採用した。
  - 変異オペレータには、(1) コサイン減衰または個体ごとの対数正規**自己適応 $\sigma$**、(2) 頂点個別摂動と三角形全体の平行移動（形状を保ったままエッジに位置合わせする剛体シフト）の混合、(3) 局所解脱出用の裾の重いジャンプ摂動（15% 確率で $2.5\sigma$）、(4) 描画順（z-order）入れ替えおよび三角形追加・削除の構造変異を組み込んだ。

- **評価回数予算の厳密統一と貪欲層別ベースラインとの公平比較 (`tri_ga/ga.py`, `tri_ga/baseline_greedy.py`)**
  - 集団サイズ $P$ やアルゴリズム（標準 GA、貪欲層別法、NSGA-II、Adam、メメティック GA）が異なっても公平に比較できるよう、世代数ではなく**評価した個体数（`EvaluationBudget`）**で探索予算を厳密に打ち切る。
  - サンプルコード（`triangleGA2.ipynb`）の「1 枚ずつ貪欲に重ねる層別 GA（$\alpha=0.5$ 固定版および $\alpha$ 可変版）」も同じバッチラスタライザ上で再実装し、背面を後から修正できない貪欲法と全体同時最適化 GA の特性差を定量比較できるようにした。

- **可変長表現による「美しさと正確さのトレードオフ」の解明と正則化効果 (`tri_ga/nsga2.py`, E4, E5)**
  - 単目的ペナルティ $\text{err} + \lambda N$ の $\lambda$ スイープに加え、重複個体ペナルティ付き混雑度距離と外部アーカイブを備えた **NSGA-II** を実装し、1 回の探索で $N_{\min} \sim N_{\max}$ の範囲で非支配解を探索する。すべての枚数で解が得られる保証はない。
  - E5(a) ではノイズ画像からの進化をクリーン画像で検証することで、少ない三角形の制約がノイズ除去に役立つかを調べる。未処理入力と中央値フィルタを比較対象にした結果は本文の図 6-2 を参照。
  - E5(b) では画像 A で獲得した三角形の頂点座標を完全凍結（`freeze_shapes=True`）し、色・透過度 $(r,g,b,\alpha)$ のみ $4N$ 次元で類似画像 B に再適合させる転移実験を実装した。

- **微分可能ソフトラスタライズとボールドウィン／ラマルク型メメティック進化 (`tri_ga/memetic.py`, E6)**
  - 各辺への符号付きユークリッド垂直距離 $d_{ab}(x,y) = (s \cdot E_{ab}) / \|V_b - V_a\|$ を温度付きシグモイド $\sigma(d_{ab}/\tau)$ で緩和したソフトラスタライザを実装（辺長で正規化しているため、極小三角形でもエッジのぼけ幅がピクセル単位で一定になる工夫）。
  - 第5問とも接続する進化的学習の枠組みとして、純粋な Adam 勾配法（大域的な構造配置や描画順変更が苦手）と GA（大域探索は得意だが微調整が遅い）を融合し、局所勾配改善を遺伝子に書き戻す**ラマルク型 GA** と、適応度評価のみに反映させ遺伝子は書き戻さない**ボールドウィン型 GA** を同一予算で比較可能にした。

---

## 5. レビュー第1回で追加した実行経路

### 5.1 固定長テンソル GA

`variable_length=False` かつ CPU/CUDA の場合、`run_ga` は集団を `(P, N, 10)`、誤差、適合度、自己適応 σ の PyTorch テンソルとしてデバイス上に保持します。トーナメント選択、エリート抽出、`none` / `uniform` / `spatial` 交叉、突然変異、置換を集団単位のテンソル演算で行い、世代ごとの `pack_population` と NumPy↔PyTorch 往復を行いません。可変長 E4 と `tensor_ga=False` は従来の `Individual` 実装を使います。

両経路で次の意味論を維持します。

- 評価予算は新しく評価した候補数で数え、端数世代でも `max_evals` を超えません。
- `generational` は上位 `elite_count` を保存し、残りを子で置換します。`plus` は評価済み親と子を合わせた `(μ+λ)` から適合度上位 `μ` を残します。親の再評価は予算に含めません。
- `uniform` は三角形行単位、`spatial` はランダム直線の半平面、境界距離による枚数補正、正規化描画順の復元を使います。
- `per_triangle` は各行を `mut_rate` で選び、最低 1 行を変異します。`one_triangle` は 1 子につきパラメータ行を厳密に 1 行だけ選びます。描画順の移動はどちらでも独立した構造変異です。
- 座標・RGB は `[0,1]`、α は `[alpha_min,alpha_max]` にクランプします。エリートは再評価しません。

乱数生成器が従来経路の NumPy からテンソル経路の PyTorch に変わるため、同じ seed でも世代ごとの個体列は一致しません。演算の意味論、制約、予算は一致します。ラスタライザは可変長マスクを層ごとにテンソル乗算し、層ループ内で `.item()` や `bool(tensor.any())` による CUDA ホスト同期を行いません。

```bash
# 数秒の CPU 比較。CUDA 本番値は Colab L4 で測る
<repo>/.venv/bin/python bench.py \
  --device cpu --size 64 --n-triangles 30 --pop-size 32 --budget 320 --compare-legacy

# L4 の受入ベンチ（目標: tensor で 5,000 evals/sec 以上）
python bench.py --device cuda --size 128 --n-triangles 50 --pop-size 80 \
  --budget 20000 --mut-mode one_triangle --replacement plus --compare-legacy
```

### 5.2 新しい GA オプションと E2

全固定長 GA 実験で次を指定できます。既定値は従来互換の `per_triangle` / `generational` です。E2 の mutation sweep には `one_triangle` と `plus_replacement` 条件も含まれます。

```bash
python run_exp.py --exp E2 --device cuda --mut-mode one_triangle --replacement plus ...
```

### 5.3 並列ランナー

`run_parallel.py` は image、seed、CLI で分離可能な条件を shard に分け、`spawn` した worker から shard 専用出力先へ `run_exp.py` を実行します。全 shard 成功後にだけ CSV を連結し、summary を再集計し、PNG/JSON を `results/<exp>/` へ公開します。同名成果物の内容が違う場合や論理キーが重複する場合は失敗します。既存結果は既定で上書きせず、意図した再実行だけ `--overwrite` を指定します。

```bash
python run_parallel.py --exp E1 --workers 8 --device cuda --out-dir results/production \
  --size 128 --pop-size 80 --budget 120000 --seeds 0 1 2 \
  --images astronaut chelsea coffee geometric
```

### 5.4 E8 ショーケース

E8 は `standard_ga` とラマルク型 `lamarck_ga` を同じ候補評価予算で比較します。既定は 3 画像以上を CLI から指定し、`N={20,50,100}`、1 実行 300,000 評価です。1k、10k、100k、最終の genotype と PNG、最終 genotype の 512² hard render を保存します。バッチ境界やメメティック局所探索により、snapshot の `actual_evals` は要求値を初めて超えた評価数になる場合があります。

```bash
python run_parallel.py --exp E8 --workers 8 --device cuda --out-dir results/production \
  --size 128 --pop-size 80 --images astronaut chelsea coffee geometric --seeds 0 1 2 \
  --e8-budget 300000 --e8-n-list 20 50 100 \
  --e8-methods standard_ga lamarck_ga --mut-mode one_triangle --replacement plus

python plot_results.py --exp E8 --results-dir results/production
```

### 5.5 Colab L4 本番

`experiments/production.sh` の先頭に E1〜E6・E8 の予算と `WORKERS` をまとめています。既定は 12 vCPU / NVIDIA L4 を想定した `WORKERS=8` です。取りまとめ役は最初に `bench.py` を実測し、環境変数で予算または worker 数を調整できます。スクリプトは E1〜E6・E8 の完了後に全図を生成します。

```bash
# 構文と展開だけ確認
SMOKE=1 DRY_RUN=1 ./experiments/production.sh

# Colab L4 本番
WORKERS=8 RESULTS_DIR=results/production ./experiments/production.sh
```

---

## 6. レビュー第2回への対応

- `--compile {auto,on,off}` を `run_exp.py`、`run_parallel.py`、`bench.py`、`iec.py` に追加した。`auto` は CUDA のみ有効化する。`--compile-mode {default,reduce-overhead,max-autotune-no-cudagraphs}` で Inductor の最適化モードを選べる（既定 `default`）。ハード描画は格子を呼び出し側で作り、キャッシュ関数を呼ばないカーネルだけをコンパイルする。適合度も target 固有のキャッシュを事前構築してから別カーネルとしてコンパイルする。失敗時は警告を出して eager に戻る。
- 固定長テンソル GA は初期集団・端数世代を `pop_size` に複製パディングして同一バッチ形状で評価する。評価予算には実在する候補だけを計上する。
- `bench.py --check-equivalence` は eager と compiled の平均絶対差、および RGB 最大差が `1e-3` を超える画素割合を出力する。ベンチ結果は初回の compile/warm-up 時間と、次回の定常状態評価/秒を分けて表示する。
- `iec.py init --init-from GENOTYPE.json --init-mutation-strength 0.05` は保存済み GA 個体を候補 0 とし、その変異体で初期ギャラリーを構成する。選択履歴（世代、選択番号、候補全体の L1 誤差）は `history.json` に追記する。
- `experiments/production.sh` は `TORCHINDUCTOR_CACHE_DIR` と `TRITON_CACHE_DIR` をワークスペース内の共有キャッシュに設定し、spawn worker が生成物を再利用できるようにする。

CPU の小規模確認:

```bash
<repo>/.venv/bin/python -m pytest -q
<repo>/.venv/bin/python bench.py --device cpu --size 32 \
  --n-triangles 6 --pop-size 8 --budget 32 --compile off --check-equivalence
```

Colab L4 では、まず eager との一致と compile 時間を確認してから本番を実行する。

```bash
python bench.py --device cuda --size 128 --n-triangles 50 --pop-size 80 --budget 20000 \
  --compile on --compile-mode default --check-equivalence --compare-legacy
COMPILE=on TORCH_COMPILE_MODE=default WORKERS=8 RESULTS_DIR=results/production ./experiments/production.sh
```

未解決事項は、CUDA 実機で `max-autotune-no-cudagraphs` を選んだときの厳密な境界画素差と、8 worker が共有キャッシュを同時生成する最初の実行時間である。前者は上記の `--check-equivalence` で平均差 `< 1e-3`・閾値超過画素率 `< 0.5%` を確認して採用する。

---

## 7. Colab L4 本実験結果サマリ（`colab_results/`）

保存済みの Colab（NVIDIA L4）本実験データは `colab_results/` に収録されており、以下のコマンドでレポート第6章の全集計表を再現できます。

```bash
<repo>/.venv/bin/python <repo>/report/analysis/q6_tables.py
<repo>/.venv/bin/python <repo>/report/analysis/q6_figs.py --no-plots
```

- **高速化と等価性**: `torch.compile` 融合によりハード描画＋適合度評価は eager との平均絶対差 $7.8\times 10^{-9}$（差 $>10^{-3}$ の画素率 $7.6\times 10^{-7}$）で実質一致し、L4 単一プロセスで約 **19,000 評価/秒**（9.1倍高速化）、8プロセス並列で合計約 **26,000 評価/秒**を達成。
- **E1（7種の適合度と交差評価、6万評価）**: 各指標は自己評価軸で最良（対角 1.00）となるが、全7指標での平均順位は **顕著性重み付き L1（平均順位 1.9）** が最良で、次いで L1（2.4）、L2（3.7）となった。CIELAB $\Delta E$ は色調が自然だが輪郭がやや甘く、SSIM 単独（平均順位 6.1, PSNR 15.6 dB）は局所明暗相関のみが合って色ズレが生じた。
- **E2（パラメータ感度、4万評価）**: 同一評価予算下では小集団（`pop=20`: $\Delta E=0.079$ vs `pop=200`: $0.118$）・三角形 50 枚付近（$0.095$）・中程度の摂動＋コサイン減衰（$\sigma=0.10$: $0.095$）が最良。
- **E3（交叉と層別貪欲法、6万評価）**: **空間交叉**（平均 $\Delta E=0.082$, L1 $=0.059$, PSNR $20.9\text{ dB}$）が添字一様交叉（$\Delta E=0.084$, L1 $=0.064$）、交叉なし（$\Delta E=0.106$）、配布サンプル型の層別貪欲法（$\Delta E=0.112\sim 0.120$）を上回った。
- **E4（可変長と罰則 $\lambda$、1.5万評価）**: $\lambda$ の増加で枚数を単調に削減でき、`geometric` では $\lambda=5\times 10^{-4}$ で 55 枚→27 枚に半減させても誤差を維持（$0.140\to 0.139$）。
- **E5（ノイズ正則化と転移、4万評価）**: (a) 三角形表現の平滑化作用により全条件でテスト誤差（対クリーン画像）が訓練誤差（対ノイズ画像）を下回り、塩胡椒ノイズの `geometric` では 50 枚（$0.030$）から 100 枚（$0.042$）で悪化した。(b) 色相回転画像への転移では形状凍結・色再学習（$0.065$）が一からの進化（$0.072$）を上回り、平行移動を伴う場合は全体ウォームスタート再進化（$0.062$）が最も頑健だった。
- **E6・E8（メメティック GA と長時間実行 25万評価）**: 評価回数あたりではソフト描画＋Adam 勾配を書き戻す**ラマルク型 GA** が最小誤差（E6 `astronaut` で $0.063$ vs 標準 GA $0.093$）を達成したが、ソフト描画の勾配計算はコンパイル融合できないため実時間では標準 GA が **約23〜25倍高速**だった。E8（25万評価、標準 GA）では `astronaut` L1 $=0.0479$（100枚）、`chelsea` L1 $=0.0445$（100枚）、`geometric` L1 $=0.0144$（50枚、27.9 dB）に到達し、相対座標表現による $512\times 512$ 高解像度再描画も確認した。
- **IEC（対話型進化計算、5世代）**: E8 の `chelsea` 解（L1 $=0.0519$）を種に視覚的特徴（目鼻の明瞭さ・破片の少なさ）で選択を進めると、L1 誤差は $0.055\sim 0.069$ へ微増し、「人間（VLM）にとってのらしさ・美しさ」と「ピクセル誤差最小」が一致しないことが実証された。

### コードレビューでの追加修正事項
- `tri_ga/memetic.py`: ボールドウィン型 GA で $(\mu+\lambda)$ 置換（`--replacement plus`）を用いた際、未書き戻しの同一エリート遺伝子に局所学習が重複適用されて評価予算を消費する問題を修正（未学習遺伝子のみを局所学習対象とし、`best_geno_err` と `best_plastic_err` の双方を記録）。
- `run_exp.py` (`run_e2`): `--mut-mode one_triangle --replacement plus` 指定時にも多枚数変異率スイープとモード比較条件が重複しないよう分離。
- `iec.py` (`iec_init`): `--init-from` 指定時に `--mut-rate 0.05` などの低い変異率が `0.15` にクランプされないよう修正。
