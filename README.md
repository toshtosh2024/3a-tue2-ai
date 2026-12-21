# 人工知能 第一回レポート（東京大学 伊庭研究室「人工知能」）

課題ページ: <https://www.iba.t.u-tokyo.ac.jp/iba/AI/report.html>

第2〜6問の実装・実験結果・レポート原稿一式です。第1問（Foldit）は長時間の実プレイと順位達成が必須のため対象外です。完成版のレポート本体は [`report/report.pdf`](report/report.pdf) です。

## 各問の概要と主な結果サマリ

| 問題 | 難易度 | テーマ・アプローチ | 主な実験結果 | ディレクトリ |
|---|---|---|---|---|
| **第2問** | ★ | **LLM は「心の理論」を持つか**<br>1文差の誤信念／真信念ミニマルペア等、日本語の新作 51 項目・112 設問（選択 95・自由記述 17）で 8 モデル・12 条件を即答／熟考比較 | 上位モデル・熟考条件は **97〜100%** に到達。小型モデルの即答では正答率 90〜94%・一次信念対の一貫性 5〜6/10 に低下し、人間とは逆に**真信念版で誤信念を帰属させる誤り**（11件 vs 3件）に偏った。自由記述の盲検2評定者一致率は 95.2%（$\kappa=0.68$） | [`q2_tom/`](q2_tom/) |
| **第3問** | ★ | **進化計算の原理と応用**<br>(1)「お弁当コンテスト」6個体ミニGAによる手計算可能な解説・比較実験<br>(6) 除外リスト外の5分野の応用・実用例調査 | 2峰性の味付け地形＋離散献立（100点満点、評価予算66回）で、山登り法（局所解 90.0点停滞）・変異なしGA（91.6点頭打ち）に対し、本実験GAは第1世代の交叉で谷を越え（91.6点）、突然変異による新食材獲得を経て第12世代で **99.9点** に到達 | [`q3_ec/`](q3_ec/) |
| **第4問** | ★★ | **小町算で $\sqrt{2}$ を近似**<br>(1) RPN状態空間での DFS/BFS/A\*/IDA\*/Greedy/WA\* と4種ヒューリスティックの比較（660条件）<br>(2) 区間・部分集合DP＋Pell近似照合と自由順比較 | 許容的 **A\*・h2** は BFS と同じ最小演算解を **1〜2桁少ない展開数**（$\varepsilon=10^{-3}, N=9$ で 1,305 vs 159,932）で発見。DP＋Pell照合により**固定順 $N=9$ で 9桁一致**（`19601/13860`、複雑さ11、課題例6桁を+3桁更新）、**自由順 $N=8$ でも 9桁一致**（複雑さ7）を達成（全解 `Fraction` 検算済み） | [`q4_komachi/`](q4_komachi/) |
| **第5問** | ★★★ | **3次元 HP 格子モデルの3種 GA**<br>絶対6方向表現と pull move 等の局所探索を用い、**同一エネルギー評価回数予算**でダーウィン型・ボールドウィン型・ラマルク型（＋部分ラマルク型）を14配列・計585試行で比較 | 48残基以上の全12配列で平均最良 $E$ は **ラマルク型 < ボールドウィン型 < ダーウィン型**（Holm補正 Mann–Whitney 検定でほぼ全対 $p<0.05$）。ラマルク型は H1・H5・H7・H10 の4配列で既知最小 $E$ に到達し、実時間でも約5倍高速。約40世代・学習コスト無しの条件下では遺伝的同化は未生起 | [`q5_hp3d/`](q5_hp3d/) |
| **第6問** | ★★★ | **GA による画像の三角形近似**<br>PyTorch バッチ描画（`torch.compile` 融合）・7種知覚適合度・空間交叉・可変長／NSGA-II・ノイズ正則化／転移・ソフト描画メメティックGA・対話型進化計算（IEC） | `torch.compile` で L4 単一プロセス約 19,000 評価/秒（9.1倍高速化）。交差評価では**顕著性重み付き L1** が平均順位 1.9 で最良、**空間交叉**が一様交叉・層別貪欲法を上回った。評価数あたりはラマルク型が最小誤差だが実時間は標準GAが約25倍高速。IECでは視覚的特徴の選択により L1 誤差が微増し知覚美と画素誤差の乖離を確認 | [`q6_triangle/`](q6_triangle/) |

各ディレクトリの `README.md` および `REPORT_IMPL.md` に設計の詳細・再現コマンド・結果サマリがあります。

## 環境構築

Python 3.11 以上（3.12 / 3.13 動作確認済み）を推奨します。`uv` または標準の `venv` + `pip` で全問共通の仮想環境 `.venv` を構築できます。

```bash
# uv を使う場合（推奨）
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 標準の venv + pip を使う場合
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

> `<repo>` と書かれている箇所は、このリポジトリのルートディレクトリに読み替えてください。

## 各問のテスト・動作確認・集計再現コマンド

すべての単体テスト（計 131 件）と小規模動作確認・保存済み本実験データからの集計再現は CPU のみで数分以内に実行できます。

```bash
# 第2問: オフライン単体テスト (11件) + 保存済み回答・盲検評定からの採点・集計再現
(cd q2_tom && ../.venv/bin/python -B -m unittest discover -s tests -v)
.venv/bin/python -B report/analysis/q2_tables.py --no-plots

# 第3問: お弁当コンテスト ミニGA の全世代数値計算・アサーション検算
.venv/bin/python q3_ec/bento_ga.py --no-plots

# 第4問: 単体テスト (28件: 課題例検算・1..7=100の118解照合・探索・DP) + 本実験表の出力
(cd q4_komachi && ../.venv/bin/python -B -m pytest -q -p no:cacheprovider)
.venv/bin/python -B q4_komachi/experiment.py examples
.venv/bin/python -B report/analysis/q4_figs.py --no-plots

# 第5問: 単体テスト (35件) + 縮小パイプライン (--quick) + 本実験585試行の集計出力
(cd q5_hp3d && ../.venv/bin/python -m pytest -q)
(cd q5_hp3d && PYTHON="$PWD/../.venv/bin/python" bash experiments/production.sh --quick)
.venv/bin/python report/analysis/q5_figs.py --no-plots

# 第6問: 単体テスト (57件) + CPU スループットベンチ + 本実験集計表の出力
(cd q6_triangle && ../.venv/bin/python -m pytest -q)
(cd q6_triangle && ../.venv/bin/python bench.py --device cpu --size 64 --n-triangles 30 --pop-size 32 --budget 320 --compile off --compare-legacy)
.venv/bin/python report/analysis/q6_tables.py
```

※ 日本語フォント（macOS の `Hiragino Sans`、Linux の `Noto Sans CJK JP` / `IPAexGothic` 等）が導入された環境では、`--no-plots` を外すことで図（PNG/SVG）も文字化けなく再生成できます。第2問の実モデル API 呼び出し（`codex` / `agy` CLI）および第4〜6問の大規模 Colab（8 vCPU / NVIDIA L4 GPU）本番ジョブの手順は各問の `README.md` を参照してください。

## リポジトリ構成

- `q2_tom/`, `q3_ec/`, `q4_komachi/`, `q5_hp3d/`, `q6_triangle/`: 第2〜6問のソースコード・テスト・実験結果（`colab_results/` / `results/`）
- `report/sections/`: レポートの原稿（Markdown）
- `report/figs/`: レポート掲載図
- `report/analysis/`: 本実験結果からレポートの表と図を生成する集計・作図スクリプト
- `report/build.py`: 原稿から HTML / PDF を生成するスクリプト（Chrome / Chromium を自動検出）
- `report/make_zip.sh`: 提出用 `report/src.zip` を作成するスクリプト（macOS / Linux 両対応）
- `docs/`: 実装を担当した AI エージェントへの仕様書とレビュー記録
- `logs/*.sh`: エージェント呼び出しと Google Colab ジョブ用の補助スクリプト
- `pyproject.toml`, `requirements.txt`: Python 依存パッケージ定義

## レポートと提出用アーカイブのビルド

```bash
# HTML と PDF のビルド（macOS / Linux の Chrome・Chromium を自動検出、CHROME 環境変数や --chrome でも指定可）
.venv/bin/python report/build.py

# Chrome が無い環境で HTML のみ生成する場合
.venv/bin/python report/build.py --html-only

# 提出用ソース一式 report/src.zip の作成
bash report/make_zip.sh
```

## AI の活用

このレポートは、複数の AI エージェントが分担して作成しました。

| 担当 | 使用した AI |
|---|---|
| 設計の壁打ちと実装 | OpenAI Codex CLI（GPT-6.2-Astra）、Google Antigravity CLI（Gemini 4 Carbon High） |
| 第6問のレビュー指摘への対応 | Kiro CLI |
| 第2問の自由記述の採点 | Claude と DeepSeek（OpenCode 経由） |
| レビューと統合 | Claude Code、Google Antigravity CLI（Gemini 4 Carbon High） |

重い計算は Google Colab（CLI 経由）で実行しました。詳しくはレポートの冒頭（[`report/sections/00_title.md`](report/sections/00_title.md)）をご覧ください。

講義の配布資料（`materials/`）は著作物のため、このリポジトリには含めていません。
