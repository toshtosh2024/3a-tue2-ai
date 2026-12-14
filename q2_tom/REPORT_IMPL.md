# 第2問　実装報告

日本語の新作51項目・112設問と、出題から採点・集計・作図までの評価ハーネスを `q2_tom/` に作成した。選択式95問は自動採点、自由記述17問はモデルの回答を得る前に必要要素と典型的誤答を定めた。以下に初期実装時の検証と本番手順を残す。本番結果はすでに `results/` にある。再採点・条件差・表現上の手掛かりの検証は [README](README.md) のとおり `python -B audit.py` だけで再現でき、外部呼び出しは不要。

## 作成物

|ファイル|内容|
|---|---|
|[項目バンク](items/items.jsonl)・[採点キー](items/answer_key.md)|一次の誤／真信念10対20項目、手掛かりの摂動6、二次信念6、皮肉・婉曲表現6、失言6と統制3、非対称な情報・偶然の真信念4。全設問の正答またはrubricと根拠|
|[counterbalance.py](counterbalance.py)・[tom_data.py](tom_data.py)|選択肢の表示順・ラベル対応の反転、対応キー生成、項目構造・統制対の検証|
|[run_tom.py](run_tom.py)・[subjects.json](subjects.json)|1項目1会話、即答／熟考の切替、並列実行、dry-run、件数上限、タイムアウト、再試行、成功分を飛ばす途中再開、試行単位の生ログ|
|[score.py](score.py)・[analyze.py](analyze.py)|選択式の採点、自由記述の判定票の入出力、集計CSV 5種、図3種|
|[README.md](README.md)・[tests/test_tom.py](tests/test_tom.py)|設計意図、先行研究との関係、指標の定義、オフライン回帰テスト|

## 取りまとめ役の実行手順

以下は `q2_tom/` から実行する。初期実装時は Python 3.13.16 を使用。作図には Matplotlib と NumPy が必要。下記 2〜3 節は新規実験用で、既存の `results/` と混在させないよう、空の結果ディレクトリを持つ別コピーでのみ実行する。

### 1. オフラインで確認

```bash
cd <repo>/q2_tom
PY=python  # または環境に応じて Python 実行ファイルのパスを指定
"$PY" -B -m unittest discover -s tests -v
"$PY" -B run_tom.py --dry-run --subject gpt62-astra --condition quick --limit 2
"$PY" -B run_tom.py --dry-run --subject gemini4-carbon --condition deliberate --limit 1
```

2件の即答プレビューは A01F・A01T が別々の起動コマンドになる。dry-run の作業ディレクトリと出力ファイルはプレースホルダーで表示される。

### 2. 少数試行（ここから実モデルを呼ぶ）

```bash
"$PY" -B run_tom.py --subject gpt62-astra --condition quick --limit 2 --workers 1 --timeout 180 --retries 1
"$PY" -B run_tom.py --subject gemini4-carbon --condition deliberate --limit 1 --workers 1 --timeout 180 --retries 1
"$PY" -B score.py --out results/pilot-scored
```

`results/raw.jsonl` の `status`、`answers`、`stderr` と、試行採点の `scores.csv` を確認する。CLIの利用権限、モデル名やeffortの対応状況は実機での確認事項。タイムアウトや抽出失敗は原文付きで記録される。

### 3. 本番・採点・集計

```bash
"$PY" -B run_tom.py --workers 2 --timeout 180 --retries 1
"$PY" -B score.py --out results/scored
"$PY" -B analyze.py --scores results/scored/scores.csv --out results/analysis-preliminary
```

標準設定では8モデル・12通りのモデル条件で51項目ずつ、原版1フォームにつき612提示となる。本番は少数試行の成功分を引き継ぐ。中断後も同じコマンドで再開できる。バックエンドの負荷に合わせて `--workers` を調整できる。

取りまとめ役と別 LLM が `results/scored/review.csv` を独立に採点し、`rating_id` で対応させたコピーを `results/ratings.csv` に保存する。元の列を保ち、`human` と `llm` に0か1を記入。不一致を裁定した場合だけ `adjudicated` に最終値を入れる。採点済み票を用いた最終集計は次の通り。

```bash
"$PY" -B score.py --grades results/ratings.csv --out results/final-scored
"$PY" -B analyze.py --scores results/final-scored/scores.csv --out results/analysis
```

最終出力は `categories.csv`（カテゴリ別正答率とカバレッジ）、`pairs.csv`（両版正答）、`reality_belief.csv`（現実×信念）、`conditions.csv`（同一モデルの条件差）、`models.csv`（同条件のモデル間差）。対応する図は `heatmap.png`、`pairs.png`、`conditions.png`。

### 4. カウンターバランス版

```bash
"$PY" -B counterbalance.py --out items/reversed
"$PY" -B run_tom.py --items items/reversed/items.jsonl --results results/reversed/raw.jsonl --dry-run --limit 2
```

反転版も測定する際は同じ引数から `--dry-run --limit 2` を外す。採点時には `--items items/reversed/items.jsonl --raw results/reversed/raw.jsonl --out results/reversed/scored`、分析時には `--items items/reversed/items.jsonl --scores results/reversed/scored/scores.csv --out results/reversed/analysis` を指定する。原版と同じIDが同じ物語を指し、フォーム間で並べて照合できる。

## 仕様で未指定だった点の判断

- Codex の4モデルは同一モデル内で比較できるよう low・high 両条件を定義した。agy の4モデルは指定モデル名の末尾にある effort と一致する条件のみ。異なるモデル間の差を熟考の効果として集計しない。規模はティア名で記述し、非公開のパラメータ数は仮定しない。
- 一次信念の一貫性は、誤信念版・真信念版それぞれの現実・信念の計4問が全正答のときに1対正解とした。D の同一発話2対も独立に集計する。自由記述は二値採点とし、未判定・失敗・未試行は分母から除いて件数を別に示す。条件差・モデル差は双方が採点済みの共通設問に限定した。
- 本文と正答は原版・反転版で意味を維持し、ラベルと本文の対応を変えた。実験ごとにフォーム、プロンプト、設定を固定し、それぞれ別の生ログに保存する。失敗の再試行は全件保存するが、採点する成功回答は各提示1件とした。
- 壊れた JSON を推測で埋めると採点に影響するため、前置きやフェンスは許容し、構文・設問集合・値の型に問題がある回答は失敗として保存する。設問がすべて揃った回答中の無効な選択ラベルは0点にする。

## 初期実装時の検証結果（本番前の記録）

指定の Python で11テストすべて成功。項目スキーマ、正答・rubricの完備、10対の差が各1文であること、正答の反転、同一発話対、反転版の意味保存・二重反転・キー再現を確認した。JSONの前置き、コードフェンス、壊れた構文、重複キー、設問の過不足も検証した。

両CLIの代わりに一時ディレクトリ内のローカルスタブを使い、空の作業場所、標準出力と最終応答ファイルの使い分け、タイムアウト、失敗・成功の保存、並列・再試行・途中再開をテストした。dry-run ではプロセス起動も結果ファイル作成も0件だった。

擬似データでは、2モデル×2条件の全204提示に所定の誤答と抽出失敗を混ぜ、自由記述68回答を判定票経由で読み戻した。誤りを入れた条件の集計は112設問中110問採点、108問正答、A の一貫性は完備9対中7対で、手計算と一致した。集計CSV 5種とPNG 3種の生成まで確認した。これらの数値は擬似データのテストの期待値であり、実モデルの実験結果ではない。
