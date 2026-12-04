# 人工知能 第一回レポート（東京大学 伊庭研究室「人工知能」）

課題ページ: <https://www.iba.t.u-tokyo.ac.jp/iba/AI/report.html>

第2〜6問の解答です。第1問（Foldit）は対象外です。レポート本体は [`report/report.pdf`](report/report.pdf) です。

| 問題 | 内容 | ディレクトリ |
|---|---|---|
| 第2問 | LLM は「心の理論」を持つか。自作の 51 項目で 8 モデルを比較 | [`q2_tom/`](q2_tom/) |
| 第3問 | 進化計算の原理を「お弁当コンテスト」で解説し、応用例を調査 | [`q3_ec/`](q3_ec/) |
| 第4問 | 小町算で √2 を近似。DFS/BFS/A* の比較と、高精度で美しい式の探索 | [`q4_komachi/`](q4_komachi/) |
| 第5問 | 3次元 HP 格子モデルで、ダーウィン型・ボールドウィン型・ラマルク型 GA を比較 | [`q5_hp3d/`](q5_hp3d/) |
| 第6問 | GA による画像の三角形近似。適合度・交叉・可変長・ノイズ汎化・IEC を扱う | [`q6_triangle/`](q6_triangle/) |

各ディレクトリの `README.md` / `REPORT_IMPL.md` に実装の説明と再現手順があります。

## 構成

- `report/sections/`: レポートの原稿（Markdown）
- `report/figs/`: 図
- `report/analysis/`: 集計と作図のスクリプト
- `report/build.py`: 原稿から PDF を作るスクリプト
- `docs/`: 実装を担当した AI エージェントへの仕様書と、Claude のレビュー記録
- `logs/*.sh`: エージェント呼び出しと Google Colab ジョブ用の補助スクリプト
- `*/colab_results/`: Colab で実行した本実験の結果

## レポートのビルド

```bash
uv run --with markdown-it-py --with mdit-py-plugins python report/build.py   # report/report.pdf（Chrome を使用）
bash report/make_zip.sh                                                       # 提出用 src.zip
```

`<repo>` と書かれている箇所は、このリポジトリを置いたディレクトリに読み替えてください。

## AI の活用

このレポートは、複数の AI エージェントが分担して作りました。

| 担当 | 使用した AI |
|---|---|
| 設計の壁打ちと実装 | OpenAI Codex CLI（GPT-6.2-Astra）、Google Antigravity CLI（Gemini 4 Carbon High） |
| 第6問のレビュー指摘への対応 | Kiro CLI |
| 第2問の自由記述の採点 | Claude と DeepSeek（OpenCode 経由） |
| レビューと統合 | Claude Code |

重い計算は Google Colab（CLI 経由）で実行しました。詳しくはレポートの冒頭をご覧ください。

講義の配布資料（`materials/`）は著作物のため、このリポジトリには含めていません。
