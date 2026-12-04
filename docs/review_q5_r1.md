# 第5問 レビュー（Claude, 1 回目）と追加作業依頼

実装はよくできています（29 テスト合格、Colab でも合格、H1/H10 の誤植の発見と補正は良い仕事）。Colab で行った予備実験（300k 評価, 3 seed）の結果:

| 設定 | H1 平均/最良 | H8 平均/最良 | 300k 評価の所要秒 |
|---|---|---|---|
| darwin pop60 / pop200 | −25.7/−27, −26.7/−28 | −24.3/−26, −26.3/−27 | 約 30 |
| baldwin steps4 / 32 (eps 0) | −23.3/−25, −26.3/−27 | −23.0/−24, −25.7/−27 | 6〜7 |
| lamarck steps4 / 32 (eps 0) | −27.0/−28, −28.7/−29 | −26.7/−28, −27.3/−28 | 4〜7 |
| baldwin steps32 eps1e-3 | −28.0/−28 | −27.3/−28 | 14〜17 |
| lamarck steps32 eps1e-3 | −28.7/−30 | −28.3/−29 | 10〜17 |

→ 本番は population=100, steps=32, epsilon=1e-3, 評価回数予算 2M で行う予定。easy20 は全方式が即解けるので中間難度の例題が要る。

## 修正・追加依頼（q5_hp3d/ 内のみ変更）
1. **中間難度の例題の追加**: 文献で 3D 立方格子の標準ベンチとして使われる Unger & Moult 系の配列を追加（target=None。最適値は確信がなければハードコードしない）:
   - `UM36`: PPPHHPPHHPPPPPHHHHHHHPPHHPPPPHHPPHPP
   - `UM48`: PPHPPHHPPHHPPPPPHHHHHHHHHHPPPPPPHHPPHHPPHPPHHHHH（配布 GA_3d.py と同じ配列）
   - `UM64`: HHHHHHHHHHHHPHPHPPHHPPHHPPHPPHHPPHHPPHPPHHPPHHPPHPHPHHHHHHHHHHHH
   それぞれ長さをテストで確認。
2. **事後的な目標到達解析**: target が None または未到達でも比較できるよう、analyze.py で各配列について「全実験での最良 E = E*」を求め、閾値 E*, E*+1, E*+2（および課題指定値があればそれ）ごとに、`improvements` 履歴から**初到達までの評価回数・秒・世代**を求め、成功率と ECDF（横軸 評価回数と秒の 2 種）を描く。
3. **集計表**: 配列 × 方式 で 平均±標準偏差の最良 E, 最良値, 課題目標到達率, E* 到達率, 到達評価回数の中央値, 実行秒の中央値 を 1 枚の CSV/Markdown 表に（レポートにそのまま貼れる形。`summary_table.md`）。方式間の差の検定（配列ごとに Mann–Whitney U, あるいは全配列まとめて Wilcoxon 符号順位で順位比較）も出す（scipy 利用可）。
4. **3 つの比較軸の図**: 同一評価回数（横軸 evals）、同一世代（横軸 generation、ただし全方式が到達した世代数までで切る）、同一壁時計（横軸 seconds）の収束曲線を、代表配列（easy20, UM48, H1, H8 など引数で）について 1 図 3 パネルで。
5. **Baldwin 効果の図の改良**: Baldwin と Lamarck について「生得 E（局所探索前）」と「学習後 E」の集団平均・最良の世代推移を同じ図に（多 seed の中央値＋四分位帯）。Baldwin で生得 E が世代とともに改善するか（遺伝的同化）、学習後との差（＝学習による改善量）が縮むか、が読み取れるように差分のパネルも追加。
6. **高速化**: epsilon>0 のときの rank（H 重心からの二乗距離和）を Python/numpy から numba に移す（現在 3 倍遅い）。結果が変わらないことをテストで確認。
7. 実験スクリプト `experiments/production.sh` を作成（Colab 8 vCPU 用, `--workers 8`）:
   - 主実験: 配列 {easy20, UM36, UM48, UM64, H1..H10} × {darwin, baldwin, lamarck} × seed 0..9, `--max-evals 2000000 --population 100 --steps 32 --epsilon 0.001`
   - 学習予算: steps ∈ {1, 4, 16, 64} × {baldwin, lamarck} × {UM48, H1, H8} × seed 0..4, 1M 評価
   - 部分 Lamarck: writeback ∈ {0.1, 0.25, 0.5} × {UM48, H1, H8} × seed 0..4, 1M 評価
   - 出力はそれぞれ別の jsonl。最後に analyze を全部実行して `results/figures_*` に出力。
   - ローカルでは各 1 seed・2 万評価程度の縮小版（`--quick` 引数など）で全パイプラインが通ることだけ確認（数十秒以内。**本番規模をローカルで回さないこと**）。
8. README と REPORT_IMPL.md を更新（変更点、図の読み方）。
