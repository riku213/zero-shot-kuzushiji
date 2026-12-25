# 新分割事前調査の実行準備

## [26/12/25] 学習・評価なしの文書・頻度・異体字調査

リポジトリルートで PowerShell を使用する。既存の M3.6 GZSL 設定を読み込み、同設定のデータ・IDS・median codebook と描画メタデータを利用する。モデルの学習・評価やチェックポイントの読み込みは行わない。画像そのものは変更せず、既存パイプラインで IDS と eligible leaves が解決された画像のみを集計するため、元データセット全体の統計とは限らない。

文書直下の座標 CSV の列と未対応ファイルの有無だけを調べる。書誌情報はデータセット内の他の場所を網羅検索せず、追加ファイルや未対応の列がある文書は「未確認」とする。[CODH の文書一覧](https://codh.rois.ac.jp/char-shape/book/)から書誌を手動確認できる場合がある。

漢字は Unicode CJK 統合漢字・互換漢字のブロックで判定し、〇、かな、記号は非漢字とする。頻度の同率はコードポイント昇順で解決する。かな・記号をすべて既知に含め、残りの漢字を高頻度順に既知、低頻度側を交互に未知・検証とする。既知クラス数の目標 3,459 とその 8 割・9 割は、かな・記号を含む全既知クラス数である。既知 test_seen はクラス単位で 10% を切り捨て、2 枚以上の場合は最低 1 枚、学習側にも最低 1 枚残す。スロット関連の割合は画像数で重み付けする。旧分割は除外前のデータと設定の seed 42 で再現し、指示書の固定参考値と漢字のみの再現値を併記する。

常用漢字表は[文化庁の原典](https://www.bunka.go.jp/seisaku/bunkashingikai/kokugo/kokugo/kokugo_45/pdf/jouyoukanjihyou_h22.pdf)を基にした、[mimneko/kanji-data](https://github.com/mimneko/kanji-data) の CC0-1.0 機械可読整理版を固定コミットから取得する。角括弧付きの許容字体 5 字は、この整理版にはテキスト化されていない。[Unihan 18.0.0](https://www.unicode.org/Public/18.0.0/ucd/Unihan.zip) は [Unicode License V3](https://www.unicode.org/license.txt) に従う。Unicode 18 の日本語新旧字プロパティは暫定である。[Unihan の仕様ノート](https://www.unicode.org/notes/tn45/)を参照。

常用表の通用字体→康熙字典体と Unihan の日本語新旧字プロパティを方向付き候補として扱う。`kZVariant` と `kSemanticVariant` は方向未確認の異体字候補とし、自動差替えしない。方向付き候補が複数ある字や解決不能な字は差替えの集計から除外し、候補一覧に理由を記録する。方向付き候補が一つで解決できる場合のみ仮想的に IDS を変更して部品数の差を試算し、実データ・学習コードには適用しない。浜→濱は指示書の例と異なり、この常用表整理版および Unihan の `kJapaneseOldVariant` に存在する。

### 対応表の取得

入力ファイルがすでにある場合は上書きせず停止する。`outputs` は Git 管理外。取得前にネットワーク接続が必要。

```powershell
conda activate kuzushiji
New-Item -ItemType Directory -Force -Path "outputs\261225_split_redesign_survey\inputs" | Out-Null
$joyo = "outputs\261225_split_redesign_survey\inputs\joyo.json"
$unihan = "outputs\261225_split_redesign_survey\inputs\Unihan-18.0.0.zip"
if ((Test-Path $joyo) -or (Test-Path $unihan)) { throw "入力ファイルが存在します。上書きせず中止します。" }
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/mimneko/kanji-data/0be3577f7939ec85d2b4e373a7a94262e7449e13/%E5%B8%B8%E7%94%A8%E6%BC%A2%E5%AD%97%E8%A1%A8%E6%9C%AC%E8%A1%A8.json" -OutFile $joyo
Invoke-WebRequest -Uri "https://www.unicode.org/Public/18.0.0/ucd/Unihan.zip" -OutFile $unihan
```

### 全データの調査

実行前に、設定が参照するデータと codebook が存在することを確認する。出力先が既に存在する場合は上書きせず停止する。実行環境や実際の入力ファイルのハッシュは出力要約に記録される。

```powershell
python -m src.two_stage.split_redesign_survey --config "configs\two_stage_m36_gzsl.yaml" --joyo-json "outputs\261225_split_redesign_survey\inputs\joyo.json" --unihan-zip "outputs\261225_split_redesign_survey\inputs\Unihan-18.0.0.zip" --output-dir "outputs\261225_split_redesign_survey\all"
```

`documents.csv` は全データに対する文書別統計と単独除外の重なり率、`baseline.csv` は従来分割、`class_frequency.csv` はクラス別頻度、`scenarios.csv` と `scenario_assignments.csv` は比較表と所属、`variants.csv`・`variants_both_present.csv`・`component_changes.csv` は対応候補と仮想差替えの影響、`summary.md` は日本語の要約を含む。割合の分母がゼロの場合は空欄とする。

### 文書除外後の再計算例

以下の `100241706` は指定方法を示す例であり、除外対象として推奨するものではない。複数文書を除外する場合は `--exclude-document` を繰り返す。存在しない文書 ID や全件除外はエラーとなる。文書単独の重なり率と旧分割の再現は常に除外前の全データ、頻度・比較案・異体字は除外後のデータに基づく。

```powershell
python -m src.two_stage.split_redesign_survey --config "configs\two_stage_m36_gzsl.yaml" --joyo-json "outputs\261225_split_redesign_survey\inputs\joyo.json" --unihan-zip "outputs\261225_split_redesign_survey\inputs\Unihan-18.0.0.zip" --output-dir "outputs\261225_split_redesign_survey\exclude_100241706" --exclude-document "100241706"
```

## [26/12/25] 未知サンプル数を目安とする3案

M3.6 GZSL 設定の入力、IDS、median codebook、描画メタデータを使う。入力の上限は設けず、解決可能なクラスを対象とする。頻度降順・同率コードポイント昇順の漢字を上位から既知にし、残りをその順の奇数番から未知・検証へ交互に割り当てる。かな・記号は既知に置く。未知サンプル数がそれぞれ 3,000・5,000・10,000 に最も近い境界を全候補から選択し、同じ差なら既知漢字クラス数の多い境界を選ぶ。同じ頻度のクラスの途中で切ることがある。

既知 test_seen の割合 0.1 と端数処理、漢字の定義、部品カバレッジ・位置新規性の重み付けは前節と同じ。深さは effective IDS の演算子の深さ、部品新規性は未知クラスの全て／一部／いずれの部品が既知かによる。各区分のクラス数とサンプル数を記録する。モデルの学習・評価・重みの読み込みは行わない。

全データを使用した実行コマンド（出力先が既に存在する場合は上書きせず停止）:

```powershell
conda activate kuzushiji
python -m src.two_stage.split_scenarios_3 --config "configs\two_stage_m36_gzsl.yaml" --output-dir "outputs\261225_split_scenarios_3"
```

除外文書指定の例。`100241706` は指定例であり推奨する除外対象ではない。複数文書を除外する場合は `--exclude-document` を繰り返す。

```powershell
conda activate kuzushiji
python -m src.two_stage.split_scenarios_3 --config "configs\two_stage_m36_gzsl.yaml" --output-dir "outputs\261225_split_scenarios_3_exclude_100241706" --exclude-document "100241706"
```

`scenarios.csv` に境界・分割数・全部品指標と深さ・部品新規性の分布、`assignments.csv` にクラス単位の分割、`summary.md` に日本語要約を出力する。

### 全データの実行結果

文書除外なし、seed 42、既知 test_seen 0.1、IDS最大深さ 6。入力は `configs/two_stage_m36_gzsl.yaml` に指定されたデータ・IDS、`outputs/261018_cos_median_codebook/all_glyph_codes.pkl` と `outputs/261007_correct_dict/combined_render_metadata.json`。解決済み 4,323 クラス・1,085,779 サンプルを集計し、未解決5クラスを除外した。モデル重み・選択checkpoint・epochはなく、seen/unseen精度評価も実施していない。

| 未知目標 | 既知クラス 全／漢字 | 学習サンプル 全／漢字 | 検証 クラス／サンプル | 未知 クラス／サンプル | 部品種類 | 部品スロット | 位置新規 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,000 | 2,272 / 2,082 | 972,689 / 288,451 | 1,025 / 2,996 | 1,026 / 3,000 | 62.50% | 82.49% | 12.48% |
| 5,000 | 1,920 / 1,730 | 969,044 / 284,806 | 1,201 / 4,994 | 1,202 / 4,999 | 56.90% | 81.89% | 13.98% |
| 10,000 | 1,455 / 1,265 | 959,817 / 275,579 | 1,434 / 9,984 | 1,434 / 10,002 | 51.27% | 78.02% | 16.35% |

| 未知目標 | depth0 クラス／画像 | depth1 クラス／画像 | depth2plus クラス／画像 |
|---:|---:|---:|---:|
| 3,000 | 18 / 66 | 966 / 2,807 | 42 / 127 |
| 5,000 | 23 / 123 | 1,129 / 4,663 | 50 / 213 |
| 10,000 | 26 / 249 | 1,353 / 9,359 | 55 / 394 |

| 未知目標 | all_known クラス／画像 | partial_unseen クラス／画像 | all_unseen クラス／画像 |
|---:|---:|---:|---:|
| 3,000 | 652 / 1,940 | 358 / 1,010 | 16 / 50 |
| 5,000 | 714 / 3,160 | 470 / 1,778 | 18 / 61 |
| 10,000 | 755 / 5,587 | 652 / 4,235 | 27 / 180 |

詳細は[要約](../outputs/261225_split_scenarios_3/summary.md)、[指標CSV](../outputs/261225_split_scenarios_3/scenarios.csv)、[クラス割当CSV](../outputs/261225_split_scenarios_3/assignments.csv)。これらは生成物であり Git 管理外。
