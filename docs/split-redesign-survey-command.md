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
