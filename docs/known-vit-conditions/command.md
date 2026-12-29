# 既知クラス評価とViT化条件

## [26/12/29] F1・F2の既知評価とViT条件

F1・F2の `stage1/best.pt` と `stage2/best.pt`、`summary.json`、`split_manifest.json` を参照する。F1/F2のImageNet事前学習、旧字体IDS、depth1 ⿻の単一部品化、2文書除外、seed 42、既知10%保留、中央値glyph codebookは変更しない。分割ファイルには画像単位の割当が保存されていないため、既存の並べ替えとseedで決定的に再構成し、既存のクラス一覧・各分割件数・参照割当CSVと照合する。画像単位の元の割当との完全一致は証明できない。再構成後の画像パスのSHA-256を記録し、同一コマンド内の各工程で一致を確認する。

データ準備のみの確認では、F1/F2とも保存済みクラス一覧・件数と一致し、再構成した画像パスのSHA-256も両者で一致した。train 920,676、validation 4,993、test 5,000、test_seen 101,415画像。元の画像単位割当との照合ではない。

### コマンド1：既知クラス別評価

F1・F2の両Stageの既存checkpointを使い、test_seenのみを推論する。出力先は `outputs/261228_01_known_class_eval_f1/`、`outputs/261228_02_known_class_eval_f2/`。学習サンプル数はtest_seen保留後の件数。CSVは漢字・かな・記号を含み、既知漢字の各精度を既存結果と照合して `summary.json` に記録する。不一致なら警告する。

```powershell
python -m src.two_stage.evaluate_known_classes --config-f1 "configs\two_stage_frequency_document_vit.yaml" --config-f2 "configs\two_stage_frequency_document_region_pad.yaml" --output-f1 "outputs\261228_01_known_class_eval_f1" --output-f2 "outputs\261228_02_known_class_eval_f2" --device "cuda"
```

### コマンド2：ViT化2条件と組み合わせ

F2設定からAのStage 1をViT化して学習、BのStage 2をViT＋領域余白化して学習し、CでA/Bのcheckpointを組み合わせる。AはF2 Stage 2を、BはF2 Stage 1を再利用する。Aが失敗してもBを実行し、A/Bのいずれかが失敗または再利用検証に不一致ならCをスキップする。開始・終了・失敗・スキップは `outputs/261228_00_vit_conditions_log/events.jsonl`、各コマンドと標準出力・エラーは各条件の `run.log` に記録する。いずれかの出力先が既存なら開始しない。

```powershell
python -m src.two_stage.run_vit_conditions --base-config "configs\two_stage_frequency_document_region_pad.yaml" --output-a "outputs\261228_03_stage1_vit_region_pad" --output-b "outputs\261228_04_stage2_vit_region_pad" --output-c "outputs\261228_05_both_vit_region_pad" --log-dir "outputs\261228_00_vit_conditions_log" --device "cuda"
```

全条件は画像128×128、batch 32、最大100 epoch、patience 10、seed 42。AのStage 1はImageNet ViT-B/16、patch 16、位置埋め込みbicubic補間・パッチ平均プーリング、学習率0.0001、weight decay 0.0001、dropout 0.2。BのStage 2はImageNet ViT-B/16、patch 16、領域margin 0.1、余白方式、学習率0.0001、weight decay 0.0001。A/Bの未変更Stageとその他パラメータはF2に従う。実際に使った設定を各 `config.yaml` に保存する。

これは純粋なアーキテクチャ比較ではない。ViT-Bは約86M、ResNet-18は約11.7Mパラメータで、Stage 1の学習率もF2の0.0003からViTの0.0001に変更する。両者ともImageNet事前学習あり。固定seedで各1回のため、小差は実行間のばらつきと区別できない。損失発散や極端な早期終了の有無は実行ログから確認する。Aのオラクル精度とBのスケルトン精度はF2の保存結果と完全一致を照合し、不一致の条件のe2e数値は比較対象外とする。差分と検証値は各 `summary.json` と `result.yaml` に保存する。

PowerShellで `conda activate kuzushiji` 後、リポジトリルートから各コマンドを実行する。現時点では実データでの推論・学習・評価は未実行。
