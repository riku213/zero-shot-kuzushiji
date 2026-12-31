# F2f・G1・G1a

## [26/12/31] 3条件の学習・評価

[F2設定](../../configs/two_stage_frequency_document_region_pad.yaml)を基準とし、seed 42、除外文書 `200014685`・`200005798`、画像128、ImageNet事前学習済みResNet-18、Stage 1 layer4、Stage 2 layer3・領域マージン0.1・余白方式、filled_marker、glyph codeなしを共通にする。各Stageは独立して学習し、F2のcheckpointはF2fの分割検証以外には使用しない。その他の学習率、epoch、batch、IDS、描画メタデータ、旧字体対応表、glyph dictionaryはF2設定を参照する。生成設定とF2からの差分は各出力先に保存する。

F2fはF2と同一のクラス割当とseedによる既知画像10%保留を再構成する。実行時、F2の両checkpointで既知クラスを推論し、保存済みF2結果の既知漢字精度等と完全一致することを確認する。クラス・件数と画像パスのハッシュも照合する。元の実験の画像単位割当は保存されていないため、その完全一致を証明するものではない。

G1は除外文書以外の漢字を頻度昇順・同頻度はコードポイント昇順に並べ、インデックスmod 3が0ならテスト未知、1なら検証未知、2なら既知にする。テスト未知の画像数が5,000以上になった直後に配分を止め、残りと非漢字は既知にする。既知の各クラスからseed 42で10%切り捨て、2画像以上は最低1画像を保留し、学習に最低1画像を残す。1画像のクラスは保留しない。G1でクラス割当と保留画像のスナップショットを保存し、G1aは同じファイルを読み込む。入力画像パス、クラス件数、seed、比率、目標数が異なる場合は停止する。G1がスナップショット作成前に失敗した場合、G1aも再生成せず失敗する。

F2f・G1aは[旧字体適応手順](../kyujitai-adaptive/command.md)でStage 1事前学習・適応学習を行い、学習済みStage 1に基づくStage 2教師を固定する。新旧両受付を主評価とし、旧字体のみの精度も記録する。G1は旧字体IDSのみを教師とする。既知評価はかな・記号を含み、`seen/per_class_accuracy.csv` に保留後の `train_samples_after_holdout` を記録する。

分割時の `partition_metrics_old_ids` は旧字体IDSを用いた学習前の集計で、未知画像数で重み付けした部品スロットのカバレッジと位置新規率、および部品種類カバレッジを含む。適応条件の実際のStage 2教師は学習後の予測に依存するため、この事前集計とは異なり得る。

実データの準備処理のみで確認した分割は次のとおり。既知のクラス数にはかな・記号を含む。モデルの学習・評価は実行していない。

| 条件 | 既知クラス | 学習画像 | 既知保留画像 | 検証未知クラス・画像 | テスト未知クラス・画像 | 部品種類カバレッジ | 部品スロットカバレッジ | 位置新規率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F2f | 1,847 | 920,676 | 101,415 | 1,178・4,993 | 1,178・5,000 | 60.58% | 83.59% | 17.35% |
| G1・G1a | 2,454 | 920,397 | 101,700 | 874・4,985 | 875・5,002 | 70.30% | 86.30% | 16.11% |

リポジトリルートのPowerShellで `conda activate kuzushiji` 後に実行する。F2f→G1→G1aの順に実行し、条件が失敗しても次へ進む。各条件の開始・終了と成否は `outputs/日付_F2f_G1_G1a_log_時刻/events.jsonl` に記録する。出力先が既に存在する条件は上書きせず失敗とする。

```powershell
python -m src.two_stage.run_f2f_g1_g1a --base-config "configs\two_stage_frequency_document_region_pad.yaml" --outputs-root "outputs" --device "cuda"
```

各条件のフォルダ名の日付はその条件の開始日。出力は `日付_F2f_kyujitai_adaptive`、`日付_G1_mod3_split`、`日付_G1a_mod3_split_kyujitai_adaptive`。評価・集計ファイルには実験番号付きのコピーを作り、既存コードが参照する固定名と `stage1/best.pt`・`stage2/best.pt` も維持する。たとえば `seen/G1a_per_class_accuracy.csv` と `seen/per_class_accuracy.csv` は同じ内容。固定教師は `stage2/teacher_assignments.csv` と番号付きコピーに保存する。
