[26/12/03] Stage 1 ResNet-18・Stage 2 filled_marker GZSL／位置新規性評価

マイルストーン3.6では、m3.5のモデル・学習条件とデータ設定を維持し、標準分割を`unseen_character_gzsl`へ切り替える。seed=42、クラス比率0.8/0.1/0.1、既知クラス画像の保留率0.1とする。クラス割当ては従来の`unseen_character`と同一で、既知クラスから保留した画像は`test_seen`へ分離し、Stage 1／Stage 2の学習には使用しない。Stage 2も新しいtrain splitで再学習する。

評価では未見テスト、既知クラスの保留サンプル、両者を合わせた漢字GZSLプールを別々に集計する。未見テストには従来の漢字・深さ・部品新規性層別を維持し、学習済み部品の位置新規性を`position_known`／`position_novel`／`component_unknown`で集計する。`evaluation.json`は集計値のみを保存し、サンプル行は既定で出力しない。result YAMLにも標準キーで各指標を記録する。

以下は実験を実行する手順であり、この文書作成時点では学習・評価を実行していない。実行する場合はGit Bashでリポジトリルートから順に進める。

1. Conda環境を有効化

```bash
cd /c/Users/kotat/MyPrograms/MyKuzushiji/zero-shot-kuzushiji
source /c/Users/kotat/AppData/Local/anaconda3/etc/profile.d/conda.sh
conda activate kuzushiji
set -o pipefail
mkdir -p outputs/261203_two_stage_m36_gzsl/unseen_character outputs/261203_two_stage_m36_gzsl/wandb
```

2. Stage 1 ResNet-18分類器をGZSL splitで学習

```bash
python -m src.two_stage.train_stage1 --config configs/two_stage_m36_gzsl.yaml 2>&1 | tee outputs/261203_two_stage_m36_gzsl/unseen_character/stage1_train.log
```

3. Stage 2 filled_markerモデルを同じGZSL splitで再学習

```bash
python -m src.two_stage.train_stage2 --config configs/two_stage_m36_gzsl.yaml 2>&1 | tee outputs/261203_two_stage_m36_gzsl/unseen_character/stage2_train.log
```

4. 未見・既知・GZSLプール・位置新規性を評価

```bash
python -m src.two_stage.evaluate --config configs/two_stage_m36_gzsl.yaml --stage1-checkpoint outputs/261203_two_stage_m36_gzsl/unseen_character/stage1/best.pt --stage2-checkpoint outputs/261203_two_stage_m36_gzsl/unseen_character/stage2/best.pt --experiment-id two-stage-m36-gzsl-261203 --output outputs/261203_two_stage_m36_gzsl/unseen_character/result_two-stage-m36-gzsl-261203.yaml 2>&1 | tee outputs/261203_two_stage_m36_gzsl/unseen_character/evaluate.log
```

5. 分割・集計・YAML出力を検証

```bash
python -c 'from datetime import date; import json; from pathlib import Path; import yaml; root=Path("outputs/261203_two_stage_m36_gzsl/unseen_character"); split=json.loads((root/"split_manifest.json").read_text(encoding="utf-8")); result=json.loads((root/"evaluation.json").read_text(encoding="utf-8")); doc=yaml.safe_load((root/"result_two-stage-m36-gzsl-261203.yaml").read_text(encoding="utf-8")); keys={item["key"] for item in doc["metrics"]}; assert split["split_mode"] == "unseen_character_gzsl"; assert split["test_seen"]["samples"] > 0; assert "sample_records" not in result; assert isinstance(doc["experiment"]["date"], date); assert {"seen_character.kanji.char.accuracy_e2e", "gzsl.kanji.char.accuracy_oracle", "unseen_character.position_novel.stage2.slot_accuracy"} <= keys; print("m36 outputs OK:", len(keys), "metrics")'
```
