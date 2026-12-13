[26/12/06] Stage 1 ResNet-18・Stage 2 filled_marker GZSL／位置新規性評価

m36のGZSL実験を実行する。m35から学習条件を維持し、seed=42、クラス比率0.8/0.1/0.1、既知クラス画像の保留率0.1とする。既知クラスの保留画像は`test_seen`へ分離し、Stage 1／Stage 2の学習には含めない。Stage 2もこの分割で再学習する。

全成果物は`outputs/261206_two_stage_m36_gzsl/`以下へ保存する。評価では未見テスト、既知クラス評価、漢字のみのGZSLプール、位置新規性を集計する。サンプル単位の評価レコードは既定で保存しない。

以下はGit Bashでリポジトリルートから順に実行するコマンド。

1. Conda環境の有効化と出力先作成

```bash
cd /c/Users/kotat/MyPrograms/MyKuzushiji/zero-shot-kuzushiji
source /c/Users/kotat/AppData/Local/anaconda3/etc/profile.d/conda.sh
conda activate kuzushiji
set -o pipefail
mkdir -p outputs/261206_two_stage_m36_gzsl/unseen_character outputs/261206_two_stage_m36_gzsl/wandb
```

2. Stage 1 ResNet-18の学習

```bash
python -m src.two_stage.train_stage1 --config configs/two_stage_m36_gzsl.yaml 2>&1 | tee outputs/261206_two_stage_m36_gzsl/unseen_character/stage1_train.log
```

3. Stage 2 filled_markerの学習

```bash
python -m src.two_stage.train_stage2 --config configs/two_stage_m36_gzsl.yaml 2>&1 | tee outputs/261206_two_stage_m36_gzsl/unseen_character/stage2_train.log
```

4. 未見・既知・GZSL・位置新規性の評価

```bash
python -m src.two_stage.evaluate --config configs/two_stage_m36_gzsl.yaml --stage1-checkpoint outputs/261206_two_stage_m36_gzsl/unseen_character/stage1/best.pt --stage2-checkpoint outputs/261206_two_stage_m36_gzsl/unseen_character/stage2/best.pt --experiment-id two-stage-m36-gzsl-261206 --output outputs/261206_two_stage_m36_gzsl/unseen_character/result_two-stage-m36-gzsl-261206.yaml 2>&1 | tee outputs/261206_two_stage_m36_gzsl/unseen_character/evaluate.log
```

5. 分割・評価YAMLの検証

```bash
python -c 'from datetime import date; import json; from pathlib import Path; import yaml; root=Path("outputs/261206_two_stage_m36_gzsl/unseen_character"); split=json.loads((root/"split_manifest.json").read_text(encoding="utf-8")); result=json.loads((root/"evaluation.json").read_text(encoding="utf-8")); doc=yaml.safe_load((root/"result_two-stage-m36-gzsl-261206.yaml").read_text(encoding="utf-8")); keys={item["key"] for item in doc["metrics"]}; assert split["split_mode"] == "unseen_character_gzsl"; assert split["test_seen"]["samples"] > 0 and split["test_seen"]["classes_match_train"]; assert "sample_records" not in result; assert isinstance(doc["experiment"]["date"], date); assert {"seen_character.kanji.char.accuracy_e2e", "gzsl.kanji.char.accuracy_oracle", "unseen_character.position_novel.stage2.slot_accuracy"} <= keys; print("m36 outputs OK:", len(keys), "metrics")'
```
