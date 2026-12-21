[26/12/07] m3.7 クラス別評価・部品学習頻度

m3.6で学習済みのStage 1／Stage 2 checkpointを再評価し、未見テストのクラス別精度表、部品ごとの学習サンプル頻度、および部品頻度帯域別スロット精度を出力する。再学習は不要。既存のm3.6 checkpointは読み込み専用で使用し、評価JSON・CSV・result YAML・ログは`outputs/261207_two_stage_m37_class_eval/unseen_character/`へ保存する。評価コードはサンプル単位のevaluation JSONを出力せず、クラス別・部品別CSVを集計中に直接作成する。

Git Bashでリポジトリルートから以下を順に実行する。

1. Conda環境の有効化

```bash
cd /c/Users/kotat/MyPrograms/MyKuzushiji/zero-shot-kuzushiji
source /c/Users/kotat/AppData/Local/anaconda3/etc/profile.d/conda.sh
conda activate kuzushiji
set -o pipefail
mkdir -p outputs/261207_two_stage_m37_class_eval/unseen_character
```

2. m3.6 checkpointを使って評価し、m3.7成果物を出力

```bash
python -m src.two_stage.evaluate --config configs/two_stage_m36_gzsl.yaml --stage1-checkpoint outputs/261206_two_stage_m36_gzsl/unseen_character/stage1/best.pt --stage2-checkpoint outputs/261206_two_stage_m36_gzsl/unseen_character/stage2/best.pt --experiment-id two-stage-m37-class-eval-261207 --output-dir outputs/261207_two_stage_m37_class_eval/unseen_character --output outputs/261207_two_stage_m37_class_eval/unseen_character/result_two-stage-m37-class-eval-261207.yaml 2>&1 | tee outputs/261207_two_stage_m37_class_eval/unseen_character/evaluate.log
```

3. CSVとresult YAMLの生成を確認

```bash
python -c 'import csv; from datetime import date; from pathlib import Path; import yaml; root=Path("outputs/261207_two_stage_m37_class_eval/unseen_character"); classes=list(csv.DictReader((root/"per_class_accuracy.csv").open(encoding="utf-8-sig", newline=""))); components=list(csv.DictReader((root/"component_frequencies.csv").open(encoding="utf-8-sig", newline=""))); result=yaml.safe_load((root/"result_two-stage-m37-class-eval-261207.yaml").read_text(encoding="utf-8")); keys={item["key"] for item in result["metrics"]}; assert classes and components; assert {"character", "codepoint", "component_novelty", "position_novelty", "stage1.skeleton_accuracy", "stage2.slot_accuracy", "char.accuracy_oracle", "char.accuracy_e2e"} <= set(classes[0]); assert {"component", "train_sample_count", "unseen_test_class_count"} <= set(components[0]); assert isinstance(result["experiment"]["date"], date); assert {"unseen_character.freq_unseen.stage2.slot_accuracy", "unseen_character.freq_1_99.stage2.slot_accuracy", "unseen_character.freq_100_999.stage2.slot_accuracy", "unseen_character.freq_1000plus.stage2.slot_accuracy"} <= keys; print("m3.7 artifacts OK:", len(classes), "classes,", len(components), "components")'
```
