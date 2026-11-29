[26/11/29] Stage 1 ResNet-18分類と未見文字層別評価

マイルストーン3.5では、Stage 1分類器をtorchvision ResNet-18（ImageNet事前学習あり、layer4特徴）へ統一する。データ対象、seed=42、unseen_character分割、0.8/0.1/0.1の比率、Stage 2の条件はマイルストーン3本番configを維持する。分割クラス一覧は`split_manifest.json`へ保存される。

評価では新しいStage 1 checkpointと、再学習しない既存Stage 2 checkpoint `outputs/261125_two_stage_m3_full/unseen_character/stage2/best.pt`を使用する。`evaluation.json`には従来の全体・深さ別集計に加え、漢字のみのヘッドライン、深さ0漢字の部品既知性、深さ1/2以上の部品新規性（all_known / partial_unseen / all_unseen）、oracle文字精度、end-to-end文字精度を出力する。result YAMLも評価と同時に生成する。

以下をGit Bashでリポジトリルートから順に実行する。学習・評価はこの手順を実行した時点で開始する。

1. Conda環境を有効化

```bash
cd /c/Users/kotat/MyPrograms/MyKuzushiji/zero-shot-kuzushiji
source /c/Users/kotat/AppData/Local/anaconda3/etc/profile.d/conda.sh
conda activate kuzushiji
set -o pipefail
mkdir -p outputs/261129_two_stage_m35_resnet/unseen_character outputs/261129_two_stage_m35_resnet/wandb
```

2. Stage 1 ResNet-18分類器を学習

```bash
python -m src.two_stage.train_stage1 --config configs/two_stage_m35_resnet.yaml 2>&1 | tee outputs/261129_two_stage_m35_resnet/unseen_character/stage1_train.log
```

3. 新Stage 1と既存Stage 2でoracle / end-to-end評価

```bash
python -m src.two_stage.evaluate --config configs/two_stage_m35_resnet.yaml --stage1-checkpoint outputs/261129_two_stage_m35_resnet/unseen_character/stage1/best.pt --stage2-checkpoint outputs/261125_two_stage_m3_full/unseen_character/stage2/best.pt --experiment-id two-stage-m35-resnet-unseen-261129 --output outputs/261129_two_stage_m35_resnet/unseen_character/result_two-stage-m35-resnet-unseen-261129.yaml 2>&1 | tee outputs/261129_two_stage_m35_resnet/unseen_character/evaluate.log
```

4. result YAMLの自己検証

評価コマンドはYAMLを出力する。以下で実験IDとYAML日付型を確認する。

```bash
python -c 'from datetime import date; from pathlib import Path; import yaml; p=Path("outputs/261129_two_stage_m35_resnet/unseen_character/result_two-stage-m35-resnet-unseen-261129.yaml"); d=yaml.safe_load(p.read_text(encoding="utf-8")); assert d["experiment"]["code"] == "two-stage-m35-resnet-unseen-261129"; assert isinstance(d["experiment"]["date"], date); print("result YAML OK:", p)'
```