# 旧字体適応学習

## [26/12/27] 事前学習・適応学習と2条件評価

F1/F2と同じ頻度順分割、文書 `200014685`・`200005798` の除外、未知目標5,000、seed 42、既知画像10%の保留を用いる。分割割当を既存の調査CSVと照合し、不一致なら停止する。IDS入力、常用漢字表・Unihanによる旧字体対応、depth1 `⿻` の単一部品化、2026-10-18 median glyph codebookは[既存の新分割手順](../new-split-training/command.md)と同じ。新字体と旧字体の双方にdepth1 `⿻` の処理を適用する。

Stage 1はImageNet事前学習済みResNet-18 layer4から開始し、学習クラス由来の新旧スケルトンで分類語彙を固定する。旧字体対象クラスを除いて事前学習した後、最良重みを読み込み、AdamWを新規作成して全学習サンプルでファインチューニングする。事前学習の検証は旧字体側を含む通常教師との一致、ファインチューニングの検証は新旧いずれかとの一致で選択する。両段階とも最大100 epoch、patience 10、min delta 0、batch 32、学習率0.0003、weight decay 0.0001、dropout 0.2。

ファインチューニングでは更新前にeval・no-gradで予測し、旧スケルトン一致は旧、それ以外は新を教師にする。同一スケルトンは新を優先する。Stage 2では学習・検証・評価の各サンプルに対し、同一スケルトンは新、旧または新に一致すれば一致側、どちらでもなければ旧を選ぶ。学習・検証の教師はStage 2開始前に固定し、画像パスごとの選択とcheckpointのSHA-256を保存する。Stage 2のモデル選択は固定した検証教師の全スロット精度で行う。

Stage 2は条件AがImageNet ViT-B/16全画像、条件BがImageNet ResNet-18 layer3・マージン0.1・縦横比保持の余白方式。余白色は正規化後の切り出し矩形の四隅をバイリニア補間し、その平均を塗る。画像128×128、patch 16、`d_model=256`、encoder 4層、decoder 3層、attention 8、feedforward 1024、dropout 0.1、最大100 epoch、patience 10、min delta 0、batch 32、学習率0.0001、weight decay 0.0001。filled_marker、glyph codeなし、追加損失なし。Stage 1・Stage 2とも条件ごとに独立して学習し、既存F1/F2の重みは使用しない。W&Bはoffline、workersは4。

旧字体対象クラスの新旧IDSが単一部品になり、その部品が既存のglyph code辞書にない場合は、Stage 2の分類語彙に追加する。64次元コード自体は追加・変更しない。追加部品は `stage2/additional_single_components.json` とStage 2 checkpointの分類語彙に保存する。単一部品以外の未登録部品は従来どおりエラーにする。

2026-12-27に実データの準備処理のみで旧字体対象335字の新旧IDSを確認したところ、追加対象は「弐」1部品だった。追加後は全分割の新旧IDSに分類語彙外の部品がなく、「弐」の単一スロット教師も生成できた。分割割当は参照CSVと一致した。学習・評価は実行していない。

主指標の文字正解は組み立てIDSが新旧のいずれかと完全一致した場合、旧字体のみの指標は旧字体IDSとの完全一致とする。オラクルの入力とスロット精度は固定教師に基づく。depth・部品新規性・位置新規性・構造演算子別の分類も固定教師に基づき、学習済み部品・位置は実際に固定された学習教師から集計する。新旧で分解が混在するクラスはクラス別の構造情報を `mixed` とし、部品別CSVには `teacher_variant` を記録する。同一IDSを持つ別クラスはIDS一致だけでは区別できない。

`slot_confidence.csv` はオラクル入力での各スロットについて、教師部品と予測部品、それぞれのsoftmax確率、教師部品の順位（同点は同順位）、正誤を記録する。未知テストは出力直下、既知テストは `seen/`、除外文書は `document_<ID>/` に保存する。`stage1/pretrain_history.json` と `stage1/finetune_history.json` に各epochの精度と採用epoch、`stage2/teacher_assignments.csv` に学習・検証教師、`stage2/teacher_counts.json` に学習・検証・各評価分割の教師内訳を保存する。各条件の `summary.json`、`evaluation.json`、`result.yaml` に両受付・旧字体のみの指標を記録する。

### 実行前の入力とコマンド

[既存の新分割手順](../new-split-training/command.md)に記載したデータ・IDS・描画メタデータ・codebook・分割調査CSV・旧字体対応入力が必要。リポジトリルートのPowerShellで `conda activate kuzushiji` 後に、以下の1コマンドを実行する。条件AのStage 1→Stage 2→評価、続いて条件Bの同順に実行し、失敗時は停止する。出力先のいずれかが既に存在する場合は開始しない。

```powershell
python -m src.two_stage.run_frequency_document_pair --config-a "configs\two_stage_kyujitai_adaptive_vit.yaml" --config-b "configs\two_stage_kyujitai_adaptive_region_pad.yaml" --device "cuda"
```

出力先は `outputs/261227_01_kyujitai_adaptive_vit/` と `outputs/261227_02_kyujitai_adaptive_region_pad/`。この手順は準備済みであり、実データでの学習・評価結果はまだない。
