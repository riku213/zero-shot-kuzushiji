# 新分割での2条件実験

## [26/12/25] 頻度順分割・2文書除外・旧字体IDS

2文書 `200014685` と `200005798` を学習・検証・主テストから除外し、別途それぞれ評価する。残りの漢字を頻度降順・同率コードポイント昇順に並べ、未知サンプル数が5,000に最も近い境界を選ぶ。同差なら既知漢字数が多い方を採用し、残りを奇数番から未知・検証へ交互に分ける。かな・記号は既知とする。クラスIDは元のUnicode文字を維持する。

事前調査の `outputs/261225_split_scenarios_3_exclude_200014685_200005798/assignments.csv` と、全クラスの割当・除外後サンプル数を毎回照合し、不一致なら停止する。既知の10%はクラスごとに切り捨て、2枚以上なら最低1枚をtest_seenにし、学習にも最低1枚を残す。seed 42。旧分割は `frequency_document_split` の指定がない既存設定のままとする。

通用字体→康熙字典体とUnihanの日本語新旧字プロパティから、方向付き候補が一つでeligible leavesに解決できるものだけをIDSに反映する。元の文字IDとIDSファイルは変更しない。常用表は[文化庁原典](https://www.bunka.go.jp/seisaku/bunkashingikai/kokugo/kokugo/kokugo_45/pdf/jouyoukanjihyou_h22.pdf)を基にした[mimneko/kanji-data固定コミット](https://github.com/mimneko/kanji-data/tree/0be3577f7939ec85d2b4e373a7a94262e7449e13)（CC0-1.0）、[Unihan 18.0.0](https://www.unicode.org/Public/18.0.0/ucd/Unihan.zip)（[Unicode License V3](https://www.unicode.org/license.txt)）を入力とする。日本語新旧字プロパティは暫定。

旧字体変換後のeffective IDSが、トップ演算子 `⿻`・深さ1なら元クラス文字を単一部品とする。深さ2以上は変更しない。全データでは32クラス・9,763画像、文書除外後は31クラス・9,007画像が対象。条件A・Bとも各出力先に `old_form_mapping.csv`、`overlay_classes.csv`、`cross_split_ids_collisions.csv` を作成する。335字の対応表には変換前後のIDSと出典を記録する（文書除外後に残る対象は333字）。

実データ準備のみで割当の全クラス・件数一致を確認済み。監査用の[旧字体対応表](../../outputs/261225_new_split_preparation/old_form_mapping.csv)、[⿻一覧](../../outputs/261225_new_split_preparation/overlay_classes.csv)、[分割間衝突一覧](../../outputs/261225_new_split_preparation/cross_split_ids_collisions.csv)を保存した。これらの確認で学習・評価は実行していない。

条件AはM3.6のResNet-18 layer4による構造分類器と、CLSを除いたViT-B/16の**パッチ列をそのままデコーダに渡す**全画像入力の部品推定器を使う。条件Bは同じ構造分類器と、ResNet-18 layer3・マージン0.1・余白方式の領域切り出しを使う。構造分類器は条件ごとに独立して学習し、重みを共有しない。余白色は正規化済み画像上の切り出し矩形の四隅をバイリニア補間で標本化し、その平均を塗る。128×128、バッチ32、最大100 epoch、early stopping patience 10、構造学習率0.0003、部品学習率0.0001。ImageNet事前学習済みの重みを使用する。W&Bはoffline設定。

正解判定は組み立てたIDSと当該クラスの変換後IDSの完全一致とする。同じIDSを共有するクラスは、この判定だけでは区別できない。直接認識は、正解かつ単一スロットの出力が元のクラス文字そのものである場合とし、それ以外の正解辞書ヒットと重複しないように集計する。

除外文書では、その文書にしか現れない文字を `document_only`、それ以外の学習済み文字を `known`、残りを `unseen` とする。`unseen` には主分割の検証クラスや、除外2文書間でのみ共有される文字も含む。各グループを漢字・かな記号に分け、主指標と層別を出す。漢字はUnicode CJK統合・互換漢字のブロックで判定する。

### 実行前の入力

次のファイルと、設定内のデータ・IDS・描画メタデータ・2026-10-18 median codebookが必要。調査結果・対応表の再取得方法は[分割調査の手順](../split-redesign-survey-command.md)を参照。

- `outputs/261225_split_scenarios_3_exclude_200014685_200005798/assignments.csv`
- `outputs/261225_split_redesign_survey/inputs/joyo.json`
- `outputs/261225_split_redesign_survey/inputs/Unihan-18.0.0.zip`

### 実行コマンド

リポジトリルートのPowerShellで `conda activate kuzushiji` した後、以下の**1コマンド**を実行する。条件AのStage 1→Stage 2→評価の後に、条件Bを同じ順で実行する。いずれかが失敗した時点で停止する。両出力先のいずれかが既に存在する場合は開始せず、上書きしない。

```powershell
python -m src.two_stage.run_frequency_document_pair --config-a "configs\two_stage_frequency_document_vit.yaml" --config-b "configs\two_stage_frequency_document_region_pad.yaml" --device "cuda"
```

出力先は `outputs/261225_01_frequency_document_vit/` と `outputs/261225_02_frequency_document_region_pad/`。各条件の `evaluation.json` の `metrics.frequency_document` に主評価・文書別評価・層別・認識経路、`per_class_accuracy.csv` と `class_components.csv` に未知クラスの詳細、`seen/` および `document_<ID>/` にそれぞれのクラス別CSVを保存する。

### 旧字体変換による分割間の同一IDS

除外後の調査割当と変換後IDSを照合すると13組。画像数はtest_seen保留前、割合の分母は除外後の全1,032,084画像。組の画像数は両クラスの和。

| 元字 | 分割 | 画像数 | 旧字 | 分割 | 画像数 | 組の割合 |
|---|---|---:|---|---|---:|---:|
| 価 | validation | 3 | 價 | unseen | 10 | 0.00126% |
| 僧 | known | 98 | 僧 | unseen | 3 | 0.00979% |
| 器 | known | 128 | 器 | validation | 2 | 0.01260% |
| 憎 | known | 49 | 憎 | unseen | 8 | 0.00552% |
| 戻 | validation | 11 | 戾 | unseen | 6 | 0.00165% |
| 海 | known | 272 | 海 | unseen | 1 | 0.02645% |
| 涙 | known | 164 | 淚 | validation | 1 | 0.01599% |
| 祈 | known | 46 | 祈 | unseen | 1 | 0.00455% |
| 窃 | unseen | 1 | 竊 | validation | 4 | 0.00048% |
| 臭 | known | 21 | 臭 | unseen | 10 | 0.00300% |
| 贈 | unseen | 8 | 贈 | validation | 1 | 0.00087% |
| 隆 | unseen | 1 | 隆 | validation | 2 | 0.00029% |
| 難 | known | 183 | 難 | validation | 7 | 0.01841% |

重複を除く26クラスの合計は1,041画像、全体の0.10086%。この13組は旧字体変換された元字と、その旧字自体が別分割に存在する組を対象とする。
