from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.two_stage.data.pipeline import prepare_class_records
from src.two_stage.experiment import load_config, resolve_path
from src.two_stage.split_redesign_survey import (
    aggregate_excluding,
    codepoint,
    collect_counts,
    file_hash,
    frequency_split,
    is_kanji,
    markdown_table,
    partition_metrics,
    write_csv,
)


TARGETS = (3000, 5000, 10000)


def select_known_count(counts: Counter[str], target: int) -> int:
    if target < 0:
        raise ValueError("The unseen sample target must be non-negative.")
    kanji = sorted((c for c in counts if is_kanji(c)), key=lambda c: (-counts[c], ord(c)))
    suffix = [0, 0]
    best = (target, -len(kanji))
    for k in range(len(kanji) - 1, -1, -1):
        suffix[k % 2] += counts[kanji[k]]
        candidate = (abs(suffix[k % 2] - target), -k)
        if candidate < best:
            best = candidate
    return -best[1]


def calculate_scenarios(
    counts: Counter[str], classes: dict[str, dict[str, Any]], ratio: float,
    targets: tuple[int, ...] = TARGETS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scenarios: list[dict[str, Any]] = []
    assignments: list[dict[str, Any]] = []
    for target in targets:
        known, validation, unseen = frequency_split(counts, select_known_count(counts, target))
        train_components = {part for character in known for part in classes[character]["components"]}
        row: dict[str, Any] = {
            "target_unseen_samples": target,
            **partition_metrics(counts, classes, ratio, known, validation, unseen),
        }
        row["unseen_target_error"] = row["unseen_samples"] - target
        row["unseen_validation_classes"] = len(unseen) + len(validation)
        row["unseen_validation_samples"] = row["unseen_samples"] + row["validation_samples"]
        row["known_min_kanji_frequency"] = min((counts[c] for c in known if is_kanji(c)), default="")
        row["unseen_validation_max_frequency"] = max((counts[c] for c in unseen + validation), default="")
        for label in ("depth0", "depth1", "depth2plus", "all_known", "partial_unseen", "all_unseen"):
            row[f"{label}_classes"] = 0
            row[f"{label}_samples"] = 0
        unseen_labels: dict[str, tuple[str, str]] = {}
        for character in unseen:
            depth = classes[character]["depth"]
            if not isinstance(depth, int) or depth < 0:
                raise ValueError(f"Invalid depth for {character!r}: {depth!r}")
            components = classes[character]["components"]
            if not components:
                raise ValueError(f"Empty components for {character!r}")
            depth_label = "depth0" if depth == 0 else "depth1" if depth == 1 else "depth2plus"
            covered = sum(part in train_components for part in components)
            novelty = "all_known" if covered == len(components) else "all_unseen" if covered == 0 else "partial_unseen"
            unseen_labels[character] = (depth_label, novelty)
            for label in (depth_label, novelty):
                row[f"{label}_classes"] += 1
                row[f"{label}_samples"] += counts[character]
        scenarios.append(row)
        for group, chars in (("known", known), ("validation", validation), ("unseen", unseen)):
            for character in chars:
                labels = unseen_labels.get(character, ("", ""))
                assignments.append({
                    "target_unseen_samples": target, "split": group, "character": character,
                    "codepoint": codepoint(character), "kanji": is_kanji(character),
                    "samples": counts[character], "depth_group": labels[0], "component_novelty": labels[1],
                })
    return scenarios, assignments


def main() -> None:
    parser = argparse.ArgumentParser(description="未知サンプル数を目安にした分割3案の集計（学習・評価なし）")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exclude-document", action="append", default=[])
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    config = load_config(args.config.resolve())
    data, experiment = config["data"], config["experiment"]
    ratio = float(experiment.get("seen_test_ratio", 0.1))
    if experiment.get("split") != "unseen_character_gzsl" or ratio != 0.1:
        raise ValueError("Use an unseen_character_gzsl config with seen_test_ratio=0.1.")
    if experiment.get("max_classes") is not None or experiment.get("max_samples_per_class") is not None:
        raise ValueError("max_classes and max_samples_per_class must be null.")
    root = resolve_path(data["root"])
    ids_files = [resolve_path(path) for path in data["ids_files"]]
    codes = resolve_path(data["radical_codes"])
    metadata = resolve_path(data["render_metadata"])
    image_root = resolve_path(data["image_root"])
    records, _, pipeline_summary = prepare_class_records(
        root, ids_files, codes, metadata, image_root, int(data["max_ids_depth"]),
        None, None, int(experiment["seed"]),
    )
    documents, classes = collect_counts(records, root)
    del records
    for book in root.iterdir():
        if book.is_dir() and (book / "characters").is_dir():
            documents.setdefault(book.name, Counter())
    counts = aggregate_excluding(documents, args.exclude_document)
    scenarios, assignments = calculate_scenarios(counts, classes, ratio)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / "scenarios.csv", scenarios)
    write_csv(args.output_dir / "assignments.csv", assignments)
    metrics_columns = [
        "target_unseen_samples", "known_classes_all", "known_classes_kanji",
        "known_train_samples_all", "known_train_samples_kanji", "test_seen_samples",
        "validation_classes", "validation_samples", "unseen_classes", "unseen_samples",
        "component_type_coverage", "component_slot_coverage", "position_novel_rate",
    ]
    depth_columns = ["target_unseen_samples"] + [
        f"{label}_{unit}" for label in ("depth0", "depth1", "depth2plus") for unit in ("classes", "samples")
    ]
    novelty_columns = ["target_unseen_samples"] + [
        f"{label}_{unit}" for label in ("all_known", "partial_unseen", "all_unseen") for unit in ("classes", "samples")
    ]
    report = f"""# 未知サンプル数を目安とする頻度順分割3案

学習・モデル評価・重みの読み込みは実施していない。`prepare_class_records` でIDSとeligible leavesが解決された画像のみを集計する。
読込結果（文書除外前）: {json.dumps(pipeline_summary, ensure_ascii=False)}。
除外文書: {', '.join(args.exclude_document) or 'なし'}。除外後: {len(counts)}クラス、{sum(counts.values())}サンプル。
漢字はUnicode CJK統合・互換漢字のブロックで判定し、〇・仮名・記号は非漢字として既知に含める。

漢字を頻度降順・同率はコードポイント昇順で並べ、上位kクラスを既知にする。
残りは同じ順序の奇数番を未知、偶数番を検証とする。全てのkを比較し、未知のサンプル数と目標の絶対差が最小のkを選ぶ。
同じ差ならkが大きい方を選ぶため、同頻度でもクラスの途中で切る場合がある。
既知test_seenはクラスごとに10%切捨て、2枚以上なら最低1枚、学習に最低1枚残す。
部品種類カバレッジの分母は未知の異なる部品、スロット関連の割合は未知画像数で重み付けした全未知スロットを分母とする。
深さはeffective IDSの演算子の深さ。部品新規性は未知クラスの全部品が既知／一部未知／全て未知のクラス・画像数である。
割合の分母がゼロの場合は空欄。

## 分割・部品カバレッジ
{markdown_table(scenarios, metrics_columns)}

## 未知クラスの深さ
{markdown_table(scenarios, depth_columns)}

## 未知クラスの部品新規性
{markdown_table(scenarios, novelty_columns)}

## 再現情報
- 設定: `{args.config.resolve()}`、SHA-256 `{file_hash(args.config)}`、seed `{experiment['seed']}`、seen_test_ratio `{ratio}`。
- データ: `{root}`。IDS: {', '.join(f'`{path}`' for path in ids_files)}。max_ids_depth `{data['max_ids_depth']}`。
- 64次元 glyph dictionary: `{codes}`、描画メタデータ: `{metadata}`、画像ルート: `{image_root}`。
- `scenarios.csv` に全指標と選択境界、`assignments.csv` にクラスごとの割当を記録。
"""
    (args.output_dir / "summary.md").write_text(report, encoding="utf-8")
    print(f"Survey results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
