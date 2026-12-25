from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from src.fare_pipeline import merge_ids_entries, read_ids_entries
from src.structured_codebook import IDSNode, parse_ids_expression
from src.two_stage.data.pipeline import (
    _reverse_subtree_index,
    load_eligible_leaves,
    prepare_class_records,
    resolve_effective_tree,
    split_records,
)
from src.two_stage.evaluate import classify_slot_positions
from src.two_stage.experiment import load_config, resolve_path
from src.two_stage.pipeline.reconstruct import tree_to_skeleton_components


JOYO_URL = (
    "https://raw.githubusercontent.com/mimneko/kanji-data/"
    "0be3577f7939ec85d2b4e373a7a94262e7449e13/"
    "%E5%B8%B8%E7%94%A8%E6%BC%A2%E5%AD%97%E8%A1%A8%E6%9C%AC%E8%A1%A8.json"
)
UNIHAN_URL = "https://www.unicode.org/Public/18.0.0/ucd/Unihan.zip"
BASELINE_CLASSES = 3459
BASELINE_TRAIN_SAMPLES = 796790
BASELINE = {
    "train": (3459, 796790),
    "validation": (432, 108594),
    "test": (432, 92048),
}


def is_kanji(character: str) -> bool:
    if len(character) != 1:
        raise ValueError(f"Expected one Unicode character: {character!r}")
    value = ord(character)
    return any(
        start <= value <= end
        for start, end in (
            (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF),
            (0x20000, 0x2A6DF), (0x2A700, 0x2B73F), (0x2B740, 0x2B81F),
            (0x2B820, 0x2CEAF), (0x2CEB0, 0x2EBEF), (0x2EBF0, 0x2EE5F),
            (0x2F800, 0x2FA1F), (0x30000, 0x3134F), (0x31350, 0x323AF),
            (0x323B0, 0x3347F),
        )
    )


def codepoint(character: str) -> str:
    return f"U+{ord(character):04X}"


def document_id(image_path: str, data_root: Path) -> str:
    try:
        parts = Path(image_path).resolve().relative_to(data_root.resolve()).parts
    except ValueError as exc:
        raise ValueError(f"Image outside dataset root: {image_path}") from exc
    if len(parts) != 4 or parts[1] != "characters":
        raise ValueError(f"Unexpected document/characters/class/image path: {image_path}")
    return parts[0]


def collect_counts(
    records: Iterable[dict[str, Any]], data_root: Path
) -> tuple[dict[str, Counter[str]], dict[str, dict[str, Any]]]:
    documents: dict[str, Counter[str]] = defaultdict(Counter)
    classes: dict[str, dict[str, Any]] = {}
    for record in records:
        character = record["char"]
        doc = document_id(record["image_path"], data_root)
        documents[doc][character] += 1
        if character in classes:
            representative = classes[character]
            if (record["components"], record["slot_positions"]) != (
                representative["components"], representative["slot_positions"]
            ):
                raise ValueError(f"Inconsistent class decomposition: {character!r}")
        else:
            classes[character] = record
    return dict(documents), classes


def metadata_status(root: Path, doc: str) -> str:
    book = root / doc
    expected_csv = f"{doc}_coordinate.csv"
    known_names = {"characters", "images", expected_csv}
    extra = sorted(path.name for path in book.iterdir() if path.name not in known_names)
    coordinate = book / expected_csv
    if not coordinate.is_file():
        return "未確認: coordinate.csvなし"
    with coordinate.open("r", encoding="utf-8-sig", newline="") as handle:
        fields = next(csv.reader(handle), [])
    expected_fields = {"Unicode", "Image", "X", "Y", "Block ID", "Char ID", "Width", "Height"}
    if set(fields) != expected_fields or extra:
        return "未確認: 未対応の列または文書直下のファイルあり"
    return "データセット内に無し（文書直下と座標CSV列のみ確認）"


def document_statistics(documents: dict[str, Counter[str]], root: Path) -> list[dict[str, Any]]:
    total = sum(documents.values(), Counter())
    rows = []
    for doc, counts in sorted(documents.items()):
        overlapping = {character for character, count in counts.items() if total[character] > count}
        unknown = set(counts) - overlapping
        samples = sum(counts.values())
        status = metadata_status(root, doc)
        rows.append({
            "document_id": doc, "samples": samples, "classes_all": len(counts),
            "classes_kanji": sum(is_kanji(char) for char in counts),
            "year": status, "author": status, "genre": status,
            "codh_url": f"https://codh.rois.ac.jp/char-shape/book/{doc}/",
            "overlap_class_rate": len(overlapping) / len(counts) if counts else "",
            "overlap_sample_rate": sum(counts[c] for c in overlapping) / samples if samples else "",
            "document_only_classes": len(unknown),
            "document_only_samples": sum(counts[c] for c in unknown),
            "remaining_samples": sum(total.values()) - samples,
            "remaining_classes": len(total) - len(unknown),
        })
    return rows


def aggregate_excluding(
    documents: dict[str, Counter[str]], excluded: Iterable[str]
) -> Counter[str]:
    excluded_set = set(excluded)
    missing = excluded_set - documents.keys()
    if missing:
        raise ValueError(f"Unknown document IDs: {', '.join(sorted(missing))}")
    counts = sum((counts for doc, counts in documents.items() if doc not in excluded_set), Counter())
    if not counts:
        raise ValueError("No samples remain after document exclusions.")
    return counts


def held_out_count(count: int, ratio: float) -> int:
    if not 0 <= ratio < 1:
        raise ValueError("seen_test_ratio must satisfy 0 <= ratio < 1.")
    held = int(count * ratio)
    if ratio > 0 and count > 1:
        held = max(1, held)
    return min(held, max(0, count - 1))


def frequency_split(
    counts: Counter[str], known_kanji: int
) -> tuple[list[str], list[str], list[str]]:
    kanji = sorted((c for c in counts if is_kanji(c)), key=lambda c: (-counts[c], ord(c)))
    if not 0 <= known_kanji <= len(kanji):
        raise ValueError("known_kanji outside available range")
    non_kanji = sorted((c for c in counts if not is_kanji(c)), key=ord)
    remaining = kanji[known_kanji:]
    return non_kanji + kanji[:known_kanji], remaining[1::2], remaining[::2]


def partition_metrics(
    counts: Counter[str], classes: dict[str, dict[str, Any]], ratio: float,
    known: list[str], validation: list[str], unseen: list[str],
) -> dict[str, Any]:
    train_components = {part for c in known for part in classes[c]["components"]}
    train_positions = {
        (part, position) for c in known
        for part, position in zip(classes[c]["components"], classes[c]["slot_positions"])
    }
    unseen_components = {part for c in unseen for part in classes[c]["components"]}
    labels: Counter[str] = Counter()
    for c in unseen:
        labels.update({
            label: amount * counts[c]
            for label, amount in Counter(classify_slot_positions(
                classes[c]["components"], classes[c]["slot_positions"],
                train_components, train_positions,
            )).items()
        })
    slots = sum(labels.values())
    return {
        "known_classes_all": len(known), "known_classes_kanji": sum(is_kanji(c) for c in known),
        "known_train_samples_all": sum(counts[c] - held_out_count(counts[c], ratio) for c in known),
        "known_train_samples_kanji": sum(counts[c] - held_out_count(counts[c], ratio) for c in known if is_kanji(c)),
        "test_seen_samples": sum(held_out_count(counts[c], ratio) for c in known),
        "validation_classes": len(validation), "validation_samples": sum(counts[c] for c in validation),
        "unseen_classes": len(unseen), "unseen_samples": sum(counts[c] for c in unseen),
        "unseen_unique_components": len(unseen_components),
        "covered_unique_components": len(unseen_components & train_components),
        "component_type_coverage": len(unseen_components & train_components) / len(unseen_components) if unseen_components else "",
        "unseen_slots_weighted": slots,
        "covered_slots_weighted": slots - labels["component_unknown"],
        "component_slot_coverage": (slots - labels["component_unknown"]) / slots if slots else "",
        "position_novel_slots_weighted": labels["position_novel"],
        "position_novel_rate": labels["position_novel"] / slots if slots else "",
    }


def scenario_rows(
    counts: Counter[str], classes: dict[str, dict[str, Any]], ratio: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kanji = sorted((c for c in counts if is_kanji(c)), key=lambda c: (-counts[c], ord(c)))
    non_kanji = [c for c in counts if not is_kanji(c)]
    running = sum(counts[c] - held_out_count(counts[c], ratio) for c in non_kanji)
    train_sizes = [running]
    for char in kanji:
        running += counts[char] - held_out_count(counts[char], ratio)
        train_sizes.append(running)
    sample_k = min(range(len(train_sizes)), key=lambda k: (abs(train_sizes[k] - BASELINE_TRAIN_SAMPLES), k))
    target_80 = BASELINE_CLASSES * 8 // 10
    target_90 = BASELINE_CLASSES * 9 // 10
    proposals = [
        ("samples", sample_k, None),
        ("classes_100pct", max(0, min(len(kanji), BASELINE_CLASSES - len(non_kanji))), BASELINE_CLASSES),
        ("classes_80pct", max(0, min(len(kanji), target_80 - len(non_kanji))), target_80),
        ("classes_90pct", max(0, min(len(kanji), target_90 - len(non_kanji))), target_90),
    ]
    rows: list[dict[str, Any]] = []
    assignments: list[dict[str, Any]] = []
    for name, k, target in proposals:
        known, validation, unseen = frequency_split(counts, k)
        row: dict[str, Any] = {
            "scenario": name, "target_known_classes_all": target if target is not None else "",
            "target_train_samples": BASELINE_TRAIN_SAMPLES if target is None else "",
            "target_reached": (len(known) == target) if target is not None else "",
            **partition_metrics(counts, classes, ratio, known, validation, unseen),
        }
        rows.append(row)
        for group, chars in (("known", known), ("validation", validation), ("unseen", unseen)):
            assignments.extend({
                "scenario": name, "split": group, "character": c, "codepoint": codepoint(c),
                "kanji": is_kanji(c), "samples": counts[c],
            } for c in chars)
    return rows, assignments


def baseline_rows(splits: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for split, records in splits.items():
        chars = {record["char"] for record in records}
        expected = BASELINE.get(split)
        rows.append({
            "split": split, "classes_all": len(chars), "classes_kanji": sum(is_kanji(c) for c in chars),
            "samples_all": len(records), "samples_kanji": sum(is_kanji(record["char"]) for record in records),
            "reference_classes_all": expected[0] if expected else "",
            "reference_samples_all": expected[1] if expected else "",
        })
    return rows


def load_variants(joyo_path: Path, unihan_path: Path) -> dict[tuple[str, str], set[str]]:
    variants: dict[tuple[str, str], set[str]] = defaultdict(set)
    payload = json.loads(joyo_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Joyo JSON must contain a list.")
    for entry in payload:
        kanji = entry["漢字"]
        source, old = kanji["通用字体"], kanji.get("康熙字典体")
        if not isinstance(source, str) or len(source) != 1:
            raise ValueError(f"Invalid Joyo source: {source!r}")
        if old:
            targets = [char for char in old if is_kanji(char)]
            if not targets or any(not is_kanji(c) and c not in "（）()、・ " for c in old):
                raise ValueError(f"Unrecognized Joyo variant field: {old!r}")
            for target in targets:
                variants[source, target].add("joyo_kangxi")
    with zipfile.ZipFile(unihan_path) as archive:
        with archive.open("Unihan_Variants.txt") as handle:
            for raw in handle:
                line = raw.decode("utf-8").strip()
                if not line or line.startswith("#"):
                    continue
                fields = line.split("\t")
                if len(fields) != 3:
                    raise ValueError(f"Invalid Unihan row: {line!r}")
                origin, prop, values = fields
                if prop not in {"kJapaneseOldVariant", "kJapaneseNewVariant", "kZVariant", "kSemanticVariant"}:
                    continue
                source = chr(int(origin[2:], 16))
                for value in re.findall(r"U\+([0-9A-Fa-f]{4,6})", values):
                    target = chr(int(value, 16))
                    if prop == "kJapaneseNewVariant":
                        variants[target, source].add(prop)
                    else:
                        variants[source, target].add(prop)
    return dict(variants)


def validate_variant_inputs(joyo_path: Path, unihan_path: Path, variants: dict[tuple[str, str], set[str]]) -> None:
    payload = json.loads(joyo_path.read_text(encoding="utf-8"))
    joyo_sources = {source for (source, _), origins in variants.items() if "joyo_kangxi" in origins}
    if len(payload) != 2136 or len(joyo_sources) != 362:
        raise ValueError("Joyo input must be the complete pinned table (2136 entries, 362 variant sources).")
    with zipfile.ZipFile(unihan_path) as archive:
        with archive.open("Unihan_Variants.txt") as handle:
            header = [handle.readline().decode("utf-8").strip() for _ in range(10)]
    if "# Unicode Version 18.0.0" not in header:
        raise ValueError("Unihan input must be the Unicode 18.0.0 Unihan.zip.")
    properties = set().union(*variants.values())
    required = {"kJapaneseOldVariant", "kJapaneseNewVariant", "kZVariant", "kSemanticVariant"}
    if not required <= properties:
        raise ValueError(f"Unihan variant input is incomplete; missing: {sorted(required - properties)}")


def variant_reports(
    variants: dict[tuple[str, str], set[str]], counts: Counter[str],
    classes: dict[str, dict[str, Any]], parsed_ids: dict[str, IDSNode],
    eligible: set[str], max_depth: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    directed = {"joyo_kangxi", "kJapaneseOldVariant", "kJapaneseNewVariant"}
    by_source: dict[str, set[str]] = defaultdict(set)
    for (source, target), origins in variants.items():
        if origins & directed:
            by_source[source].add(target)
    reverse = _reverse_subtree_index(parsed_ids, eligible)
    changes: Counter[str] = Counter()
    before: Counter[str] = Counter()
    for char, count in counts.items():
        for component in classes[char]["components"]:
            before[component] += count
    rows = []
    for (source, target), origins in sorted(variants.items(), key=lambda item: (ord(item[0][0]), ord(item[0][1]))):
        if source not in counts:
            continue
        direction = bool(origins & directed)
        chosen = direction and by_source[source] == {target}
        status = "direction_unspecified"
        new_components: list[str] = []
        if direction and not chosen:
            status = "ambiguous_multiple_targets"
        elif chosen:
            tree, resolved = resolve_effective_tree(
                parsed_ids.get(target, IDSNode(target)), 1, max_depth, eligible, parsed_ids, reverse
            )
            if resolved:
                _, new_components = tree_to_skeleton_components(tree)
                status = "applied_ids" if target in parsed_ids else "applied_terminal"
                for component in classes[source]["components"]:
                    changes[component] -= counts[source]
                for component in new_components:
                    changes[component] += counts[source]
            else:
                status = "unresolved"
        rows.append({
            "source": source, "source_codepoint": codepoint(source), "target": target,
            "target_codepoint": codepoint(target), "source_samples": counts[source],
            "target_samples": counts.get(target, 0), "target_in_dataset": target in counts,
            "sources": ";".join(sorted(origins)), "directed_old_form": direction,
            "simulation_status": status,
            "original_components": " ".join(classes[source]["components"]),
            "simulated_components": " ".join(new_components),
        })
    component_rows = [{
        "component": component, "before_slots": before[component],
        "after_slots": before[component] + changes[component], "delta_slots": changes[component],
    } for component in sorted(changes, key=lambda c: (-abs(changes[c]), c)) if changes[component]]
    return rows, component_rows


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if fields is None:
        if not rows:
            raise ValueError(f"CSV fields required for empty output: {path}")
        fields = list(rows[0])
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col, "")).replace("|", "\\|") for col in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="集計のみ。学習・評価は実行しません。")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--joyo-json", type=Path, required=True)
    parser.add_argument("--unihan-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exclude-document", action="append", default=[])
    args = parser.parse_args()
    for path in (args.config, args.joyo_json, args.unihan_zip):
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists; choose a new directory: {args.output_dir}")
    config = load_config(args.config.resolve())
    data, experiment = config["data"], config["experiment"]
    if experiment.get("max_classes") is not None or experiment.get("max_samples_per_class") is not None:
        raise ValueError("Survey requires max_classes and max_samples_per_class to be null.")
    root = resolve_path(data["root"])
    ids_files = [resolve_path(path) for path in data["ids_files"]]
    codes = resolve_path(data["radical_codes"])
    metadata = resolve_path(data["render_metadata"])
    image_root = resolve_path(data["image_root"])
    ratio = float(experiment.get("seen_test_ratio", 0.1))
    if str(experiment.get("split")) != "unseen_character_gzsl" or ratio != 0.1:
        raise ValueError("Use an unseen_character_gzsl config with seen_test_ratio=0.1.")
    variants = load_variants(args.joyo_json, args.unihan_zip)
    validate_variant_inputs(args.joyo_json, args.unihan_zip, variants)
    records, _, pipeline_summary = prepare_class_records(
        root, ids_files, codes, metadata, image_root, int(data["max_ids_depth"]),
        None, None, int(experiment["seed"]),
    )
    documents, classes = collect_counts(records, root)
    for book in root.iterdir():
        if book.is_dir() and (book / "characters").is_dir():
            documents.setdefault(book.name, Counter())
    counts = aggregate_excluding(documents, args.exclude_document)
    document_rows = document_statistics(documents, root)
    splits = split_records(records, float(experiment["train_ratio"]), float(experiment["validation_ratio"]),
                           int(experiment["seed"]), "unseen_character_gzsl", ratio)
    old_rows = baseline_rows(splits)
    del splits, records
    scenarios, assignments = scenario_rows(counts, classes, ratio)
    frequency_rows = [{
        "rank": rank, "character": c, "codepoint": codepoint(c),
        "kanji": is_kanji(c), "samples": counts[c],
    } for rank, c in enumerate(sorted(counts, key=lambda c: (-counts[c], ord(c))), 1)]
    ids_by_character = merge_ids_entries(read_ids_entries(ids_files))
    parsed_ids: dict[str, IDSNode] = {}
    for character, expression in ids_by_character.items():
        try:
            parsed_ids[character] = parse_ids_expression(expression)
        except ValueError:
            continue
    eligible = load_eligible_leaves(codes, metadata, image_root)
    variant_rows, component_rows = variant_reports(variants, counts, classes, parsed_ids, eligible, int(data["max_ids_depth"]))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for filename, rows, fields in (
        ("documents.csv", document_rows, None),
        ("class_frequency.csv", frequency_rows, None),
        ("baseline.csv", old_rows, None),
        ("scenarios.csv", scenarios, None),
        ("scenario_assignments.csv", assignments, None),
        ("variants.csv", variant_rows, ["source", "source_codepoint", "target", "target_codepoint", "source_samples",
                                      "target_samples", "target_in_dataset", "sources", "directed_old_form",
                                      "simulation_status", "original_components", "simulated_components"]),
        ("variants_both_present.csv", [row for row in variant_rows if row["target_in_dataset"]],
         ["source", "source_codepoint", "target", "target_codepoint", "source_samples", "target_samples",
          "target_in_dataset", "sources", "directed_old_form", "simulation_status", "original_components", "simulated_components"]),
        ("component_changes.csv", component_rows, ["component", "before_slots", "after_slots", "delta_slots"]),
    ):
        write_csv(args.output_dir / filename, rows, fields)
    example_sources = sorted(variants.get(("浜", "濱"), set()))
    status_counts = Counter(row["simulation_status"] for row in variant_rows)
    report = f"""# 新分割設計の事前調査

学習・モデル評価は実施していない。`prepare_class_records` がIDSとeligible leavesで解決した画像のみが対象。
読込結果: {json.dumps(pipeline_summary, ensure_ascii=False)}。
漢字はUnicode CJK統合・互換漢字のブロックで判定し、〇・仮名・記号は非漢字とする（既存評価のhas_idsとは異なる）。
文書統計・旧分割再現は除外前の全データ。頻度・比較案・異体字試算は除外後（除外ID: {', '.join(args.exclude_document) or 'なし'}）。
クラス頻度同率はコードポイント昇順。既知の非漢字を含めたクラス数を目標とし、未達の場合はtarget_reachedをfalseにする。
未知候補は頻度降順の奇数番を未知、偶数番を検証とする。既知test_seenは既存分割と同じクラスごとの切捨て・最低1枚・学習最低1枚。
部品種類カバレッジの分母は未知クラスの異なる部品、スロットとposition_novelは画像数で重み付けし、全未知スロットを分母とする。
旧分割は指定設定・現在のデータによる再現値と指示書の固定参考値を並記する。

## 文書別統計・単独除外
メタデータは文書直下と座標CSVの列のみを確認し、未知のファイルや列は未確認とする。CODHリンク先で書誌情報を確認できる場合がある。
{markdown_table(document_rows, ['document_id', 'samples', 'classes_all', 'classes_kanji', 'overlap_class_rate', 'overlap_sample_rate', 'document_only_classes', 'document_only_samples', 'remaining_samples', 'remaining_classes', 'year', 'codh_url'])}

## 旧分割
{markdown_table(old_rows, ['split', 'classes_all', 'classes_kanji', 'samples_all', 'samples_kanji', 'reference_classes_all', 'reference_samples_all'])}

## 比較案
{markdown_table(scenarios, ['scenario', 'target_reached', 'known_classes_all', 'known_classes_kanji', 'known_train_samples_all', 'known_train_samples_kanji', 'validation_classes', 'validation_samples', 'unseen_classes', 'unseen_samples', 'component_type_coverage', 'component_slot_coverage', 'position_novel_rate'])}

## 異体字
常用表は通用字体→康熙字典体、UnihanのkJapaneseOldVariantと逆向きのkJapaneseNewVariantは方向付き。
kZVariantとkSemanticVariantは方向不明の候補であり、自動差替えしない。
方向付きの旧字体候補が一つだけでeligible leavesに解決できる場合だけ仮想差替えし、複数候補・未解決は除外する。
IDS未定義でも対象字がeligibleなら終端として扱う。成分差は画像数重み付きスロット数であり、実データは変更しない。
差替え状態別候補数: {dict(status_counts)}。浜→濱の出典: {', '.join(example_sources) or '入力表に該当なし'}。
常用表の角括弧付き許容字体5字は使用する機械可読整理版ではテキスト化されていない。

| component | before_slots | after_slots | delta_slots |
| --- | --- | --- | --- |
""" + "\n".join(f"| {r['component']} | {r['before_slots']} | {r['after_slots']} | {r['delta_slots']} |" for r in component_rows[:20]) + f"""

## 入力・出典
- 設定: `{args.config.resolve()}`、SHA-256 `{file_hash(args.config)}`。seed `{experiment['seed']}`、train_ratio `{experiment['train_ratio']}`、validation_ratio `{experiment['validation_ratio']}`、seen_test_ratio `{ratio}`。
- IDS: {', '.join(f'`{path}`' for path in ids_files)}。max_ids_depth `{data['max_ids_depth']}`。
- 64次元 glyph dictionary: `{codes}`、描画メタデータ: `{metadata}`、画像ルート: `{image_root}`。モデル重みは使用しない。
- 常用漢字表: [文化庁原典](https://www.bunka.go.jp/seisaku/bunkashingikai/kokugo/kokugo/kokugo_45/pdf/jouyoukanjihyou_h22.pdf)、[機械可読整理版・固定コミット]({JOYO_URL})、[CC0-1.0](https://github.com/mimneko/kanji-data)。入力 `{args.joyo_json.resolve()}` SHA-256 `{file_hash(args.joyo_json)}`。
- [Unihan 18.0.0]({UNIHAN_URL})、[Unicode License V3](https://www.unicode.org/license.txt)。入力 `{args.unihan_zip.resolve()}` SHA-256 `{file_hash(args.unihan_zip)}`。日本語新旧字プロパティは暫定。
- データセット: [CODH文書一覧](https://codh.rois.ac.jp/char-shape/book/)、データルート `{root}`。
- 詳細は同フォルダのCSV参照。
"""
    (args.output_dir / "summary.md").write_text(report, encoding="utf-8")
    print(f"Survey results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
