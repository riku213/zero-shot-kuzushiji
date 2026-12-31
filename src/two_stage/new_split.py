from __future__ import annotations

import csv
import io
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.fare_pipeline import merge_ids_entries, read_ids_entries
from src.structured_codebook import IDSNode, ids_to_polish, parse_ids_expression
from src.two_stage.data.pipeline import (
    _operator_depth,
    _reverse_subtree_index,
    load_eligible_leaves,
    resolve_effective_tree,
)
from src.two_stage.experiment import resolve_path
from src.two_stage.pipeline.reconstruct import (
    ReverseIDSIndex,
    tree_to_skeleton_components,
    tree_to_slot_positions,
)
from src.two_stage.split_redesign_survey import (
    aggregate_excluding,
    document_id,
    frequency_split,
    held_out_count,
    is_kanji,
    load_variants,
    partition_metrics,
    validate_variant_inputs,
    variant_reports,
)
from src.two_stage.split_scenarios_3 import select_known_count


def _write_checked_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    content = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8-sig") != content:
            raise ValueError(f"Existing data audit differs; choose a fresh output directory: {path}")
    else:
        with path.open("x", encoding="utf-8-sig", newline="") as handle:
            handle.write(content)


def verify_assignments(
    counts: Counter[str], target: int, reference: Path
) -> tuple[list[str], list[str], list[str]]:
    known, validation, unseen = frequency_split(counts, select_known_count(counts, target))
    actual = {
        character: (group, counts[character])
        for group, chars in (("known", known), ("validation", validation), ("unseen", unseen))
        for character in chars
    }
    with reference.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if int(row["target_unseen_samples"]) == target]
    expected: dict[str, tuple[str, int]] = {}
    for row in rows:
        character = row["character"]
        if character in expected:
            raise ValueError(f"Duplicate character in reference assignments: {character!r}")
        expected[character] = (row["split"], int(row["samples"]))
    if actual != expected:
        different = sorted(set(actual) ^ set(expected), key=ord)
        changed = sorted((c for c in actual.keys() & expected.keys() if actual[c] != expected[c]), key=ord)
        raise ValueError(
            f"Frequency assignments differ from {reference}: "
            f"{len(different)} missing/extra classes, {len(changed)} changed classes."
        )
    return known, validation, unseen


def split_frequency_records(
    by_character: dict[str, list[dict[str, Any]]], known: list[str], validation: list[str],
    unseen: list[str], ratio: float, seed: int,
) -> dict[str, list[dict[str, Any]]]:
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": [], "test_seen": []}
    rng = random.Random(seed)
    for character in sorted(known, key=ord):
        samples = sorted(by_character[character], key=lambda record: record["image_path"])
        rng.shuffle(samples)
        count = held_out_count(len(samples), ratio)
        splits["test_seen"].extend(samples[:count])
        splits["train"].extend(samples[count:])
    for key, chars in (("validation", validation), ("test", unseen)):
        splits[key] = [record for character in chars for record in by_character[character]]
    return splits


def prepare_new_split(
    config: dict[str, Any], records: list[dict[str, Any]], summary: dict[str, Any]
) -> tuple[dict[str, list[dict[str, Any]]], ReverseIDSIndex, dict[str, Any]]:
    data = config["data"]
    experiment = config["experiment"]
    options = experiment["frequency_document_split"]
    root = resolve_path(data["root"])
    excluded = [str(doc) for doc in options["exclude_documents"]]
    if len(excluded) != len(set(excluded)) or not excluded:
        raise ValueError("exclude_documents must be a non-empty list of distinct document IDs.")
    documents: dict[str, Counter[str]] = defaultdict(Counter)
    by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    representatives: dict[str, dict[str, Any]] = {}
    directory_documents: dict[str, str] = {}
    for record in records:
        directory = os.path.dirname(record["image_path"])
        if directory not in directory_documents:
            directory_documents[directory] = document_id(record["image_path"], root)
        doc = directory_documents[directory]
        character = record["char"]
        documents[doc][character] += 1
        by_document[doc].append(record)
        representatives.setdefault(character, record)
    counts = aggregate_excluding(dict(documents), excluded)
    by_character: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc, doc_records in by_document.items():
        if doc not in excluded:
            for record in doc_records:
                by_character[record["char"]].append(record)
    mod3 = options.get("mod3_snapshot")
    if mod3:
        from src.two_stage.mod3_split import load_snapshot, mod3_assignments, save_snapshot

        snapshot = resolve_path(mod3)
        ratio, seed, target = (float(experiment["seen_test_ratio"]), int(experiment["seed"]),
                               int(options["target_unseen_samples"]))
        if snapshot.exists():
            known, validation, unseen, splits = load_snapshot(snapshot, dict(by_character), root, seed, ratio, target)
        else:
            if options.get("mod3_reuse_only", False):
                raise FileNotFoundError(f"G1 split snapshot is required for reuse: {snapshot}")
            known, validation, unseen = mod3_assignments(counts, target)
            splits = split_frequency_records(dict(by_character), known, validation, unseen, ratio, seed)
            save_snapshot(snapshot, dict(by_character), root, known, validation, unseen, splits, seed, ratio, target)
    else:
        known, validation, unseen = verify_assignments(
            counts, int(options["target_unseen_samples"]), resolve_path(options["reference_assignments"])
        )
    all_counts = sum(documents.values(), Counter())
    ids_by_character = merge_ids_entries(read_ids_entries([resolve_path(path) for path in data["ids_files"]]))
    parsed_ids: dict[str, IDSNode] = {}
    for character, expression in ids_by_character.items():
        try:
            parsed_ids[character] = parse_ids_expression(expression)
        except ValueError:
            continue
    eligible = load_eligible_leaves(
        resolve_path(data["radical_codes"]), resolve_path(data["render_metadata"]), resolve_path(data["image_root"])
    )
    joyo, unihan = resolve_path(options["joyo_json"]), resolve_path(options["unihan_zip"])
    variants = load_variants(joyo, unihan)
    validate_variant_inputs(joyo, unihan, variants)
    variant_rows, _ = variant_reports(
        variants, all_counts, representatives, parsed_ids, eligible, int(data["max_ids_depth"])
    )
    applied = [row for row in variant_rows if row["simulation_status"] in {"applied_ids", "applied_terminal"}]
    mapping = {row["source"]: row["target"] for row in applied}
    if len(mapping) != len(applied):
        raise ValueError("Multiple applied old-form targets for one character.")
    reverse_subtrees = _reverse_subtree_index(parsed_ids, eligible)
    trees: dict[str, IDSNode] = {}
    patches: dict[str, dict[str, Any]] = {}
    adaptive = bool(experiment.get("kyujitai_adaptive", False))
    adaptive_targets = {row["source"] for row in applied if row["simulation_status"] == "applied_ids"}
    new_patches: dict[str, dict[str, Any]] = {}
    overlay_rows = []
    for character in sorted(representatives, key=ord):
        target = mapping.get(character, character)
        tree, resolved = resolve_effective_tree(
            parsed_ids.get(target, IDSNode(target)), 1, int(data["max_ids_depth"]),
            eligible, parsed_ids, reverse_subtrees,
        )
        if not resolved:
            raise ValueError(f"Could not resolve converted IDS for {character!r} ({target!r}).")
        if tree.symbol == "⿻" and _operator_depth(tree) == 1:
            if character not in eligible and not (adaptive and character in adaptive_targets):
                raise ValueError(f"Overlay character is not an eligible leaf: {character!r}")
            overlay_rows.append({
                "character": character, "codepoint": f"U+{ord(character):04X}",
                "samples_all_documents": all_counts[character], "samples_after_exclusion": counts[character],
            })
            tree = IDSNode(character)
        skeleton, components = tree_to_skeleton_components(tree)
        trees[character] = tree
        patches[character] = {
            "ids_full": ids_to_polish(tree), "skeleton": skeleton, "components": components,
            "slot_positions": tree_to_slot_positions(tree), "depth": _operator_depth(tree),
            "has_ids": is_kanji(character),
        }
        if adaptive and character in adaptive_targets:
            original = representatives[character]
            new_tree = parse_ids_expression(original["ids_full"])
            if new_tree.symbol == "⿻" and _operator_depth(new_tree) == 1:
                new_tree = IDSNode(character)
            new_skeleton, new_components = tree_to_skeleton_components(new_tree)
            new_patches[character] = {
                "ids_full": ids_to_polish(new_tree), "skeleton": new_skeleton,
                "components": new_components, "slot_positions": tree_to_slot_positions(new_tree),
                "depth": _operator_depth(new_tree), "has_ids": is_kanji(character),
            }
    mapping_rows = [{
        "source": row["source"], "source_codepoint": row["source_codepoint"],
        "target": row["target"], "target_codepoint": row["target_codepoint"],
        "samples_all_documents": all_counts[row["source"]],
        "samples_after_exclusion": counts[row["source"]], "sources": row["sources"],
        "original_ids": representatives[row["source"]]["ids_full"],
        "converted_ids": patches[row["source"]]["ids_full"],
    } for row in applied]
    groups = {c: group for group, chars in (("known", known), ("validation", validation), ("unseen", unseen)) for c in chars}
    collision_rows = []
    for source, target in mapping.items():
        if source in groups and target in groups and groups[source] != groups[target] and patches[source]["ids_full"] == patches[target]["ids_full"]:
            collision_rows.append({
                "source": source, "source_split": groups[source], "source_samples": counts[source],
                "target": target, "target_split": groups[target], "target_samples": counts[target],
                "ids": patches[source]["ids_full"],
                "sample_share_all": (counts[source] + counts[target]) / sum(counts.values()),
            })
    for record in records:
        record.update(patches[record["char"]])
        if adaptive:
            record["old_form"] = patches[record["char"]]
            record["new_form"] = new_patches.get(record["char"], patches[record["char"]])
            record["is_old_form_target"] = record["char"] in adaptive_targets
    if not mod3:
        splits = split_frequency_records(
            dict(by_character), known, validation, unseen,
            float(experiment["seen_test_ratio"]), int(experiment["seed"]),
        )
    unique_by_document: dict[str, list[str]] = {}
    for doc in excluded:
        splits[f"document_{doc}"] = by_document[doc]
        others = set().union(*(set(chars) for other, chars in documents.items() if other != doc))
        unique_by_document[doc] = sorted(set(documents[doc]) - others, key=ord)
    output = resolve_path(experiment["output_dir"])
    _write_checked_csv(output / "old_form_mapping.csv", [
        "source", "source_codepoint", "target", "target_codepoint", "samples_all_documents",
        "samples_after_exclusion", "sources", "original_ids", "converted_ids",
    ], mapping_rows)
    _write_checked_csv(output / "overlay_classes.csv", [
        "character", "codepoint", "samples_all_documents", "samples_after_exclusion",
    ], overlay_rows)
    _write_checked_csv(output / "cross_split_ids_collisions.csv", [
        "source", "source_split", "source_samples", "target", "target_split", "target_samples", "ids", "sample_share_all",
    ], collision_rows)
    summary["new_split"] = {
        "excluded_documents": excluded, "reference_assignments": str(
            resolve_path(mod3 if mod3 else options["reference_assignments"])
        ),
        "assignments_match": True, "old_form_classes": len(mapping),
        "overlay_classes": len(overlay_rows), "overlay_samples_all_documents": sum(r["samples_all_documents"] for r in overlay_rows),
        "cross_split_old_form_collisions": len(collision_rows), "document_unique_characters": unique_by_document,
    }
    if experiment.get("split_statistics", False):
        summary["new_split"]["partition_metrics_old_ids"] = partition_metrics(
            counts, patches, float(experiment["seen_test_ratio"]), known, validation, unseen
        )
    if adaptive:
        candidates: dict[str, list[str]] = defaultdict(list)
        for character, patch in patches.items():
            candidates[patch["ids_full"]].append(character)
            candidates[new_patches.get(character, patch)["ids_full"]].append(character)
        reverse_index = ReverseIDSIndex(candidates)
    else:
        reverse_index = ReverseIDSIndex.from_class_trees(trees)
    return splits, reverse_index, summary
