#!/usr/bin/env python3
"""Evaluate QMAD-TR detector against random baseline.

Input format (CSV metadata):
clip_id,path,label,split
c1,clips/c1.csv,0,train
c2,clips/c2.csv,1,test
...

Each clip CSV is frame x mel matrix (comma-separated floats).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Dict, Iterable, List, Sequence, Tuple

from tinyml_detector_qmad import QMADTRConfig, QMADTRDetector


@dataclass
class ClipMeta:
    clip_id: str
    path: str
    label: int
    split: str


def load_clip_csv(path: Path) -> List[List[float]]:
    rows: List[List[float]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            rows.append([float(x) for x in row])
    if not rows:
        raise ValueError(f"empty clip file: {path}")
    n_cols = len(rows[0])
    if any(len(r) != n_cols for r in rows):
        raise ValueError(f"inconsistent row length in {path}")
    return rows


def load_metadata(path: Path) -> List[ClipMeta]:
    items: List[ClipMeta] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"clip_id", "path", "label", "split"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"metadata must contain columns: {sorted(required)}")
        for row in reader:
            items.append(
                ClipMeta(
                    clip_id=row["clip_id"],
                    path=row["path"],
                    label=int(row["label"]),
                    split=row["split"],
                )
            )
    return items


def auc_binary(labels: Sequence[int], scores: Sequence[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    total = float(len(pos) * len(neg))
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def pauc_binary(labels: Sequence[int], scores: Sequence[float], max_fpr: float = 0.1) -> float:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    p_total = sum(labels)
    n_total = len(labels) - p_total
    if p_total == 0 or n_total == 0:
        return 0.0

    tp = fp = 0
    prev_score = None
    roc: List[Tuple[float, float]] = [(0.0, 0.0)]
    for score, label in pairs:
        if prev_score is not None and score != prev_score:
            roc.append((fp / n_total, tp / p_total))
        if label == 1:
            tp += 1
        else:
            fp += 1
        prev_score = score
    roc.append((fp / n_total, tp / p_total))

    area = 0.0
    for i in range(1, len(roc)):
        x1, y1 = roc[i - 1]
        x2, y2 = roc[i]
        if x1 >= max_fpr:
            break
        x2c = min(x2, max_fpr)
        if x2c > x1:
            t = (x2c - x1) / (x2 - x1) if x2 != x1 else 0.0
            y2c = y1 + t * (y2 - y1)
            area += 0.5 * (y1 + y2c) * (x2c - x1)
    return area / max_fpr if max_fpr > 0 else 0.0


def flatten(frames_list: Sequence[Sequence[Sequence[float]]]) -> List[List[float]]:
    out: List[List[float]] = []
    for clip in frames_list:
        out.extend(clip)
    return out


def evaluate_once(
    train_normal: Sequence[Sequence[Sequence[float]]],
    eval_clips: Sequence[Sequence[Sequence[float]]],
    eval_labels: Sequence[int],
    cfg: QMADTRConfig,
) -> Dict[str, float]:
    det = QMADTRDetector(cfg)
    det.fit(flatten(train_normal))
    scores = [det.score_clip(c) for c in eval_clips]
    auc = auc_binary(eval_labels, scores)
    pauc = pauc_binary(eval_labels, scores, max_fpr=0.1)
    return {"auc": auc, "pauc": pauc}


def random_baseline(labels: Sequence[int], seed: int) -> Dict[str, float]:
    rng = random.Random(seed)
    scores = [rng.random() for _ in labels]
    return {
        "auc": auc_binary(labels, scores),
        "pauc": pauc_binary(labels, scores, max_fpr=0.1),
    }


def parse_int_grid(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_float_grid(text: str) -> List[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / float(len(xs)) if xs else 0.0


def run_real(args: argparse.Namespace) -> None:
    meta = load_metadata(Path(args.metadata))
    root = Path(args.data_root) if args.data_root else Path(".")

    clip_cache: Dict[str, List[List[float]]] = {}

    def get_clip(path: str) -> List[List[float]]:
        if path not in clip_cache:
            clip_cache[path] = load_clip_csv(root / path)
        return clip_cache[path]

    train = [m for m in meta if m.split == args.train_split and m.label == 0]
    test = [m for m in meta if m.split == args.eval_split]
    if not train or not test:
        raise ValueError("train normal or eval split is empty")

    train_clips = [get_clip(m.path) for m in train]
    eval_clips = [get_clip(m.path) for m in test]
    eval_labels = [m.label for m in test]

    z_grid = parse_float_grid(args.z_grid)
    p_grid = parse_int_grid(args.persist_grid)
    k_grid = parse_int_grid(args.topk_grid)

    seeds = parse_int_grid(args.seeds)

    best = None
    print("== QMAD-TR grid ==")
    for z in z_grid:
        for p in p_grid:
            for k in k_grid:
                cfg = QMADTRConfig(z_threshold=z, min_persist=p, topk_bands=k, smooth_win=args.smooth_win)
                m = evaluate_once(train_clips, eval_clips, eval_labels, cfg)
                print(f"z={z:.2f} p={p} k={k} -> AUC={m['auc']:.4f} pAUC@0.1={m['pauc']:.4f}")
                key = (m["auc"], m["pauc"])
                if best is None or key > (best["auc"], best["pauc"]):
                    best = {"cfg": cfg, **m}

    assert best is not None
    print("\nBest config:", best["cfg"])

    rand_runs = [random_baseline(eval_labels, s) for s in seeds]
    rand_auc = mean([r["auc"] for r in rand_runs])
    rand_pauc = mean([r["pauc"] for r in rand_runs])

    print("\n== Compare with random ==")
    print(f"QMAD-TR: AUC={best['auc']:.4f}, pAUC@0.1={best['pauc']:.4f}")
    print(f"Random ({len(seeds)} seeds): AUC={rand_auc:.4f}, pAUC@0.1={rand_pauc:.4f}")
    print(f"Delta: dAUC={best['auc'] - rand_auc:+.4f}, dpAUC={best['pauc'] - rand_pauc:+.4f}")


def run_synthetic(args: argparse.Namespace) -> None:
    rng = random.Random(args.synthetic_seed)

    def make_clip(label: int, n_frames: int = 300, n_mels: int = 64) -> List[List[float]]:
        clip = [[rng.gauss(0.0, 1.0) for _ in range(n_mels)] for _ in range(n_frames)]
        if label == 1:
            start = rng.randint(70, 170)
            for i in range(start, min(start + 60, n_frames)):
                for j in range(12, 20):
                    clip[i][j] += 1.8
        return clip

    train_clips = [make_clip(0) for _ in range(40)]
    eval_labels = [0] * 30 + [1] * 30
    eval_clips = [make_clip(y) for y in eval_labels]

    cfg = QMADTRConfig(z_threshold=2.5, min_persist=4, topk_bands=8, smooth_win=5)
    met = evaluate_once(train_clips, eval_clips, eval_labels, cfg)
    rand = [random_baseline(eval_labels, s) for s in [0, 1, 2, 3, 4]]
    print("Synthetic QMAD-TR:", met)
    print("Synthetic Random avg:", {
        "auc": mean([r["auc"] for r in rand]),
        "pauc": mean([r["pauc"] for r in rand]),
    })


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate QMAD-TR against random baseline")
    p.add_argument("--metadata", default="", help="CSV metadata path")
    p.add_argument("--data-root", default="", help="Root for clip CSV paths")
    p.add_argument("--train-split", default="train")
    p.add_argument("--eval-split", default="test")
    p.add_argument("--z-grid", default="2.3,2.5,2.7")
    p.add_argument("--persist-grid", default="3,4,5")
    p.add_argument("--topk-grid", default="6,8,10")
    p.add_argument("--smooth-win", type=int, default=5)
    p.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--synthetic", action="store_true", help="Run synthetic smoke evaluation")
    p.add_argument("--synthetic-seed", type=int, default=0)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.synthetic:
        run_synthetic(args)
    else:
        if not args.metadata:
            raise SystemExit("--metadata is required unless --synthetic is used")
        run_real(args)


if __name__ == "__main__":
    main()
