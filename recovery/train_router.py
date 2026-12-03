"""Tune a Tiny GPT intent head on synthetic Chinese and English requests."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import model as gpt
from recovery.router import (
    CHECKPOINT, LABELS, SPECIAL, encode_inputs, intent_logits, normalize, pool_logits,
    rating_weights, topic_cue,
)
from scaffold import build_model, load_checkpoint, parameter_arrays, save_checkpoint


HERE = Path(__file__).resolve().parent
DATA = HERE / "data/intents.txt"
BASE = HERE.parent / "skills/tiny-gpt-shakespeare/assets/shakespeare.npz"
CONFIGS = (
    ("scratch-0.002", False, 0.002),
    ("transfer-0.0005", True, 0.0005),
    ("transfer-0.0015", True, 0.0015),
)


def read_dataset(path):
    splits = {name: [] for name in ("train", "validation", "test")}
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        text = normalize(line)
        if not text:
            continue
        if text.startswith("[") and text.endswith("]"):
            split, label = text[1:-1].split(":")
        else:
            if text in seen:
                raise ValueError(f"duplicate labeled example: {text}")
            splits[split].append((text, LABELS.index(label)))
            seen.add(text)
    return splits


def augment_training(rows, rng):
    """Add topic-independent context to training examples only."""
    examples = []
    chinese = ("", "您好，", "我在康复期间，", "请问，")
    english = ("", "Hi, ", "During my recovery, ", "Please, ")
    for text, label in rows:
        examples.append((text, label))
        prefixes = english if text.isascii() else chinese
        for prefix in rng.permutation(prefixes[1:]):
            examples.append((prefix + text, label))
    return examples


def initialize(base, base_meta, vocab, config, transfer, seed):
    params = build_model(len(vocab), **config, rng=np.random.default_rng(seed), dtype=np.float32)
    if transfer:
        base_weights = dict(parameter_arrays(base))
        for name, weight in parameter_arrays(params):
            if name.startswith(("blocks.", "ln_f.", "pos_emb")):
                weight[:] = base_weights[name]
        old_ids = gpt.build_stoi(base_meta["vocab"])
        for idx, char in enumerate(vocab):
            if char in old_ids:
                params["tok_emb"][idx] = base["tok_emb"][old_ids[char]]
    return params


def evaluate(params, rows, stoi):
    predictions = []
    for start in range(0, len(rows), 16):
        texts, _ = zip(*rows[start:start + 16])
        ids, last = encode_inputs(texts, stoi, params["block_size"])
        predictions.append(intent_logits(params, ids, last))
    logits = np.concatenate(predictions)
    targets = np.array([label for _, label in rows])
    probs = gpt.stable_softmax_2d_rowwise(logits)
    return gpt.logits_loss(logits, targets), targets, probs


def fit(params, rows, validation, stoi, peak_lr, steps, seed):
    rng = np.random.default_rng(seed)
    optimizer = gpt.Adam(params)
    warmup = min(30, max(1, steps // 10))
    history = []
    best_loss, best_step, best = float("inf"), 0, None
    losses = []
    for step in range(1, steps + 1):
        batch = [rows[index] for index in rng.integers(len(rows), size=16)]
        texts, labels = zip(*batch)
        ids, last = encode_inputs(texts, stoi, params["block_size"])
        logits, cache = gpt.full_model_forward(ids, params)
        weights = rating_weights(last, ids.shape[1])
        loss, gradient = gpt.logits_loss(pool_logits(logits, weights), np.array(labels), gradient=True)
        d_logits = weights[..., None] * gradient[:, None, :]
        grads = gpt.full_model_backward(d_logits, cache, params)
        if step <= warmup:
            lr = peak_lr * step / warmup
        else:
            progress = (step - warmup) / (steps - warmup)
            lr = peak_lr * (0.1 + 0.45 * (1 + np.cos(np.pi * progress)))
        optimizer.step(grads, lr)
        losses.append(loss)

        if step % 25 and step != steps:
            continue
        nll, targets, probs = evaluate(params, validation, stoi)
        if not np.isfinite(nll):
            raise FloatingPointError(f"non-finite validation loss at step {step}")
        accuracy = float(np.mean(probs.argmax(axis=1) == targets))
        history.append((step, float(np.mean(losses)), nll, accuracy))
        losses.clear()
        if nll < best_loss:
            best_loss, best_step = nll, step
            best = {name: weights.copy() for name, weights in parameter_arrays(params)}
    for name, weight in parameter_arrays(params):
        weight[:] = best[name]
    return best_loss, best_step, history


def matching_cues(rows, probs, context):
    return np.array([
        topic_cue(text, context) == LABELS[prediction]
        for (text, _), prediction in zip(rows, probs.argmax(axis=1))
    ])


def metrics(nll, targets, probs, threshold, cues):
    predictions = probs.argmax(axis=1)
    accepted = cues & (probs.max(axis=1) >= threshold)
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    np.add.at(confusion, (targets, predictions), 1)
    totals = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * confusion.diagonal(), totals, out=np.zeros(len(LABELS)), where=totals != 0)
    return {
        "nll": nll,
        "accuracy": float(np.mean(predictions == targets)),
        "macro_f1": float(f1.mean()),
        "accepted": int(accepted.sum()),
        "examples": len(targets),
        "accepted_accuracy": float(np.mean(predictions[accepted] == targets[accepted])) if accepted.any() else None,
        "out_of_scope_auto_routed": int(np.sum(accepted & (targets == LABELS.index("other")))),
        "confusion": confusion.tolist(),
    }


def select_threshold(targets, probs, cues):
    """Choose validation coverage subject to an accuracy floor and minimum count."""
    for threshold in (0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99):
        accepted = cues & (probs.max(axis=1) >= threshold)
        if accepted.sum() >= 8 and np.mean(probs.argmax(axis=1)[accepted] == targets[accepted]) >= 0.90:
            return threshold
    return 1.01  # Require manual topic selection when confidence is unhelpful.


def train(args):
    splits = read_dataset(args.dataset)
    rows = augment_training(splits["train"], np.random.default_rng(args.seed))
    vocab = [*SPECIAL, *sorted(set("".join(normalize(text) for text, _ in rows)) - set(SPECIAL))]
    stoi = gpt.build_stoi(vocab)
    base, base_meta = load_checkpoint(args.base)
    config = {**base_meta["model"], "output_size": len(LABELS)}
    best = None
    trials = []
    args.history.parent.mkdir(parents=True, exist_ok=True)

    with args.history.open("w", newline="", encoding="utf-8") as file:
        history = csv.writer(file)
        history.writerow(("trial", "step", "train_nll", "validation_nll", "validation_accuracy"))
        for name, transfer, rate in CONFIGS:
            params = initialize(base, base_meta, vocab, config, transfer, args.seed)
            print(f"Training {name}", flush=True)
            val_loss, step, curve = fit(params, rows, splits["validation"], stoi, rate, args.steps, args.seed + 1)
            history.writerows((name, *row) for row in curve)
            file.flush()
            trials.append({"name": name, "transferred": transfer, "peak_lr": rate,
                           "best_step": step, "validation_nll": val_loss})
            if best is None or val_loss < best[0]:
                best = val_loss, name, step, params
            print(f"{name}: best step {step}, val NLL {val_loss:.4f}", flush=True)

    _, name, step, params = best
    val_loss, val_targets, val_probs = evaluate(params, splits["validation"], stoi)
    val_cues = matching_cues(splits["validation"], val_probs, config["block_size"])
    threshold = select_threshold(val_targets, val_probs, val_cues)
    test_loss, test_targets, test_probs = evaluate(params, splits["test"], stoi)
    test_cues = matching_cues(splits["test"], test_probs, config["block_size"])
    result = {
        "selected_trial": name,
        "selected_step": step,
        "decision_threshold": threshold,
        "settings": {"seed": args.seed, "steps_per_trial": args.steps, "batch": 16, "context": config["block_size"]},
        "parameters": sum(array.size for _, array in parameter_arrays(params)),
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
        "examples": {name: len(split) for name, split in splits.items()},
        "augmented_training_examples": len(rows),
        "labels": list(LABELS),
        "trials": trials,
        "validation": metrics(val_loss, val_targets, val_probs, threshold, val_cues),
        "development_test": metrics(test_loss, test_targets, test_probs, threshold, test_cues),
    }
    metadata = {
        "format": 1, "task": "recovery_intent", "model": config, "dtype": "float32", "vocab": vocab,
        "labels": list(LABELS), "decision_threshold": threshold, "pooling": "end-and-mean", "training": result,
    }
    save_checkpoint(args.checkpoint, params, metadata)
    args.history.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def evaluate_challenge(args):
    development = read_dataset(args.dataset)
    rows = read_dataset(args.evaluate_challenge)["test"]
    known = {text for split in development.values() for text, _ in split}
    if not rows or any(text in known for text, _ in rows):
        raise ValueError("challenge requires unique held-out examples")
    params, metadata = load_checkpoint(args.checkpoint)
    if metadata.get("task") != "recovery_intent" or metadata.get("pooling") != "end-and-mean":
        raise ValueError("use a checkpoint from the recovery trainer")
    stoi = gpt.build_stoi(metadata["vocab"])
    nll, targets, probs = evaluate(params, rows, stoi)
    cues = matching_cues(rows, probs, params["block_size"])
    result = metrics(nll, targets, probs, metadata["decision_threshold"], cues)
    result["checkpoint_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    result["challenge_sha256"] = hashlib.sha256(args.evaluate_challenge.read_bytes()).hexdigest()
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history", type=Path, default=Path("outputs/recovery-history.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs") / CHECKPOINT.name)
    parser.add_argument("--evaluate-challenge", type=Path, help="score a held-out labeled prompt file")
    args = parser.parse_args()
    if args.steps < 1 or args.seed < 0:
        parser.error("steps must be positive and seed must be non-negative")
    if args.checkpoint.resolve() in {args.base.resolve(), args.dataset.resolve()}:
        parser.error("use a separate output path for the checkpoint")
    if args.evaluate_challenge:
        evaluate_challenge(args)
    else:
        paths = [args.base, args.dataset, args.checkpoint, args.history, args.history.with_suffix(".json")]
        if len({path.resolve() for path in paths}) != len(paths):
            parser.error("use distinct dataset, checkpoint, and history paths")
        train(args)


if __name__ == "__main__":
    main()
