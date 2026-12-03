"""Train, evaluate, or sample from the NumPy character-level GPT."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

import model as gpt


TOY_CORPUS = (
    "hello world\nthe quick brown fox jumps over the lazy dog\n"
    "tiny gpt learns characters one step at a time\n"
) * 20


def build_model(vocab_size, block_size, d_model=16, n_heads=2, d_ff=32, n_layers=2,
                *, rng=None, dtype=np.float64, output_size=None):
    output_size = vocab_size if output_size is None else output_size
    if min(vocab_size, block_size, d_model, n_heads, d_ff, n_layers, output_size) < 1:
        raise ValueError("model dimensions must be positive")
    rng = np.random if rng is None else rng
    return {
        "tok_emb": rng.standard_normal((vocab_size, d_model)).astype(dtype) * 0.02,
        "pos_emb": rng.standard_normal((block_size, d_model)).astype(dtype) * 0.02,
        "blocks": gpt.stack_transformer_blocks(n_layers, d_model, n_heads, d_ff, rng=rng, dtype=dtype),
        "ln_f": {"gamma": np.ones(d_model, dtype=dtype), "beta": np.zeros(d_model, dtype=dtype)},
        "lm_head": {
            "w_lm": rng.standard_normal((d_model, output_size)).astype(dtype) * 0.02,
            "b_lm": np.zeros(output_size, dtype=dtype),
        },
        "block_size": block_size,
        "vocab_size": vocab_size,
    }


def parameter_arrays(tree, prefix=""):
    """Yield array parameters with stable names, skipping architecture metadata."""
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield from parameter_arrays(value, f"{prefix}{key}.")
    elif isinstance(tree, list):
        for index, value in enumerate(tree):
            yield from parameter_arrays(value, f"{prefix}{index}.")
    elif isinstance(tree, np.ndarray):
        yield prefix[:-1], tree


def save_checkpoint(path, params, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
        name = Path(temporary.name)
    try:
        np.savez_compressed(name, metadata=json.dumps(metadata), **dict(parameter_arrays(params)))
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if metadata["format"] != 1:
            raise ValueError("unsupported checkpoint format")
        vocab = metadata["vocab"]
        if not vocab or any(not isinstance(ch, str) or len(ch) != 1 for ch in vocab):
            raise ValueError("invalid character vocabulary")
        if len(vocab) != len(set(vocab)):
            raise ValueError("duplicate characters in vocabulary")
        dtype = {"float32": np.float32, "float64": np.float64}[metadata["dtype"]]
        params = build_model(len(vocab), **metadata["model"], rng=np.random.default_rng(0), dtype=dtype)
        for key, parameter in parameter_arrays(params):
            values = archive[key]
            if values.shape != parameter.shape or values.dtype != parameter.dtype or not np.isfinite(values).all():
                raise ValueError(f"invalid checkpoint parameter {key}")
            parameter[:] = values
    return params, metadata


def corpus_splits(text, vocab=None):
    train_end = int(len(text) * 0.90)
    val_end = int(len(text) * 0.95)
    if vocab is None:
        vocab = gpt.build_vocab(text[:train_end])
    stoi = gpt.build_stoi(vocab)
    unknown = sorted(set(text) - stoi.keys())
    if unknown:
        raise ValueError(f"characters missing from training vocabulary: {unknown!r}")
    ids = gpt.encode_corpus_to_int_array(text, stoi)
    return vocab, ids[:train_end], ids[train_end:val_end], ids[val_end:]


def full_split_loss(params, ids, batch_size):
    """Score every consecutive target once, resetting context per block."""
    if len(ids) < 2:
        raise ValueError("evaluation needs at least two characters")
    block = params["block_size"]
    windows, tail = divmod(len(ids) - 1, block)
    total = 0.0
    for start in range(0, windows, batch_size):
        left = start * block
        right = min(start + batch_size, windows) * block
        x = ids[left:right].reshape(-1, block)
        y = ids[left + 1:right + 1].reshape(-1, block)
        logits, _ = gpt.full_model_forward(x, params)
        total += gpt.logits_loss(logits, y) * y.size
    if tail:
        x, y = ids[-tail - 1:-1][None, :], ids[-tail:][None, :]
        logits, _ = gpt.full_model_forward(x, params)
        total += gpt.logits_loss(logits, y) * tail
    return total / (len(ids) - 1)


def continue_prompt(params, vocab, prompt, tokens, temperature, top_k, seed):
    stoi = gpt.build_stoi(vocab)
    unknown = sorted(set(prompt) - stoi.keys())
    if unknown:
        raise ValueError(f"prompt contains characters outside the checkpoint vocabulary: {unknown!r}")
    out = gpt.generation_loop_for_n_steps(
        params, gpt.encode_prompt(prompt, stoi), tokens, params["block_size"],
        temperature, top_k, np.random.default_rng(seed),
    )
    return gpt.decode_final_sequence(out, gpt.build_itos(vocab))


def read_corpus(path):
    raw = path.read_bytes()
    return raw.decode("utf-8-sig").replace("\r\n", "\n"), hashlib.sha256(raw).hexdigest()


def train(args):
    if args.corpus.resolve() == args.checkpoint.resolve():
        raise ValueError("the corpus and checkpoint must use different paths")
    if args.history and args.history.resolve() in {args.corpus.resolve(), args.checkpoint.resolve()}:
        raise ValueError("use a separate path for the training history")
    text, corpus_hash = read_corpus(args.corpus)
    vocab, train_ids, val_ids, test_ids = corpus_splits(text)
    if min(len(train_ids), len(val_ids), len(test_ids)) <= args.block_size:
        raise ValueError("each corpus split needs more characters than the context size")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.seed < 0:
        raise ValueError("lr must be finite and positive and seed must be non-negative")
    config = {key: getattr(args, key) for key in ("block_size", "d_model", "n_heads", "d_ff", "n_layers")}
    params = build_model(len(vocab), **config, rng=np.random.default_rng(args.seed), dtype=np.float32)
    count = sum(arr.size for _, arr in parameter_arrays(params))
    print(f"parameters={count:,} vocabulary={len(vocab)} train={len(train_ids):,} "
          f"validation={len(val_ids):,} test={len(test_ids):,}", flush=True)
    metadata = {
        "format": 1, "model": config, "vocab": vocab, "dtype": "float32",
        "corpus_sha256": corpus_hash, "split_fractions": [0.9, 0.05, 0.05],
        "training": {
            "seed": args.seed, "steps": args.steps, "batch_size": args.batch_size,
            "lr": args.lr, "eval_every": args.eval_every, "eval_batches": args.eval_batches,
        },
    }
    initial_validation = full_split_loss(params, val_ids, args.batch_size)
    initial_test = full_split_loss(params, test_ids, args.batch_size)
    bigram = gpt.normalize_counts_to_probs(gpt.add_one_smoothing(
        gpt.vectorize_counts_add_at(len(vocab), train_ids),
    ))
    bigram_test = float(-np.log(bigram[test_ids[:-1], test_ids[1:]]).mean())
    print(f"initial_validation_nll={initial_validation:.4f} bigram_test_nll={bigram_test:.4f}", flush=True)

    best_loss = math.inf
    recent_losses = []
    curve = []

    def on_step(current, entry):
        nonlocal best_loss
        step = entry["step"] + 1
        recent_losses.append(entry["train_loss"])
        if step % args.eval_every and step != args.steps:
            return
        val = gpt.logging_and_validation_loss(
            current, val_ids, args.block_size, args.batch_size, args.eval_batches,
            rng=np.random.default_rng(155),
        )
        if val < best_loss:
            best_loss = val
            metadata.update(best_step=step, selection_validation_nll=val)
            save_checkpoint(args.checkpoint, current, metadata)
        train_nll = float(np.mean(recent_losses))
        curve.append((step, train_nll, val))
        print(f"step={step:>5} train_nll={train_nll:.4f} sampled_val_nll={val:.4f}", flush=True)
        recent_losses.clear()

    warmup = max(1, min(100, args.steps // 10))

    def schedule(step):
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / (args.steps - warmup)
        return args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))

    gpt.wire_full_training_loop(
        params, train_ids, val_ids, args.block_size, args.batch_size, args.steps,
        schedule, (0.9, 0.99), 1e-8, rng=np.random.default_rng(args.seed + 1), on_step=on_step,
    )
    if args.history:
        args.history.parent.mkdir(parents=True, exist_ok=True)
        with args.history.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("step", "train_nll", "sampled_validation_nll"))
            writer.writerows(curve)
    params, metadata = load_checkpoint(args.checkpoint)
    test_nll = full_split_loss(params, test_ids, args.batch_size)
    metadata["metrics"] = {
        "parameters": count, "initial_validation_nll": initial_validation,
        "validation_nll": full_split_loss(params, val_ids, args.batch_size),
        "initial_test_nll": initial_test, "bigram_test_nll": bigram_test, "test_nll": test_nll,
        "test_perplexity": math.exp(test_nll), "test_bits_per_character": test_nll / math.log(2),
        "test_targets": len(test_ids) - 1,
    }
    save_checkpoint(args.checkpoint, params, metadata)
    print(json.dumps(metadata["metrics"], indent=2), flush=True)


def evaluate(args):
    params, metadata = load_checkpoint(args.checkpoint)
    text, corpus_hash = read_corpus(args.corpus)
    if corpus_hash != metadata["corpus_sha256"]:
        raise ValueError("corpus SHA-256 differs from the training corpus")
    _, _, val_ids, test_ids = corpus_splits(text, metadata["vocab"])
    values = {name: full_split_loss(params, split, args.batch_size)
              for name, split in (("validation", val_ids), ("test", test_ids))}
    print(json.dumps(values, indent=2))


def sample(args):
    params, metadata = load_checkpoint(args.checkpoint)
    print(continue_prompt(params, metadata["vocab"], args.prompt,
                          args.tokens, args.temperature, args.top_k, args.seed))


def demo():
    vocab = gpt.build_vocab(TOY_CORPUS)
    ids = gpt.encode_corpus_to_int_array(TOY_CORPUS, gpt.build_stoi(vocab))
    train_ids, val_ids = np.split(ids, [int(len(ids) * 0.9)])
    params = build_model(len(vocab), 8, rng=np.random.default_rng(0))
    initial = full_split_loss(params, val_ids, 8)
    gpt.wire_full_training_loop(params, train_ids, val_ids, 8, 8, 120, 0.005,
                                (0.9, 0.99), 1e-8, rng=np.random.default_rng(1))
    print(f"Toy validation NLL: {initial:.4f} -> {full_split_loss(params, val_ids, 8):.4f}")
    print(continue_prompt(params, vocab, "hello", 40, 0.8, 5, 0))


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    training = commands.add_parser("train", help="train on UTF-8 text and save the best checkpoint")
    training.add_argument("--corpus", type=Path, required=True)
    training.add_argument("--checkpoint", type=Path, required=True)
    training.add_argument("--history", type=Path, help="save logged training and validation losses as CSV")
    for name, default in {
        "steps": 6000, "batch-size": 24, "block-size": 64, "d-model": 96, "n-heads": 4,
        "n-layers": 3, "d-ff": 256, "eval-every": 250, "eval-batches": 16,
    }.items():
        training.add_argument(f"--{name}", type=positive_int, default=default)
    training.add_argument("--lr", type=float, default=0.002)
    training.add_argument("--seed", type=int, default=42)
    training.set_defaults(run=train)

    evaluation = commands.add_parser("evaluate", help="reproduce corpus validation and test loss")
    evaluation.add_argument("--corpus", type=Path, required=True)
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--batch-size", type=positive_int, default=24)
    evaluation.set_defaults(run=evaluate)

    sampling = commands.add_parser("generate", help="continue a prompt from a saved checkpoint")
    sampling.add_argument("--checkpoint", type=Path, required=True)
    sampling.add_argument("--prompt", required=True)
    sampling.add_argument("--tokens", type=int, default=160)
    sampling.add_argument("--temperature", type=float, default=0.8)
    sampling.add_argument("--top-k", type=positive_int, default=20)
    sampling.add_argument("--seed", type=int, default=42)
    sampling.set_defaults(run=sample)

    args = parser.parse_args()
    try:
        if args.command:
            args.run(args)
        else:
            demo()
    except (ValueError, OSError, KeyError, FloatingPointError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
