---
name: tiny-gpt-shakespeare
description: Use the trained local NumPy Tiny GPT checkpoint to continue English Shakespeare-style dialogue or verse, sample character-level output, or reproduce the Tiny Shakespeare benchmark.
---

# Tiny GPT Shakespeare

Run the bundled NumPy model when the user asks for Tiny GPT output. Use `assets/shakespeare.npz` relative to this skill directory. The standalone bundle contains `scripts/scaffold.py`. In a repository checkout, use `../../scaffold.py` relative to this skill directory instead.

Use Python 3 with NumPy 1.24 or newer. Resolve the script and checkpoint to absolute paths and pass the user's prompt as a single argument.

```bash
python "<script>" generate --checkpoint "<checkpoint>" --prompt "ROMEO:" --tokens 160 --temperature 0.8 --top-k 20 --seed 42
```

Keep the user's prompt and sampling settings. If none are supplied, use a short speaker cue such as `ROMEO:` and the defaults above. Generation requires a non-empty prompt inside the checkpoint vocabulary. When the model rejects a character, report it and ask for a supported prompt or use an adaptation the user has authorized. The model generates English Shakespeare-style text with a 64-character context. Present its output as generated text and keep its line breaks.

For benchmark or reproduction requests, read [training details](references/training.md) and use the checkpoint's original corpus with the `evaluate` command.
