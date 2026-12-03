# Tiny GPT From Scratch

A character-level Transformer implemented in NumPy, with a hand-written backward pass and Adam. Run the original language model or see how the same backbone can be fine-tuned to recognize requests in a local recovery planner.

| Project | What you can run | Evidence |
| --- | --- | --- |
| [Tiny GPT Shakespeare](skills/tiny-gpt-shakespeare/SKILL.md) | English character-level continuation from a trained checkpoint | [Benchmark and settings](skills/tiny-gpt-shakespeare/references/training.md) |
| [Cancer recovery planner](docs/recovery.md) | Desktop and CLI planning for meals, approved activity and follow-up | [Tuning, independent challenge and clinical scope](docs/recovery.md#训练与评估) |
| [Codex skills](docs/skill-demos.md) | Recorded examples from both skills, including topic confirmation and a help-seeking response | [Shakespeare](skills/tiny-gpt-shakespeare/SKILL.md), [recovery planner](skills/cancer-recovery-planner/SKILL.md) |

## Quick start

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python scaffold.py
python scaffold.py generate --checkpoint skills/tiny-gpt-shakespeare/assets/shakespeare.npz --prompt "ROMEO:" --tokens 160 --seed 42
python -m recovery.app
```

The recovery planner runs locally with Tkinter. Use `python -m recovery.app --example` for a fictional CLI example. It organizes existing care instructions and general information. It is a research prototype for review before clinical use.

## Tiny Shakespeare benchmark

The NumPy model has 279,425 parameters, three Transformer blocks and a 64-character context. The 6,000-step CPU run selected step 5,750 using validation. On 55,769 held-out next-character targets, test NLL was **1.6677 nats per character**, down **33.0%** from the smoothed bigram baseline of 2.4895. Test character perplexity was 5.30.

![Recorded training and sampled validation loss for Tiny Shakespeare](docs/training/shakespeare-loss.png)

The curve shows observed 250-step training means and fixed sampled validation batches. The scores above use the complete test split. [Raw curve data](docs/training/shakespeare-history.csv) · [Complete protocol](skills/tiny-gpt-shakespeare/references/training.md)

### Reproduce the run

```bash
python -c "from pathlib import Path; Path('outputs').mkdir(exist_ok=True)"
curl -fL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o outputs/tinyshakespeare.txt
python scaffold.py train --corpus outputs/tinyshakespeare.txt --checkpoint outputs/shakespeare.npz --history outputs/shakespeare-history.csv
python scaffold.py evaluate --corpus outputs/tinyshakespeare.txt --checkpoint outputs/shakespeare.npz
```

The chronological 90/5/5 split supplies training, validation and test data. The training split supplies the character vocabulary. Use the [original corpus bytes](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) for the published evaluation. NumPy checkpoints store the vocabulary, architecture and weights, and load with pickle disabled.

## Fine-tuning the recovery intent model

The recovery classifier reuses the Tiny GPT backbone and has a newly initialized four-class head. A transferred model with peak learning rate `0.0005` achieved validation NLL **0.4521** versus **0.5414** from scratch. On a separately authored 64-prompt challenge, it suggested a topic for 21 prompts and got 17 of those suggestions right. The app asks users to confirm the suggested topic before creating a plan. Planning uses sourced templates and clinician-supplied limits.

![Training and validation loss across recovery intent-model trials](docs/training/recovery-loss.png)

[Application guide and nutrition, activity and scheduling examples](docs/recovery.md) · [Real skill outputs](docs/skill-demos.md) · [Independent challenge results](docs/training/recovery-challenge.json)

```bash
python -m recovery.train_router
python -m recovery.train_router --checkpoint recovery/intent-router.npz --evaluate-challenge recovery/data/challenge.txt
```

## Implementation and course

- [Model code](model.py) contains the NumPy Transformer, gradient implementations and Adam.
- [Language-model CLI](scaffold.py) supports fitting, evaluation and generation.
- [Recovery planner](recovery/) contains the local interface, routing model and planning rules.
- [Original 166-step curriculum](docs/steps.md) follows the implementation from tokenization to sampling.
- [Plotting script](docs/training/plot_losses.py) regenerates both charts with Matplotlib. Run `python docs/training/plot_losses.py` after installing `matplotlib`.

On small CPU batches you can try setting the thread count of the active BLAS library to two. The recorded runs used two MKL threads.

Built on Deep-ML.
