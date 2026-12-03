# Training and evaluation

The checkpoint uses [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt), a 1,115,394-character corpus with raw SHA-256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`. The contiguous training, validation, and test segments contain 1,003,854, 55,770, and 55,770 characters, respectively. The training segment supplies the 65-character vocabulary and bigram counts.

The pure NumPy run uses float32 on CPU with 279,425 trainable parameters, three Transformer blocks, hidden size 96, four heads, feed-forward size 256, and a context of 64 characters. The training seed is 42. Adam uses betas 0.9 and 0.99, a peak learning rate of 0.002, 100 steps of warmup, and cosine decay to 0.0002. Training uses batches of 24 for 6,000 steps. Checkpoint selection uses the same 16 sampled validation batches every 250 steps. Reported validation and test losses score each target once, with context reset every 64 characters.

## Results

Validation selected step 5,750. The shipped checkpoint's SHA-256 is `a82ecc7ae8f90afb5a3848a4944980249a85181e42d4a6bacd226642b2cfd3eb`.

| Model | Validation NLL | Test NLL |
| --- | ---: | ---: |
| Random initialization | 4.1813 | 4.1829 |
| Add-one-smoothed bigram |  | 2.4895 |
| Trained Tiny GPT | 1.5166 | 1.6677 |

The trained model reduces test NLL by 33.0% relative to the bigram baseline over 55,769 test targets. Test character perplexity is 5.2998 and test bits per character is 2.4059. The checkpoint learns speaker cues, line breaks, and common word patterns. Samples can contain invented words and ungrammatical dialogue.

The recorded [loss curve](../../../docs/training/shakespeare-loss.png) uses 250-step training means and fixed sampled validation batches. The raw values are in [shakespeare-history.csv](../../../docs/training/shakespeare-history.csv).

## Reproduce the scores

Download the original corpus and use the `evaluate` subcommand of the script identified in [SKILL.md](../SKILL.md). The CLI verifies the source digest and prints validation and test NLL in nats per character.

```bash
python "<script>" evaluate --corpus tinyshakespeare.txt --checkpoint "<checkpoint>"
```

To retrain, use `train` with the same corpus and a new checkpoint path. The command defaults reproduce the configuration above. The recorded run used Python 3.13.5, NumPy 2.1.3 and two MKL threads.
