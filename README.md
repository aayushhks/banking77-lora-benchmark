# Banking77 · How much does the label list cost?

Removing the list of 77 intent names from training and inference prompts cut **training tokens by 87.59%** in each of three matched pairs on Goaly Looper. Training time fell by **7% to 33%** across the pairs. On the official Banking77 test set, the two-pass rank-32 short prompt scored **94.32%** versus **94.48%** with the full list, a difference of five answers in 3,080 queries.

![The two-pass training token charge fell from $3.02 to $0.37. Short minus full accuracy was −0.16 percentage points, with a 95% interval from −0.78 to +0.45.](reports/tradeoff.svg)

## Official test results

Each of the 77 banking intents has 40 test queries. The final comparison uses the last two rows. Both adapters started from Qwen3.5-4B and used the same training recipe and query order.

| Model | Correct | Accuracy | Macro F1 | Invalid outputs |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B, untuned | 2,133 | 69.25% | 67.30% | 10 |
| [TF-IDF + linear SVM](reports/test.json) | 2,793 | 90.68% | 90.69% | 0 |
| Rank 8, one pass, full list | 2,820 | 91.56% | 91.56% | 3 |
| [Rank 32, two passes, full list](reports/r32-cosine-test.json) | 2,910 | **94.48%** | **94.47%** | 0 |
| [Rank 32, two passes, short](reports/r32-cosine-short-test.json) | 2,905 | **94.32%** | **94.41%** | 5 |

**Which comparison was tested?** The [December 31 protocol](https://github.com/aayushhks/banking77-lora-benchmark/commit/2f7a0211fe7e3f66efdf2bd89dc9e2304774cfb9) called for comparing full and short prompts separately at ranks 8 and 32. In validation, both one-pass short adapters missed all 10 delayed cheque or cash deposit queries. We kept the one-point margin and tested the two-pass rank-32 pair instead. Of the four one-pass adapters, only rank 8 with the full list was evaluated on the test set.

**Decision rule.** The lower endpoint of the paired 95% interval for short minus full accuracy had to exceed −1.00 percentage point. The observed difference was **−0.16 points** with a **95% interval of −0.78 to +0.45**. The lower endpoint cleared the margin by 0.22 points. The interval includes zero, so either prompt could be more accurate.

**What changed.** Both adapters answered 2,861 queries correctly and missed 126. The short prompt fixed 44 errors and introduced 49. Its five invalid outputs count as errors. The full prompt got two of those five queries right and missed the other three. A production router should validate every output against the 77 labels and send invalid responses to a fallback queue. These results exclude any fallback.

[Paired summary](reports/paired-test.json) · [Grouped prediction counts](reports/paired-counts.csv) · [Experiment log and Looper feedback](reports/looper.md)

## Cost and time

Each row compares one full-list run and one short run with the same rank and training recipe. The reductions use unrounded timings. Service startup and scheduling can vary between runs.

| LoRA recipe | Full list | Short prompt | Training time saved |
| --- | ---: | ---: | ---: |
| Rank 8, one pass | 16.61 min | 15.37 min | 7.44% |
| Rank 32, one pass | 18.12 min | 12.91 min | 28.75% |
| Rank 32, two passes | 34.50 min | 22.96 min | 33.44% |

### Final two-pass comparison

| Per rank-32 checkpoint | Full list | Short prompt | Change |
| --- | ---: | ---: | ---: |
| Training tokens reported by SDK | 8,150,004 | 1,011,580 | −87.59% |
| Training token charge at billed rate | $3.0155 | $0.3743 | −87.59% |
| Test prompt tokens | 1,344,699 | 149,659 | −88.87% |
| Test evaluation time | 438.17 s | 455.82 s | +4.03% |

The December billing summary reported **18,628,518 LoRA training tokens at $0.37 per million**, matching the [run totals](reports/looper.md#december-training-tokens). The per-checkpoint charges above use each run’s SDK token count at that rate. They exclude inference and session fees. Testing reused both checkpoints.

Training time includes SDK round trips and excludes resource allocation and checkpoint upload. Test time includes sampler startup. The short prompt took 17.65 seconds longer to evaluate in this pair despite using fewer input tokens. Peak GPU memory was unavailable.

## What prompted the second experiment

With one pass and the full list, rank 32 gained **one validation answer** over rank 8 at the same training token count. [Looper’s LoRA implementation](https://looper.goaly.ai/wiki/models.html) multiplies the adapter output by `32 / rank`. That gives a multiplier of **4 at rank 8** and **1 at rank 32**. The rank comparison therefore changes both adapter capacity and scaling. Both final prompt variants used rank 32 and the same multiplier.

| Validation run | Correct / 770 | Accuracy | Macro F1 | Cheque or cash deposit recall |
| --- | ---: | ---: | ---: | ---: |
| Rank 8, one pass, full | 687 | 89.22% | 89.14% | 7/10 |
| Rank 32, one pass, full | 688 | 89.35% | 89.31% | 6/10 |
| Rank 8, one pass, short | 665 | 86.36% | 86.15% | 0/10 |
| Rank 32, one pass, short | 683 | 88.70% | 88.60% | 0/10 |
| [Rank 32, two passes, full](reports/r32-cosine-validation.json) | 714 | 92.73% | 92.72% | 8/10 |
| [Rank 32, two passes, short](reports/r32-cosine-short-validation.json) | 712 | 92.47% | 92.47% | 7/10 |

The one-pass short rank-32 adapter routed every delayed cheque or cash deposit in validation to the bank-transfer intent. An audit verified the encoded labels and masks on 171 deposit training rows. The same checkpoint then missed **all 171** in a training-set probe, predicting bank transfer 166 times.

The two-pass short adapter recovered 7/10 validation cases and **37/40 test cases**, with no false positives for this intent. The matched full adapter got 39/40 with two false positives. Pass count, peak learning rate, schedule and second-pass ordering changed together. The experiment cannot isolate which change drove the recovery.

[One-pass validation reports](reports/adapters-validation.json) · [CPU baseline](reports/validation.json) · [Error analysis](reports/looper.md#deposit-error-analysis)

## Verify the published comparison

From the repository root, use Python 3.12. After installing dependencies, the verification command runs offline and needs no GPU or API key.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m benchmark.evidence
```

Each row in the counts file groups identical combinations of true intent, full prediction and short prediction. Unknown outputs are replaced with `<invalid>`. Keeping the original first-seen intent order reproduces the seeded bootstrap. The verifier checks both accuracies, macro F1 scores, invalid counts, deposit metrics, paired changes and interval endpoints. It verifies the evaluation from the counts, without rerunning training.

## Reproduce the experiment

- **Data.** The loader checks input hashes and shuffles with seed 42. From 10,003 training rows it reserves 770 validation queries, removes 25 normalized matches to test and nine further matches to validation, leaving 9,199 rows. The official test set retains all 3,080 queries.
- **Prompts.** The short version removes the list and “from this list” during both training and inference. It keeps the target intent name and end token. Only these targets contribute to cross-entropy. Evaluation uses greedy decoding with a 32-token limit and exact labels after whitespace and stop-token removal.
- **Optimization.** Initial runs used one pass at a constant 0.0001. Both final runs used rank 32, two passes, AdamW with gradient norm limit 1.0 and cosine decay from 0.0002 toward zero. Pass two reshuffled with seed 43. Each run used 1,150 updates, a batch size of 16 with a final batch of 15 per pass, 95,218 supervised tokens and a capacity of 7,257 tokens per step.
- **Uncertainty.** The [paired bootstrap](benchmark/paired.py) samples queries within each true intent 10,000 times with seed 42. The percentile interval describes query sampling for one checkpoint per recipe. Training variability remains unmeasured.
- **Scope.** The base and one-pass rank-8 test results were available before the two-pass follow-up. The deposit diagnosis used training and validation data. Both two-pass checkpoints were fixed before their test evaluations. The rank comparison uses validation data. The final test supports a claim about prompt length at rank 32 only.

### Local commands

Tests and dry runs fetch the public dataset and tokenizer on first use. These commands make no Looper requests.

```bash
python -m unittest discover -s tests -q
python -m benchmark.baseline
python -m benchmark.baseline --split test
python -m benchmark.looper r32 --cosine
python -m benchmark.looper r32 --cosine --no-labels
```

### Hosted commands for a fresh checkout

These runs consume credits. Enter a [Looper API key](https://looper.goaly.ai/api-keys) at the hidden prompt or use a secret manager to supply `LOOPER_API_KEY`. Keep the validation folders in place for test evaluation.

```bash
python -m benchmark.looper r32 --cosine --execute
python -m benchmark.looper r32 --cosine --no-labels --execute
python -m benchmark.compare
python -m benchmark.looper r32 --cosine --split test --execute
python -m benchmark.looper r32 --cosine --no-labels --split test --execute
python -m benchmark.compare --split test
```

For the one-pass grid, omit `--cosine` and use `r8` or `r32` with and without `--no-labels`. Use `base` alone for the untuned model. See [the experiment log](reports/looper.md) for diagnostics, the queueing pilot and recovery instructions. Local runs stay under the ignored `runs/` directory. The comparison lists unexecuted variants as pending.

## Resources

[Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) · [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [Looper SDK](https://pypi.org/project/goaly-looper/0.1.0b11/) · [Goaly SFT tutorial](https://github.com/goalyinc/looper-cookbook/blob/main/tutorials/201_first_sft.ipynb)
