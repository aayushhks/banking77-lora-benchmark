# Banking77 LoRA benchmark

Can we remove the list of 77 intent names from every training and inference prompt while keeping accuracy within one percentage point of the full prompt? We compare both prompts at LoRA ranks 8 and 32 on Goaly Looper, alongside untuned Qwen3.5-4B and a linear SVM.

## Validation results

| Model | Correct | Accuracy | Macro F1 | Training time |
| --- | ---: | ---: | ---: | ---: |
| [TF-IDF + linear SVM](reports/validation.json) | 683 / 770 | 88.70% | 88.68% | 3.40 s (CPU) |
| Qwen3.5-4B | 526 / 770 | 68.31% | 66.48% | — |
| LoRA rank 8, full list | 687 / 770 | 89.22% | 89.14% | 996.49 s |
| LoRA rank 32, full list | 688 / 770 | 89.35% | 89.31% | 1,087.33 s |
| LoRA rank 8, short | 665 / 770 | 86.36% | 86.15% | 922.31 s |
| LoRA rank 32, short | 683 / 770 | 88.70% | 88.60% | 774.75 s |

Removing the list reduced training time by 7.44% at rank 8 and 28.75% at rank 32 in one run per configuration. Rank 32 short missed five more validation queries overall than rank 32 full. Its paired accuracy difference was −0.65 percentage points (95% interval −2.34 to +1.17). The validation interval includes differences worse than the one-point margin.

See the [four validation summaries](reports/adapters-validation.json) and [experiment log](reports/looper.md). The [SVM test result](reports/test.json) and untuned Qwen test result (2,133/3,080, 69.25%) are separate from validation.

### Error analysis

The short rank-32 adapter routed all ten delayed cheque or cash deposit queries to the bank-transfer balance intent. Rank 8 short made that same substitution eight times. The labels share their first four tokens. A local round trip verified all 171 training targets for the deposit intent. The rank-32 short checkpoint also missed all 171 deposit training queries, routing 166 to bank transfer. This establishes a failure on seen examples under greedy decoding. The underlying cause remains open.

Run `python -m benchmark.diagnose` after all four validation runs to compare per-intent predictions locally. The optional `--probe-train` flag spends sampling credits to check the rank-32 short checkpoint on 171 deposit training queries. It writes only under `runs/diagnostics/`. Training-set recall diagnoses fit and must stay separate from held-out metrics.

### Rank-32 follow-up

The follow-up starts a fresh adapter from the base model. It uses two passes, a peak learning rate of 0.0002 and cosine decay toward zero over 1,150 updates. Pass one retains the original order. Pass two reshuffles the same 9,199 rows with seed 43. Each pass ends with a 15-row batch. Both prompt variants reserve 7,257 tokens per step. Multiple settings change together, so this tests the recipe as a whole.

Preview the short run locally with `python -m benchmark.looper r32 --no-labels --cosine`. Add `--execute` to train and validate. Review accuracy, macro F1, deposit recall and precision, reverse confusion and any intents with zero recall. Compare against the original short run using `python -m benchmark.compare`. For the matched full-list control, omit `--no-labels`. The new folders are `r32-cosine-short` and `r32-cosine`. Keep decisions on validation and freeze the recipe before further test evaluation.

After short validation, `python -m benchmark.diagnose --cosine` includes the follow-up in the local report. An optional `--probe-train` samples the new checkpoint with a separate cache. Each training diagnostic uses only examples from the deposit class.

## Prompt comparison

The short prompt removes the list and the words “from this list” in both training and evaluation. The exact supervised intent strings, stop token, loss mask policy and decoding settings stay fixed. Each rank starts from the same base model for each prompt. This measures the combined change to training and inference.

| Per adapter | Full list | Short prompt |
| --- | ---: | ---: |
| SDK training tokens | 4,075,002 | 505,790 |
| Supervised tokens | 47,609 | 47,609 |
| Validation prompt tokens | 336,476 | 37,716 |
| Test prompt tokens | 1,344,699 | 149,659 |
| Estimated training token charge | $1.5078 | $0.1871 |

SDK counts show an 87.59% reduction in training tokens. The estimate assumes $0.37 per million tokens at either rank and excludes session and sampling fees. Override this rate with `python -m benchmark.compare --usd-per-million 0.37`. The test table repeats the original adapter training estimate because each test reuses its validation checkpoint. Count that charge only once.

## Reproduce locally

Use Python 3.12 from the repository root. The first run downloads public inputs and verifies their hashes. Subsequent runs use the local cache. No model weights or GPU are needed locally.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m benchmark.baseline
python -m benchmark.baseline --split test
python -m benchmark.looper r8 --no-labels
python -m benchmark.looper r32 --no-labels
```

The last two commands preview the short runs without contacting Goaly. A fresh plan shows 9,199 examples, 505,790 tokens and 575 updates. A saved checkpoint produces a zero-training plan.

## Hosted execution

The training CLI uses Looper credits with `--execute`. The diagnostic CLI can also use sampling credits with `--probe-train`. Use your own [Looper API key](https://looper.goaly.ai/api-keys) at the hidden terminal prompt or supply it through a secret manager as `LOOPER_API_KEY`. Keep it out of source files and shell history. The SDK project is `banking77-lora-benchmark`.

Start with a small run to exercise the dependency between two updates. Check that the checkpoint loads and predictions appear under `runs/smoke/r32/`. Its scores are for debugging only.

```bash
python -m benchmark.looper r32 --smoke --execute
```

Run each variant separately, checking cost and output quality between commands. The base model skips training. Each adapter starts from the same base weights.

```bash
python -m benchmark.looper base --execute
python -m benchmark.looper r8 --execute
python -m benchmark.looper r32 --execute
python -m benchmark.looper r8 --no-labels --execute
python -m benchmark.looper r32 --no-labels --execute
python -m benchmark.compare
```

Short runs use separate `r8-short` and `r32-short` folders under each split. Skip completed commands. Freeze the protocol after validation. These commands evaluate the same saved checkpoints on the official test set. Keep the validation folders in place.

```bash
python -m benchmark.looper base --split test --execute
python -m benchmark.looper r8 --split test --execute
python -m benchmark.looper r32 --split test --execute
python -m benchmark.looper r8 --no-labels --split test --execute
python -m benchmark.looper r32 --no-labels --split test --execute
python -m benchmark.compare --split test
```

## Evaluation protocol

- **Splits.** Seed 42 fixes the shuffle. Reserve 10 distinct validation queries per class from 10,003 training rows. Exclude 25 train rows overlapping test and nine additional matches to validation after case folding and word extraction. This leaves 9,199 training rows. All 3,080 official test rows are retained. Test text is used for overlap checking only during preparation.
- **Original training recipe.** One epoch, batches of 16, AdamW at 0.0001, gradient norm limit 1.0. Only the answer and end token contribute to cross-entropy. Rank is the sole requested change between adapter configurations. The SDK does not expose a training seed here, so backend variation remains possible.
- **Throughput.** The client can queue one extra batch. Looper orders operations in a single run by submission sequence. The client alternates backward passes and optimizer updates and checks every result before saving. For the one-pass runs, the largest full-run batch sets the training capacity at 7,218 tokens per step. Both ranks process the same examples. Training tokens per second use SDK token counts if complete, otherwise the local tokenizer count. The logged target count covers only the supervised tokens. For cost comparisons, record actual training charges and separate evaluation and session fees.
- **Scoring.** All Qwen runs use the same non-thinking chat template and greedy decoding limit of 32 tokens. The full prompt lists labels in dataset order. Only surrounding whitespace and the final end token are removed. Unknown strings count as misses. Macro F1 includes all 77 intents.
- **Decision.** For each rank separately, compute short minus full accuracy on all 3,080 official test queries. The short prompt passes if the lower endpoint of its paired 95% interval is above −1.00 percentage point. An interval entirely below −1.00 indicates a larger loss. Otherwise the result is inconclusive. Report both comparisons, macro F1 and invalid counts. Validation scores alone do not decide this test.
- **Uncertainty.** For each completed pair, the comparison reports accuracy change in percentage points with a 95% percentile interval from 10,000 paired bootstrap samples stratified by intent. The interval reflects query sampling only. The comparison checks ordered split hashes and writes changed outcomes by query index in `runs/<split>/`.
- **Timing.** Training wall time includes SDK round trips and excludes resource allocation and checkpoint upload. Evaluation time includes sampler startup. Peak GPU memory stays null unless measured on the hosted trainer. If available, record its GiB value in the validation metrics and document its source. Local RAM cannot substitute for GPU memory.

## Recovery and review

Logs, predictions and checkpoint metadata stay under the ignored `runs/` directory. When evaluation fails after saving, check checkpoint readiness and rerun the same command to reuse the checkpoint. An interrupted training loop with no checkpoint cannot resume. Check the dashboard for running jobs before restarting. Archive existing run folders before changing the prompt, model, data or optimizer. Completed hosted results are protected from accidental reruns.

Before sharing results, review the aggregate comparison and record the measured cost, the most informative error pair, and one limitation. Keep raw logs, account details and keys private.

## Resources

[Banking77 by PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) · [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [Looper SDK](https://pypi.org/project/goaly-looper/0.1.0b11/) · [Goaly SFT tutorial](https://github.com/goalyinc/looper-cookbook/blob/main/tutorials/201_first_sft.ipynb)
