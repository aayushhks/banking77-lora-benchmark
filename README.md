# Banking77 LoRA benchmark

Does raising LoRA rank from 8 to 32 improve banking intent classification enough to justify the additional compute? This experiment compares two supervised adapters against untuned Qwen3.5-4B and a CPU classifier on the same 77 intents. It uses Goaly Looper for hosted runs.

## Measured results

| TF-IDF + linear SVM | Correct | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| [Validation](reports/validation.json) | 683 / 770 | 88.70% | 88.68% |
| [Official test](reports/test.json) | 2,793 / 3,080 | 90.68% | 90.69% |

The CPU model combines word unigrams and bigrams with character n-grams. Five test queries about failed top-ups were classified as reversed top-ups. A useful follow-up is to see whether fine-tuning helps distinguish the transaction states.

Untuned Qwen3.5-4B classified 526 of 770 validation queries correctly (68.31% accuracy, 66.48% macro F1). Evaluation took 194.80 seconds including startup. Five outputs fell outside the label set. Of ten queries labeled `verify_my_identity`, nine were classified as `why_verify_identity`. Both adapters are pending. The trained CPU classifier leads untuned Qwen by 20.39 percentage points on validation accuracy.

## Reproduce locally

Use Python 3.12 from the repository root. The first run downloads public inputs and verifies their hashes. Subsequent runs use the local cache. No model weights or GPU are needed locally.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m benchmark.baseline
python -m benchmark.baseline --split test
python -m benchmark.looper r32 --smoke
python -m benchmark.looper r32
```

The last two commands report workload sizes without contacting Goaly. The small plan covers two updates on 32 examples and eight validation queries. A full adapter uses 4,075,002 training tokens across 575 updates. Validation adds 336,476 prompt tokens per variant, plus generated tokens. Check pricing, model access, rank support and remaining credits before running. Token counts do not establish the final charge.

## Hosted execution

Only commands with `--execute` use Looper credits. Use your own [Looper API key](https://looper.goaly.ai/api-keys) at the hidden terminal prompt or supply it through a secret manager as `LOOPER_API_KEY`. Keep it out of source files and shell history. The SDK project is `banking77-lora-benchmark`.

Start with a small run to exercise the dependency between two updates. Check that the checkpoint loads and predictions appear under `runs/smoke/r32/`. Its scores are for debugging only.

```bash
python -m benchmark.looper r32 --smoke --execute
```

Run each variant separately, checking cost and output quality between commands. The base model skips training. Each adapter starts from the same base weights.

```bash
python -m benchmark.looper base --execute
python -m benchmark.looper r8 --execute
python -m benchmark.looper r32 --execute
python -m benchmark.compare
```

Freeze the protocol after validation. These commands evaluate the same saved checkpoints on the official test set. Keep the validation folders in place.

```bash
python -m benchmark.looper base --split test --execute
python -m benchmark.looper r8 --split test --execute
python -m benchmark.looper r32 --split test --execute
python -m benchmark.compare --split test
```

## Evaluation protocol

- **Splits.** Seed 42 fixes the shuffle. Reserve 10 distinct validation queries per class from 10,003 training rows. Exclude 25 train rows overlapping test and nine additional matches to validation after case folding and word extraction. This leaves 9,199 training rows. All 3,080 official test rows are retained. Test text is used for overlap checking only during preparation.
- **Training.** One epoch, batches of 16, AdamW at 0.0001, gradient norm limit 1.0. Only the answer and end token contribute to cross-entropy. Rank is the sole requested change between adapter configurations. The SDK does not expose a training seed here, so backend variation remains possible.
- **Throughput.** The client can queue one extra batch. Looper orders operations in a single run by submission sequence. The client alternates backward passes and optimizer updates and checks every result before saving. The largest full-run batch sets the training capacity at 7,218 tokens per step. Both ranks process the same examples. Training tokens per second use SDK token counts if complete, otherwise the local tokenizer count. The logged target count covers only the supervised tokens. For cost comparisons, record actual training charges and separate evaluation and session fees.
- **Scoring.** Every Qwen variant sees the same ordered label list, non-thinking chat prompt, and greedy decoding limit of 32 tokens. Only surrounding whitespace and the final end token are removed. Unknown strings count as misses. Macro F1 includes all 77 intents.
- **Decision.** Compare validation macro F1 first, then accuracy and training cost. Prefer rank 8 if rank 32 has no reliable advantage. Check both against the untuned model and the much cheaper lexical baseline. A single run per rank cannot quantify training variance.
- **Uncertainty.** For each completed pair, the comparison reports accuracy change in percentage points with a 95% percentile interval from 10,000 paired bootstrap samples stratified by intent. The interval reflects query sampling only. The comparison checks ordered split hashes and writes changed outcomes by query index in `runs/<split>/`.
- **Timing.** Training wall time includes SDK round trips and excludes resource allocation and checkpoint upload. Evaluation time includes sampler startup. Peak GPU memory stays null unless measured on the hosted trainer. If available, record its GiB value in the validation metrics and document its source. Local RAM cannot substitute for GPU memory.

## Recovery and review

Logs, predictions and checkpoint metadata stay under the ignored `runs/` directory. When evaluation fails after saving, check checkpoint readiness and rerun the same command to reuse the checkpoint. An interrupted training loop with no checkpoint cannot resume. Check the dashboard for running jobs before restarting. Archive existing run folders before changing the prompt, model, data or optimizer. Completed hosted results are protected from accidental reruns.

Before sharing results, review the aggregate comparison and record the measured cost, the most informative error pair, and one limitation. Keep raw logs, account details and keys private.

## Resources

[Banking77 by PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) · [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [Looper SDK](https://pypi.org/project/goaly-looper/0.1.0b11/) · [Goaly SFT tutorial](https://github.com/goalyinc/looper-cookbook/blob/main/tutorials/201_first_sft.ipynb)
