# Banking77 experiment log

## Full-list validation

All three Qwen3.5-4B runs used the same ordered 770 validation queries, with 10 per intent. Each adapter completed all 575 updates and trained on 4,075,002 tokens, including 47,609 supervised targets. The SDK reported both counts. Peak GPU memory was unavailable.

| Variant | Correct | Accuracy | Macro F1 | Invalid | Training (s) | Tokens/s | Evaluation (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 526 | 68.31% | 66.48% | 5 | — | — | 194.80 |
| Rank 8 | 687 | 89.22% | 89.14% | 1 | 996.49 | 4,089.35 | 217.45 |
| Rank 32 | 688 | 89.35% | 89.31% | 1 | 1,087.33 | 3,747.70 | 209.48 |

Rank 32 gained one net correct answer over rank 8 and took 90.84 seconds longer to train. Both adapters confused card arrival with delivery estimates on four queries each. The base model made that error eight times. Aggregate counts cannot identify which individual errors changed. Run `python -m benchmark.compare` with the local prediction files for paired changes and intervals.

## December training tokens

| Workload | Calculation | Tokens |
| --- | ---: | ---: |
| Completed smoke runs | 7,095 + 14,221 | 21,316 |
| Serial and queued pilot | 2 × 142,017 | 284,034 |
| One-pass runs at ranks 8 and 32 | 2 × (4,075,002 + 505,790) | 9,161,584 |
| Two-pass runs at rank 32 | 8,150,004 + 1,011,580 | 9,161,584 |
| **Total** | | **18,628,518** |

This total matches the reported December LoRA training volume. At the billed rate of $0.37 per million, it corresponds to $6.89 in training token charges before credits. Individual charges are calculated from token counts using that common rate. Sampling and session charges are separate. The training-set probe and test evaluations reused existing checkpoints.

## Queueing pilot

We applied Goaly's [operation ordering technique](https://github.com/goalyinc/looper-cookbook/blob/main/tutorials/203_operations.ipynb) with [one extra update queued](https://github.com/goalyinc/looper-cookbook/blob/main/tutorials/204_sft_loop.ipynb). Each mode started a separate rank-32 trainer using the same 320 examples, 20 batches and 142,017 tokens.

| Mode | Training (s) | Total (s) | Tokens/s | Tokens/s after step 2 | Target-weighted loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial | 112.01 | 141.01 | 1,267.9 | 3,041.1 | 0.21943 |
| Queued | 98.69 | 125.34 | 1,439.0 | 4,080.2 | 0.22025 |

One pair showed 1.135× throughput overall and 1.342× after the first two steps. Startup and service conditions can vary. Both modes processed the same token volume. At the billed rate, the training token charge was $0.0525 per mode.

## Looper feedback

- A rank-32 smoke sampler stopped during startup without a diagnostic reason in the exception. Retrying with the saved checkpoint completed all eight predictions with zero additional training rows.
- The server rejected an explicit `after` dependency within the same run. Submission order worked. An SDK example or client-side check for this restriction would help.
- Step one took 66.71 s serially and 65.64 s queued. Steps 3–20 averaged 2.33 s and 1.74 s, respectively. Separate startup timing would make short comparisons easier to interpret.
- [Choosing settings](https://looper.goaly.ai/wiki/choosing-settings.html) describes higher ranks as more expensive. The reported token rate was identical at ranks 8 and 32 for this model. Clarifying when compute requirements affect the price would help users plan runs.

## Short-prompt findings

Both short runs used 505,790 training tokens and 47,609 supervised targets over 575 updates. At the billed rate of $0.37 per million, the token charge falls from $1.5078 to $0.1871 per adapter. Session and sampling charges are separate. The two short runs averaged 1.60 and 1.35 seconds per update at ranks 8 and 32, including the first step. These timings cannot establish a fixed latency floor.

| Validation comparison | Accuracy change (pp) | Paired 95% interval (pp) | Fixed | Regressed |
| --- | ---: | ---: | ---: | ---: |
| Rank 8 short vs full | −2.86 | −4.81 to −1.04 | 25 | 47 |
| Rank 32 short vs full | −0.65 | −2.34 to +1.17 | 27 | 32 |
| Rank 32 vs rank 8, short | +2.34 | +1.04 to +3.64 | 26 | 8 |

The short prompt has precedent in [a Qwen2.5 experiment](https://github.com/alphindas/banking77-lora-intent) and [a Qwen3 experiment](https://github.com/Legend2006H/lora-qwen3-banking77). This comparison measures the effects of rank and prompt length on the same Looper workload. Each interval describes sampling uncertainty over queries, with only one trained checkpoint per configuration.

## Deposit error analysis

The one-pass rank-32 short adapter got 683 of 770 validation queries right, five fewer than the full prompt. The deposit class alone accounted for six fewer correct answers. On the remaining 760 queries, the short adapter got 683 right and the full adapter got 682 right.

| Validation variant | Correct deposits out of 10 | Routed to bank transfer | Deposit predictions across 770 |
| --- | ---: | ---: | ---: |
| Rank 8 full | 7 | 1 | 7 |
| Rank 32 full | 6 | 1 | 6 |
| Rank 8 short | 0 | 8 | 0 |
| Rank 32 short | 0 | 10 | 0 |

The local audit decoded all 171 deposit targets correctly and verified their supervision masks. In a separate training-set probe, rank 32 short produced zero correct deposit labels. It returned the bank-transfer balance label 166 times (97.08%), transfer timing twice, and three other intents once each. This was an inference-only check of the existing checkpoint. It measures fit on seen queries and is excluded from validation and test scores.

## Two-pass follow-up

The short adapter improved from 683 to 712 correct validation answers. Seven of the 29 net gains came from the deposit intent. The full version reached 714. Both used a new peak learning rate, cosine decay and a reshuffled second pass. With both checkpoints fixed, the short version reached 2,905/3,080 on test and the full version reached 2,910/3,080. Both models classified at least one query correctly for every intent.

Both adapters confused a reverted top-up with a failed top-up five times on test. The short model also routed four unrecognized card payments to the compromised-card intent. These are candidates for manual review with a domain specialist before routing real customers. The matching error counts alone cannot establish that the two adapters missed the same queries.

## Reproduction notes

- Run `python -m benchmark.efficiency` to inspect the pilot plan. The flags `--execute serial` and `--execute queued` each submit a separate paid run.
- After the four one-pass validation runs, `python -m benchmark.diagnose` checks stored predictions and masks locally. Add `--cosine` for the follow-up. The optional `--probe-train` flag spends sampling credits on the selected short checkpoint and caches results separately.
- If sampling fails after a checkpoint is saved, check its publication status and repeat the same command. Before entering a key, confirm the plan shows zero training examples. If training stopped before a checkpoint was saved, check for an active hosted session before starting over.
- `python -m benchmark.evidence --export` builds the published grouped counts from the two original test prediction files after checking their identities and metrics. For fresh experiments, use `python -m benchmark.compare --split test` to compute a new comparison. Keep the published files separate from new measurements.
