# Mistral raw-text tokenization experiment log

The reference row `mistral-small-4-tokenization-cpu16` processes 100,000 FineWeb-Edu documents with the Mistral Small 4 tokenizer. Its clock covers tokenizer initialization, sample loading and tokenization. Each launch uses 16 pinned CPU cores. A paired comparison discards one warm-up per side and compares the medians of three interleaved cold launches per side. [Reference row](../scripts/benchmarks/reference/rows.yaml) · [Measurement code](../scripts/benchmarks/reference/preparation.py)

## Runs

All jobs below ran or were queued on December 9, 2026. Commit `f46dfdbb` is upstream Halo 1.3.1. Commit `fc634760` adds competition metadata and retains the same tokenizer implementation. Commit `ed4f57d3` changes the production rejection filter to inspect Arrow attention masks. Slurm accounting supplies job states. The job logs and recordings supply measurements. Only completed paired comparisons have an emitted gain. White Circle has not issued a score.

| Slurm job | Experiment and code under test | State and checks | Base / head median (text tokens/s) | Kit gain | Decision and evidence |
| --- | --- | --- | ---: | ---: | --- |
| 17624 | Pull Halo’s release image with rootless Docker | Registry pull failed at its rate limit. | | | Build the image from the pinned upstream source. |
| 17627 | Build the Halo 1.3.1 Blackwell image from upstream `f46dfdbb` | Completed on dgx14. | | | Image ID `sha256:88667eba8701a234a6bf2693159c26e687841e4d905132c2875c8c024739e6e9`. |
| 17635 | Stock setup, image built from `f46dfdbb` | Failed before measurement. The affinity assertion saw 32 logical CPUs for 16 physical cores. | | | Select one logical CPU per allocated core. |
| 17636 | Queued stock setup attempt | Cancelled before Slurm assigned a node (0 s elapsed). | | | There was no benchmark launch. |
| 17637 | Stock setup, `f46dfdbb`, with corrected CPU selection | Failed before measurement. CPUs 0–15 were selected, but the reference kit could not import `tests`. | | | Make checkout modules importable in the container. |
| 17638 | Standalone stock baseline, `f46dfdbb` | Completed. Warm-up and three repeats produced matching output digests and 104,641,091 tokens. | 3,821,782 / — | | Keep as a throughput preview. The three measured rates were 4,048,866, 3,821,782 and 3,734,337. |
| 17639 | Standalone stock baseline, `f46dfdbb`, with memory sampling | Completed. The four launches reproduced the output digest from 17638. | 3,878,994 / — | | Measured rates were 3,994,905, 3,829,589 and 3,878,994. Peak Slurm batch memory was 9.13 GiB including filesystem cache and Docker. |
| 17640 | First stock paired attempt, upstream versus metadata-only checkout | Cancelled during the head warm-up. No paired result was written. | | | Restarted the comparison in 17641. The log records the upstream image SHA but does not independently identify the head SHA. |
| 17641 | Stock paired baseline, `f46dfdbb` versus `fc634760` | Completed. Inputs, batch digests, cold launches and whole-launch timing passed on every repeat. | 3,838,501.2 / 3,808,914.7 | 1.000× | Raw head/base ratio was 0.9923× (−0.77%), within the kit's 4.73% noise margin. Use as the paired baseline. [Report](artifacts/mistral-tokenization-baseline/report.txt) · [Result](artifacts/mistral-tokenization-baseline/result.json) |
| 17642 | Clean baseline reproduction, upstream and metadata-only trees used for 17641 | Completed. Single-run batch digests matched. Ruff passed. The conventions suite reported 801 passed and 4 skipped. | | | Individual rates were 3,656,616 and 3,859,613. Cold commands took 86.207 and 82.671 s. Retain as reproducibility evidence. [Base](artifacts/mistral-tokenization-baseline/reproduction/base-measure.json) · [Head](artifacts/mistral-tokenization-baseline/reproduction/candidate-measure.json) · [Cold timings](artifacts/mistral-tokenization-baseline/reproduction/) |
| 17649 | Arrow rejection filter, `f46dfdbb` versus `ed4f57d3` | Completed. Inputs, batch digests, cold launches and whole-launch timing passed on every repeat. | 3,745,008.7 / 4,996,573.2 | 1.3342× | Reject this revision after the mixed-input regression in 17650. The raw median ratio and emitted gain agree (+33.42%), outside the 7.58% noise margin. Median launch-to-exit time fell from 46.2 s to 39.4 s. [Report](artifacts/17649-arrow-filter/report.txt) · [Result](artifacts/17649-arrow-filter/result.json) |
| 17650 | Clean candidate reproduction and tests, `ed4f57d3` | Failed a mixed-input regression after the clean replay. Ruff passed. Focused tests reported 1 failure, 23 passes and 17 skips. | | | Base and candidate fresh-cache commands took 86.207 and 79.958 s. Their batch digests matched. Unsigned selected indices caused a dataset slice across worker shards to fail. Corrected in `78c6da26`. [Failed regression](artifacts/17649-arrow-filter/tests-17650/tokenization-tests.txt). [Replay](artifacts/17649-arrow-filter/reproduction/) |
| 17654 | Additional change, `ed4f57d3` versus `ac62675e`: request only token IDs from the standard Hugging Face tokenizer | Cancelled at startup after the parent failed the mixed-input regression. | | | No gain recorded. Replaced by 17658, whose two commits include the signed-index fix. |
| 17655 | Corrected Arrow filter, `78c6da26`: cast selection indices to signed 64-bit values for datasets | Passed Ruff and focused tests (24 passed, 17 skipped because optional tokenizers were unavailable locally). | | | The cross-shard rejection regression now passes. [Focused tests](artifacts/17656-signed-indices/tests-17655/tokenization-tests.txt). |
| 17656 | Upstream `f46dfdbb` versus corrected Arrow filter `78c6da26` | All four kit checks passed. All eight launches produced identical token IDs. | 3,908,500.1 / 4,769,854.2 | **1.2204×** | Accept. The 22.04% throughput gain exceeds the 4.16% noise margin. The full launch saved 6.6 s. [Report](artifacts/17656-signed-indices/report.txt) · [Raw result](artifacts/17656-signed-indices/result.json) |
| 17658 | Incremental trial, corrected filter `78c6da26` versus `933a11ed` with unused HF tokenizer outputs disabled | Completed. All four kit checks passed. The independent reviewer verified the medians and matching ordered digests. | 4,680,696.6 / 4,688,757.7 | **1.000×** | Discard the extra code. The raw ratio of 1.0017× (+0.17%) is within the 11.50% noise margin. [Report](artifacts/17658-unused-outputs/report.txt) · [Tested change](artifacts/17658-unused-outputs/tested-change.patch) · [Focused tests](artifacts/17658-unused-outputs/focused-tests.txt). |
| 17663 | Clean upstream-command replay and full CPU convention tests on `78c6da26` | Completed. Ruff passed. Focused tests: 24 passed, 17 skipped. CPU conventions: 801 passed, 4 skipped. [Test logs](artifacts/17656-signed-indices/tests-17663/). | | | The command from empty caches took 82.339 s on the candidate (base job 17642 took 86.207 s). The batch, dataset and tokenizer digests matched. [Clean measures](artifacts/17656-signed-indices/reproduction). |

## Verification

An independent reviewer compared the first candidate with upstream. The reference-kit Git tree matches on both sides (`b151228335262b003a3db31267d78bed8141ef42`). The production code still tokenizes every input. The Arrow filter reads the first attention-mask value, which distinguishes valid rows from the zero or empty masks emitted by Halo’s raw-text processor. On datasets containing rejections, the retained-row indices use additional host memory. The independent audit of job 17649 verified all 74 reference-kit entries. It recomputed a 1.3341953713× median throughput gain and a 7.578663% noise margin. Every launch produced 104,641,091 tokens with the same 391 ordered output blocks and the same content SHA-256, `2302182d59ddcbff38381957cfbe464e72e473f94ac58835da16a0c783154a82`. [Result and checks](artifacts/17649-arrow-filter/result.json) · [Per-launch recordings](artifacts/17649-arrow-filter/sample/)

All eight launches recorded 16 map workers pinned to CPUs 0–15. The process tree used a median 68.2% of the pinned CPU capacity on base and 70.3% on head during the timed stage. These are aggregate CPU-time measurements. The recordings contain no individual-core utilization samples or cgroup CPU-time counters. [CPU accounting](artifacts/17649-arrow-filter/report.txt)

The independent reviewer recomputed the accepted gain from the recordings of job 17656. All 74 reference-kit provenance entries matched the code, and all 391 ordered digest blocks matched in every launch. The measured stage saved 4.84 seconds. The scored job finished before the profiling image export began on the same node.

The separate profiling loop on dgx16 recorded 65.37 CPU-seconds of Arrow-to-Python column extraction in the stock filter workers. The accepted implementation eliminated that worker pool. The remaining tokenizer made 100,000 native encoding calls on each revision. [Profile attempts, SQL query and SQLite download](profiling/README.md)

## Stock paired launches

Job 17641 produced 104,641,091 tokens in each launch. Each linked recording includes the ordered output digest. The table follows actual execution order. [Paired summary](artifacts/mistral-tokenization-baseline/report.txt)

| Launch | Text tokens/s | Timed seconds | Recording |
| --- | ---: | ---: | --- |
| Head warm-up, discarded | 3,716,012.5 | 28.160 | [Head warm-up](artifacts/mistral-tokenization-baseline/sample/warm-up-head/recording.json) |
| Base warm-up, discarded | 3,782,119.2 | 27.667 | [Base warm-up](artifacts/mistral-tokenization-baseline/sample/warm-up-base/recording.json) |
| Base 1 | 3,838,501.2 | 27.261 | [Base 1](artifacts/mistral-tokenization-baseline/sample/base-1/recording.json) |
| Head 1 | 3,808,914.7 | 27.473 | [Head 1](artifacts/mistral-tokenization-baseline/sample/head-1/recording.json) |
| Head 2 | 3,786,427.7 | 27.636 | [Head 2](artifacts/mistral-tokenization-baseline/sample/head-2/recording.json) |
| Base 2 | 3,781,300.9 | 27.673 | [Base 2](artifacts/mistral-tokenization-baseline/sample/base-2/recording.json) |
| Base 3 | 3,922,358.8 | 26.678 | [Base 3](artifacts/mistral-tokenization-baseline/sample/base-3/recording.json) |
| Head 3 | 3,842,150.6 | 27.235 | [Head 3](artifacts/mistral-tokenization-baseline/sample/head-3/recording.json) |

## Paired launches for job 17649

| Launch | Text tokens/s | Timed seconds | Recording |
| --- | ---: | ---: | --- |
| Discarded warm-up, head | 4,665,868.7 | 22.427 | [Recording](artifacts/17649-arrow-filter/sample/warm-up-head/recording.json) |
| Discarded warm-up, base | 3,789,637.9 | 27.612 | [Recording](artifacts/17649-arrow-filter/sample/warm-up-base/recording.json) |
| Base 1 | 3,722,727.0 | 28.109 | [Recording](artifacts/17649-arrow-filter/sample/base-1/recording.json) |
| Head 1 | 5,001,178.2 | 20.923 | [Recording](artifacts/17649-arrow-filter/sample/head-1/recording.json) |
| Head 2 | 4,704,134.8 | 22.244 | [Recording](artifacts/17649-arrow-filter/sample/head-2/recording.json) |
| Base 2 | 3,864,637.8 | 27.077 | [Recording](artifacts/17649-arrow-filter/sample/base-2/recording.json) |
| Base 3 | 3,745,008.7 | 27.941 | [Recording](artifacts/17649-arrow-filter/sample/base-3/recording.json) |
| Head 3 | 4,996,573.2 | 20.943 | [Recording](artifacts/17649-arrow-filter/sample/head-3/recording.json) |

## Paired launches for job 17656

| Launch | Text tokens/s | Timed seconds | Recording |
| --- | ---: | ---: | --- |
| Discarded warm-up, head | 5,218,740.3 | 20.051 | [Recording](artifacts/17656-signed-indices/sample/warm-up-head/recording.json) |
| Discarded warm-up, base | 3,913,443.5 | 26.739 | [Recording](artifacts/17656-signed-indices/sample/warm-up-base/recording.json) |
| Base 1 | 3,908,500.1 | 26.773 | [Recording](artifacts/17656-signed-indices/sample/base-1/recording.json) |
| Head 1 | 5,027,382.0 | 20.814 | [Recording](artifacts/17656-signed-indices/sample/head-1/recording.json) |
| Head 2 | 4,769,854.2 | 21.938 | [Recording](artifacts/17656-signed-indices/sample/head-2/recording.json) |
| Base 2 | 3,945,241.7 | 26.523 | [Recording](artifacts/17656-signed-indices/sample/base-2/recording.json) |
| Base 3 | 3,863,857.1 | 27.082 | [Recording](artifacts/17656-signed-indices/sample/base-3/recording.json) |
| Head 3 | 4,730,748.2 | 22.119 | [Recording](artifacts/17656-signed-indices/sample/head-3/recording.json) |

## Paired launches for job 17658

| Launch | Text tokens/s | Timed seconds | Recording |
| --- | ---: | ---: | --- |
| Discarded warm-up, head | 4,709,165.5 | 22.221 | [Recording](artifacts/17658-unused-outputs/sample/warm-up-head/recording.json) |
| Discarded warm-up, base | 4,701,080.9 | 22.259 | [Recording](artifacts/17658-unused-outputs/sample/warm-up-base/recording.json) |
| Base 1 | 4,658,953.0 | 22.460 | [Recording](artifacts/17658-unused-outputs/sample/base-1/recording.json) |
| Head 1 | 4,688,757.7 | 22.317 | [Recording](artifacts/17658-unused-outputs/sample/head-1/recording.json) |
| Head 2 | 4,609,108.3 | 22.703 | [Recording](artifacts/17658-unused-outputs/sample/head-2/recording.json) |
| Base 2 | 4,680,696.6 | 22.356 | [Recording](artifacts/17658-unused-outputs/sample/base-2/recording.json) |
| Base 3 | 4,870,410.4 | 21.485 | [Recording](artifacts/17658-unused-outputs/sample/base-3/recording.json) |
| Head 3 | 4,921,062.2 | 21.264 | [Recording](artifacts/17658-unused-outputs/sample/head-3/recording.json) |
