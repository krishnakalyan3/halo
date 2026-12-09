# Mistral Small 4 tokenization CPU profile

The Arrow filter removes a second pass that converts tokenized columns into Python values. In the upstream run, sixteen filter workers used **68.71 CPU-seconds** altogether. A single function, `PythonArrowExtractor.extract_column`, accounted for 65.37 of those seconds. In the candidate, one driver call to `_filter_raw_text_rows` took **0.05 cumulative CPU-seconds**. Both emitted the same token sequence. [Upstream filter](https://github.com/whitecircle/halo/blob/f46dfdbb0bd1217101ed308fd449485d0602d01e/halo/data/preprocessed/tokenization.py#L107) · [Candidate filter](https://github.com/krishnakalyan3/halo-private/blob/78c6da26c0146f12b04702771a754ab2b41a5d8f/halo/data/preprocessed/tokenization.py#L109) · [Download SQLite, gzip-compressed](cpu-profile.sqlite.gz)

| Measured quantity | Upstream `f46dfdbb` | Candidate `78c6da26` |
| --- | ---: | ---: |
| Instrumented reference stage, wall seconds | 34.679 | 28.465 |
| Reference stage, process-tree CPU-seconds | 383.057 | 310.188 |
| Tokenize-worker process CPU-seconds, 16 workers per side | 295.12 | 296.13 |
| Tokenizer backend `encode_batch`, self CPU-seconds | 181.47 | 181.94 |
| Calls to `encode_batch` | 100,000 | 100,000 |
| Arrow writer `OptimizedTypedSequence._arrow_array`, cumulative CPU-seconds | 61.46 | 61.73 |

The tokenizer backend remains the largest single cost in the tokenization workers. A further experiment worth measuring is to send multiple documents per backend call and check the output against the same ordered digests, including EOS and truncation edge cases. The Arrow writer is a second target. Its measured cumulative times include time spent in helpers that infer data types. [Raw-text processor](https://github.com/whitecircle/halo/blob/f46dfdbb0bd1217101ed308fd449485d0602d01e/halo/data/pipeline/text_rows.py#L201)

[Uninstrumented benchmark result](../artifacts/17656-signed-indices/report.txt) · [Competition experiment table](../HILL_CLIMB.md)

## Measurement and checks

Slurm job **17667** completed on `dgx16` in 4 min 37 s. It used rootless Docker, no GPUs, and physical cores 0–15, one hardware thread per core. The separate replay job 17663 overlapped on `dgx14`. The earlier uninstrumented comparison on `dgx14` measured a **1.220× reference-kit gain** for these commits. Following the training-tuner workflow, profiling used the workload’s original reference runner. Each side received one cold launch with fresh Hugging Face and dataset caches. [Training workflow](https://github.com/google-pytorch/tpu-agent-suite/blob/f2c4f6724b5e07cd8670d2e4cbcc42e4fe65b8f0/package/skills/tpu-training-tuner/SKILL.md) · [Training package](https://github.com/google-pytorch/tpu-agent-suite/blob/f2c4f6724b5e07cd8670d2e4cbcc42e4fe65b8f0/package/package.train.json) · [Allocation](affinity.json) · [Image ID](image-id.txt) · [Slurm accounting](slurm-accounting.tsv)

The pin, toolkit versions, tokenizer checksum and input-file checksum matched. Both sides processed 100,000 documents into 104,641,091 tokens, matching all 391 ordered digest blocks. The output SHA-256 was `2302182d59ddcbff38381957cfbe464e72e473f94ac58835da16a0c783154a82`. This corpus retained every input row. A mixed-rejection corpus exercises the candidate’s index allocation and selection path separately. [Base recording](base/recording.json) · [Candidate recording](head/recording.json)

Yappi 1.7.6 measured the main Python thread of each driver and pool process. Process totals include any other threads, and lifetime elapsed times include blocked waits. The raw function profiles also span imports and final digest generation outside the timed reference stage. Each side recorded all 16 tokenization workers. The baseline also recorded 16 filter workers. The database includes 53 processes, 26,101 distinct functions, 84,328 per-process function costs and 182,797 call edges. Self time is additive within a process. Cumulative time includes callees. Native tokenization is attributed to its Python-visible backend boundary.

A separate sampler recorded **2,720 per-core intervals** at about one second each across both driver lifetimes. The lifetime non-idle/non-I/O-wait share ranged from 25.2–77.7% across upstream cores and 21.9–76.1% across candidate cores. These kernel counters include all activity on the allocated CPUs. The process-tree CPU totals in the table cover the narrower reference stage.

SQLite integrity and foreign-key checks passed. Every recorded call time was nonnegative. Attributed function self time stayed within the corresponding main-thread CPU budget for every process. The replayed function costs account for 99.9% of each driver's main-thread CPU and effectively 100% in every tokenization and filter worker.

## Query the profile

The archive expands to 23,576,576 bytes. The uncompressed database SHA-256 is `052688e3255ee7b2b10236d9b1894743b236ca5006340cd66474b4bee66ac335`. Run this example from the report directory with the compressed archive present.

```bash
gzip -dc cpu-profile.sqlite.gz > queried-profile.sqlite
python - <<'PY'
import sqlite3
with sqlite3.connect("file:queried-profile.sqlite?mode=ro", uri=True) as db:
    for row in db.execute("""
        SELECT side, phase, name, calls, round(self_cpu_s, 2)
        FROM hotspots
        WHERE name LIKE '%encode_batch%' AND phase = 'tokenize worker'
           OR name = 'PythonArrowExtractor.extract_column' AND phase = 'filter worker'
        ORDER BY side, self_cpu_s DESC
    """):
        print(row)
PY
```

The query returns upstream and candidate tokenizer costs and the upstream column-extraction cost. The `calls` table relates callers to callees. The `processes` table provides CPU and elapsed time by PID. The `core_intervals` table preserves per-core user, system, idle, I/O wait and other kernel counters.

## Profiling attempts

| Slurm job | Outcome |
| --- | --- |
| 17657, 17659 | The profiler's first two jobs received a different CPU allocation from the existing Docker daemon on dgx14. Both stopped before measurement. |
| 17662, 17660 | The preflight found no cached Halo image on dgx16. The export staged the same verified image used for scoring. |
| 17661 | Both revisions ran on dgx16 while the other loop ran on dgx14. Token hashes matched. Inconsistent driver timings prompted a second capture. |
| 17667 | A thread-aware Yappi CPU capture recorded both revisions, including workers and one-second per-core samples. The database above contains this capture. |
