# Mistral tokenization CPU profile

[Download the compressed SQLite database](cpu-profile.sqlite.gz). Slurm job 17667 profiled stock Halo (`f46dfdbb`) and the accepted Arrow filter (`78c6da26`) on 16 physical CPU cores on `dgx16`. Each ran the same 100,000 documents from fresh caches with the same rootless Docker image. Both emitted 104,641,091 token IDs with identical ordered output hashes.

## What used CPU time

| Measurement | Upstream | Arrow filter |
| --- | ---: | ---: |
| Separate filter workers | 16 | 0 |
| Process CPU time summed over those workers | 68.71 s | — |
| CPU time inside Arrow-to-Python column extraction in those filter workers | 65.37 s | — |
| Native tokenizer calls (`encode_batch`) | 100,000 | 100,000 |
| CPU time inside those calls, summed across tokenizer workers | 181.47 s | 181.94 s |

Upstream materialized token lists in Python to decide which rows to discard. The corrected filter reads the first attention-mask value in Arrow. The candidate’s filter call took 0.05 CPU-seconds in the driver. Native encoding remains the largest observed worker cost. A future batching experiment could test whether fewer calls reduce that cost while preserving document boundaries and EOS behavior. The separate experiment suppressing unused tokenizer outputs measured 1.000× against the corrected filter.

Summed worker CPU time can exceed elapsed wall time because workers run in parallel. The competition manifest takes its **1.2204×** gain from job 17656, which ran the official comparator on `dgx14` without profiling. [Uninstrumented comparison](../artifacts/17656-signed-indices/report.txt) · [All optimization attempts](../HILL_CLIMB.md)

## Query the profile

```sh
gzip -dk cpu-profile.sqlite.gz
sqlite3 -header -column cpu-profile.sqlite   'SELECT side, phase, name, round(self_cpu_s, 2) AS cpu_s, calls
   FROM hotspots
   WHERE phase IN ("tokenize worker", "filter worker")
   ORDER BY self_cpu_s DESC LIMIT 12;'
```

The uncompressed database is 23,576,576 bytes. Its SHA-256 is `052688e3255ee7b2b10236d9b1894743b236ca5006340cd66474b4bee66ac335`. SQLite integrity and foreign-key checks passed. The independent reviewer checked driver and worker times against per-thread CPU measurements. Python-visible native functions appear as a single call boundary.

## Profiling attempts

| Slurm job | Outcome |
| --- | --- |
| 17657, 17659 | The profiler's first two jobs received a different CPU allocation from the existing Docker daemon on dgx14. Both stopped before measurement. |
| 17662, 17660 | The preflight found no cached Halo image on dgx16. The export staged the same verified image used for scoring. |
| 17661 | Both revisions ran on dgx16 while the other loop ran on dgx14. Token hashes matched. Inconsistent driver timings prompted a second capture. |
| 17667 | A thread-aware Yappi CPU capture recorded both revisions, including workers and one-second per-core samples. The database above contains this capture. |

The profiling loop follows the Google TPU Agent Suite training tuner's practice of profiling a baseline, checking a change against the same workload and preserving the evidence. The instruments here target CPU tokenization. [Training package](https://github.com/google-pytorch/tpu-agent-suite/blob/f2c4f6724b5e07cd8670d2e4cbcc42e4fe65b8f0/package/package.train.json) · [Training tuner](https://github.com/google-pytorch/tpu-agent-suite/blob/f2c4f6724b5e07cd8670d2e4cbcc42e4fe65b8f0/package/skills/tpu-training-tuner/SKILL.md) · [Yappi](https://github.com/sumerc/yappi)
