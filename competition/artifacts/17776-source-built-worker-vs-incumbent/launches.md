# Paired launches for job 17776

| Launch | Text tokens/s | Timed seconds | Evidence |
| --- | ---: | ---: | --- |
| Discarded warm-up, head | 9,311,718.3 | 11.238 | [Recording](sample/warm-up-head/recording.json) · [Log](sample/warm-up-head/launch.log) |
| Discarded warm-up, base | 6,588,223.9 | 15.883 | [Recording](sample/warm-up-base/recording.json) · [Log](sample/warm-up-base/launch.log) |
| Base 1 | 6,581,016.6 | 15.900 | [Recording](sample/base-1/recording.json) · [Log](sample/base-1/launch.log) |
| Head 1 | 8,678,890.3 | 12.057 | [Recording](sample/head-1/recording.json) · [Log](sample/head-1/launch.log) |
| Head 2 | 9,012,547.8 | 11.611 | [Recording](sample/head-2/recording.json) · [Log](sample/head-2/launch.log) |
| Base 2 | 6,732,708.7 | 15.542 | [Recording](sample/base-2/recording.json) · [Log](sample/base-2/launch.log) |
| Base 3 | 7,128,407.1 | 14.679 | [Recording](sample/base-3/recording.json) · [Log](sample/base-3/launch.log) |
| Head 3 | 8,750,771.3 | 11.958 | [Recording](sample/head-3/recording.json) · [Log](sample/head-3/launch.log) |
| Head 4 | 8,837,611.0 | 11.840 | [Recording](sample/head-4/recording.json) · [Log](sample/head-4/launch.log) |
| Base 4 | 6,713,825.3 | 15.586 | [Recording](sample/base-4/recording.json) · [Log](sample/base-4/launch.log) |
| Base 5 | 6,717,020.2 | 15.578 | [Recording](sample/base-5/recording.json) · [Log](sample/base-5/launch.log) |
| Head 5 | 8,828,479.9 | 11.853 | [Recording](sample/head-5/recording.json) · [Log](sample/head-5/launch.log) |

Slurm ran the comparison on dgx14 with logical CPUs 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 (one per allocated core). Incumbent `f6775d40a5c5ed1f61567980d4623cb6b8f3ee9f` and trial `a1cdabc52f2dc5dc6befff3b34fcfc7a33570cc3` matched on all 74 reference-kit provenance entries. The paired result records the base commit for its Git archive. Both used datasets 5.2.0, pyarrow 24.0.0, python 3.12.3, tokenizers 0.23.3, transformers 5.26.0. [Tested change](tested-change.patch)

After one discarded warm-up per side, 5 measured repeats per side gave medians of 6,717,020.2 and 8,828,479.9 text tokens/s. The raw change was +31.43% (1.314345×). The kit emitted 1.314345× with a 5.15% noise margin. The median launch-to-exit times were 32.8 s and 28.8 s. [Kit report](report.txt)

Every launch processed 100,000 documents and 104,641,091 tokens. All 12 recordings have the same 391 ordered blocks and content SHA-256 `2302182d59ddcbff38381957cfbe464e72e473f94ac58835da16a0c783154a82`. The kit reported inputs passed, batch digests passed, cold launches passed, whole launch passed. [Full paired result](result.json)

[Executed Slurm script](runner.sbatch) · [Historical cache fixture](test-source-blob.txt) · [Parquet reader runtime](parquet-runtime.json) · [Data source, Parquet and cache checks](parquet-reader-tests.txt) · [Post-timing tests](focused-tests.txt) · [Ruff](ruff.txt) · [Native text tokenization checks](native-text-tokenization-tests.txt)

[Slurm allocation](allocation.tsv) · [Container image and actual CPU IDs](runtime.txt)

## Independent parity

The independent scalar-tokenizer probe ran outside the timed comparison with separate caches. Both reports match byte for byte (SHA-256 `7788078440ed4fd87cbe0ef3a7556d7160bb54a9ac774588c431159f4149a334`). The 2,348-row fixture covered 6 cases, including EOS, packing and all-invalid input. Each successful tokenization case checked ordered IDs, masks and feature types. [Incumbent report](parity/incumbent.json) · [Incumbent log](parity/incumbent.txt) · [Trial report](parity/trial.json) · [Trial log](parity/trial.txt) · [Probe source](parity/probe.py.txt)

## Skewed contiguous input

The scalar-oracle outputs matched. The worker partition stayed the same. [Base partitions and output](parity/byte-shards/base.json) · [Base log](parity/byte-shards/base.txt) · [Candidate partitions and output](parity/byte-shards/candidate.json) · [Candidate log](parity/byte-shards/candidate.txt) · [Shard diagnostic source](parity/byte-shards/probe.py.txt)

The independent audit compares each raw launch with the original Git files, recomputes the noise threshold and gain, and records the post-clock checks. [Verification results](https://github.com/krishnakalyan3/halo-private/blob/b2d413b4f961/competition/profiling/official-tokenization-audit/17776.json) · [Replay instructions](https://github.com/krishnakalyan3/halo-private/blob/b2d413b4f961/competition/profiling/official-tokenization-audit/README.md)
