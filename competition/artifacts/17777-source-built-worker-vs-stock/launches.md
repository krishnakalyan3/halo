# Paired launches for job 17777

| Launch | Text tokens/s | Timed seconds | Evidence |
| --- | ---: | ---: | --- |
| Discarded warm-up, head | 9,338,553.0 | 11.205 | [Recording](sample/warm-up-head/recording.json) · [Log](sample/warm-up-head/launch.log) |
| Discarded warm-up, base | 3,748,298.6 | 27.917 | [Recording](sample/warm-up-base/recording.json) · [Log](sample/warm-up-base/launch.log) |
| Base 1 | 3,825,150.1 | 27.356 | [Recording](sample/base-1/recording.json) · [Log](sample/base-1/launch.log) |
| Head 1 | 9,481,420.2 | 11.036 | [Recording](sample/head-1/recording.json) · [Log](sample/head-1/launch.log) |
| Head 2 | 8,767,347.1 | 11.935 | [Recording](sample/head-2/recording.json) · [Log](sample/head-2/launch.log) |
| Base 2 | 3,760,033.0 | 27.830 | [Recording](sample/base-2/recording.json) · [Log](sample/base-2/launch.log) |
| Base 3 | 3,834,481.0 | 27.290 | [Recording](sample/base-3/recording.json) · [Log](sample/base-3/launch.log) |
| Head 3 | 9,052,678.1 | 11.559 | [Recording](sample/head-3/recording.json) · [Log](sample/head-3/launch.log) |
| Head 4 | 9,331,133.8 | 11.214 | [Recording](sample/head-4/recording.json) · [Log](sample/head-4/launch.log) |
| Base 4 | 4,038,192.3 | 25.913 | [Recording](sample/base-4/recording.json) · [Log](sample/base-4/launch.log) |
| Base 5 | 3,860,187.5 | 27.108 | [Recording](sample/base-5/recording.json) · [Log](sample/base-5/launch.log) |
| Head 5 | 8,867,550.8 | 11.800 | [Recording](sample/head-5/recording.json) · [Log](sample/head-5/launch.log) |

Slurm ran the comparison on dgx14 with logical CPUs 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 (one per allocated core). Incumbent `f46dfdbb0bd1217101ed308fd449485d0602d01e` and trial `a1cdabc52f2dc5dc6befff3b34fcfc7a33570cc3` matched on all 74 reference-kit provenance entries. The paired result records the base commit for its Git archive. Both used datasets 5.2.0, pyarrow 24.0.0, python 3.12.3, tokenizers 0.23.3, transformers 5.26.0. [Tested change](tested-change.patch)

After one discarded warm-up per side, 5 measured repeats per side gave medians of 3,834,481.0 and 9,052,678.1 text tokens/s. The raw change was +136.09% (2.360861×). The kit emitted 2.360861× with a 10.24% noise margin. The median launch-to-exit times were 44.6 s and 29.1 s. [Kit report](report.txt)

Every launch processed 100,000 documents and 104,641,091 tokens. All 12 recordings have the same 391 ordered blocks and content SHA-256 `2302182d59ddcbff38381957cfbe464e72e473f94ac58835da16a0c783154a82`. The kit reported inputs passed, batch digests passed, cold launches passed, whole launch passed. [Full paired result](result.json)

[Executed Slurm script](runner.sbatch)

[Slurm allocation](allocation.tsv) · [Container image and actual CPU IDs](runtime.txt)

The independent audit recomputes the stock comparison from each process recording and the completed Slurm log. [Verification results](https://github.com/krishnakalyan3/halo-private/blob/b2d413b4f961/competition/profiling/official-tokenization-audit/17777.json) · [Replay instructions](https://github.com/krishnakalyan3/halo-private/blob/b2d413b4f961/competition/profiling/official-tokenization-audit/README.md)

A separate clean replay reproduced the complete token IDs, pinned source and reference config, then ran the tokenization, dataset and convention suites. [Job 17778 clean-replay receipt](https://github.com/krishnakalyan3/halo-private/blob/b2d413b4f961/competition/profiling/official-tokenization-audit/17778.json)
