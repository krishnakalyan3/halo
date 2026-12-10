# Paired launches for job 17779

| Launch | Text tokens/s | Timed seconds | Evidence |
| --- | ---: | ---: | --- |
| Discarded warm-up, head | 8,760,084.6 | 11.945 | [Recording](sample/warm-up-head/recording.json) · [Log](sample/warm-up-head/launch.log) |
| Discarded warm-up, base | 3,778,941.3 | 27.691 | [Recording](sample/warm-up-base/recording.json) · [Log](sample/warm-up-base/launch.log) |
| Base 1 | 3,932,900.7 | 26.607 | [Recording](sample/base-1/recording.json) · [Log](sample/base-1/launch.log) |
| Head 1 | 8,803,931.8 | 11.886 | [Recording](sample/head-1/recording.json) · [Log](sample/head-1/launch.log) |
| Head 2 | 9,014,391.5 | 11.608 | [Recording](sample/head-2/recording.json) · [Log](sample/head-2/launch.log) |
| Base 2 | 3,800,463.8 | 27.534 | [Recording](sample/base-2/recording.json) · [Log](sample/base-2/launch.log) |
| Base 3 | 3,951,275.6 | 26.483 | [Recording](sample/base-3/recording.json) · [Log](sample/base-3/launch.log) |
| Head 3 | 8,795,161.8 | 11.898 | [Recording](sample/head-3/recording.json) · [Log](sample/head-3/launch.log) |
| Head 4 | 8,936,560.8 | 11.709 | [Recording](sample/head-4/recording.json) · [Log](sample/head-4/launch.log) |
| Base 4 | 4,012,164.8 | 26.081 | [Recording](sample/base-4/recording.json) · [Log](sample/base-4/launch.log) |
| Base 5 | 3,850,372.5 | 27.177 | [Recording](sample/base-5/recording.json) · [Log](sample/base-5/launch.log) |
| Head 5 | 8,703,734.5 | 12.023 | [Recording](sample/head-5/recording.json) · [Log](sample/head-5/launch.log) |

Slurm ran the comparison on dgx16 with logical CPUs 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 (one per allocated core). Incumbent `f46dfdbb0bd1217101ed308fd449485d0602d01e` and trial `a1cdabc52f2dc5dc6befff3b34fcfc7a33570cc3` matched on all 74 reference-kit provenance entries. The paired result records the base commit for its Git archive. Both used datasets 5.2.0, pyarrow 24.0.0, python 3.12.3, tokenizers 0.23.3, transformers 5.26.0. [Tested change](tested-change.patch)

After one discarded warm-up per side, 5 measured repeats per side gave medians of 3,932,900.7 and 8,803,931.8 text tokens/s. The raw change was +123.85% (2.238534×). The kit emitted 2.238534× with a 7.04% noise margin. The median launch-to-exit times were 44.6 s and 29.0 s. [Kit report](report.txt)

Every launch processed 100,000 documents and 104,641,091 tokens. All 12 recordings have the same 391 ordered blocks and content SHA-256 `2302182d59ddcbff38381957cfbe464e72e473f94ac58835da16a0c783154a82`. The kit reported inputs passed, batch digests passed, cold launches passed, whole launch passed. [Full paired result](result.json)

[Executed Slurm script](runner.sbatch)

[Slurm allocation](allocation.tsv) · [Container image and actual CPU IDs](runtime.txt)

## Cross-node container settings

Both sides ran in one fresh rootless Docker container with a read-only root filesystem and candidate checkout, fresh job-level tmpfs and separate cold per-launch directories. [Effective mount modes](mounts.json) · [Docker options](container-options.txt)

Independent replay verified every raw launch, the actual read-only root and checkout, and the gain and repeat noise from the reported token counts. [Verification results](https://github.com/krishnakalyan3/halo-private/blob/b2d413b4f961/competition/profiling/official-tokenization-audit/17779.json) · [Replay instructions](https://github.com/krishnakalyan3/halo-private/blob/b2d413b4f961/competition/profiling/official-tokenization-audit/README.md)
