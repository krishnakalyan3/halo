# Mistral Small 4 raw-text tokenization

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category: `tokenization`
- Reference row: `mistral-small-4-tokenization-cpu16`
- Best-use tracks: none
- Team lead: @krishnakalyan3
- Writeup: https://huggingface.co/spaces/krishnakalyan3/halo-opt-mistral-tokenization. It is on a HuggingFace Space because Lovable was not working near the deadline.
- Branch of the public fork that holds the final code: `work`
- After the cutoff, `work` was moved from 86d7a155 (the tokenization entry, in place at the cutoff) to this combined code: the tokenization entry plus the `neon_opt_mistral` SFT step-time changes

## What changed and why

Halo partitions eligible text into contiguous ranges of similar UTF-8 byte length and sends up to 32 documents at a time through the configured Hugging Face tokenizer. Its raw-text writer builds the int32 token lists once and reuses their offsets for int8 attention masks. An Arrow filter removes rejected documents. Custom datasets retain their own map, shard, format and filter methods. Formatted inputs, stochastic tokenizers and custom tokenizer callbacks keep the usual per-document processing.

For eligible local UTF-8 Parquet files, Halo reads independent groups of Snappy-compressed pages concurrently through PyArrow. The original Hugging Face Dataset builder discovers the schema, casts the table, locks the cache, writes the Arrow file and reopens the published split. The reader limits work to the available CPU and memory budgets. Unsupported inputs retain the packaged reader. [Reader and independent cache checks](https://github.com/krishnakalyan3/halo-private/blob/b2d413b4f961/competition/profiling/parquet-page-reader/independent/production.md)

On eligible deterministic byte-level BPE tokenizers, Halo builds an ID-only helper from packaged Oniguruma 6.9.10 source during the cold map. Forked workers use the configured split pattern and byte conversion, look up whole model vocabulary entries, and submit misses to the live Hugging Face BPE model. Batches containing added-token literals or unsupported settings use the original path. The parent callback retains its original cache fingerprint. [Source and original licenses](../halo/data/pipeline/native_text_source/UPSTREAM.md) · [Cold, warm and partial-cache checks](https://github.com/krishnakalyan3/halo-private/blob/b2d413b4f961/competition/profiling/fused-native-production-final/README.md)

## Result

The official comparator measured **2.3609× stock throughput** on dgx14 across five alternating cold pairs. Median throughput rose from **3,834,481.0 to 9,052,678.1 text tokens/s**. The timed stage fell from 27.290 to 11.559 seconds, and median launch-to-exit time fell from 44.6 to 29.1 seconds. All 12 launches processed all 100,000 rows and matched every one of the 391 ordered token-ID blocks. The verifier independently reproduced the 10.24% noise margin and result. [Official kit output](artifacts/17777-source-built-worker-vs-stock/report.txt) · [Raw recordings, exact patch and independent audit](artifacts/17777-source-built-worker-vs-stock/launches.md)

The native worker improved on the preceding private checkpoint by **1.3143×** in the direct CPU16 comparison. The second five-pair stock comparison on dgx16 gave **2.2385×**, with a read-only checkout and container root. Each run used the same pinned image. The manifest reports the preselected dgx14 result. [Comparison with the prior checkpoint](artifacts/17776-source-built-worker-vs-incumbent/launches.md) · [Independent-node recordings and mount settings](artifacts/17779-source-built-worker-readonly-dgx16/launches.md)

The fresh-cache command on dgx14 took 84.333 seconds, including downloads and preparation. All 36 tokenizer cases, 20 Dataset cases, 10 native-worker regressions and 98 focused tests passed. The CPU conventions suite passed 801 tests and 4,300 subtests. The suites skipped four convention tests and 86 focused tests. The verifier also checked the exact SHA, rendered recipe and all 74 reference-kit entries. [Cold command evidence](artifacts/17777-source-built-worker-vs-stock/reproduction) · [Tests and Slurm receipt](artifacts/17777-source-built-worker-vs-stock/tests-17778) · [Independent audits](https://github.com/krishnakalyan3/halo-private/blob/b2d413b4f961/competition/profiling/official-tokenization-audit/README.md)

On a disjoint window of 100,000 FineWeb-Edu documents, the candidate achieved **2.3192× stock throughput**. Each of the eight cold launches independently reopened its output and reproduced all 101,979,990 token IDs and attention masks. The samples have zero shared document IDs and 35 identical texts. [Measurements, source commits and readback](https://github.com/krishnakalyan3/halo-private/blob/b2d413b4f961/competition/profiling/heldout-native-text/README.md)

## Also in this branch: SFT step time on B300

This branch additionally merges the `neon_opt_mistral` training-step work for the same model: a Triton streaming AdamW that reads BF16 expert gradients without a copy, a fused Mistral 4 attention kernel feeding FlashAttention directly, a grouped GEMM that does not save cast weights, and memory-budgeted adaptive gradient checkpointing. On one Modal B300 at sequence length 2048 and batch size 1 (`mistral-small-4-sft-ep8`), the paired trial T009 measured a median step of 507.7 → 240.4 ms (2.1122×) stock-first and 480.7 → 236.9 ms (2.029×) candidate-first, with finite losses and a maximum loss difference of 0.027.

These figures are not in the manifest: they were measured on `neon_opt_mistral` alone, at one sequence length, outside the reference comparator. The merge with the tokenization work was made after the competition cutoff and has not been run or measured as a combination. The entry on `work` at the cutoff, commit 86d7a155, is the tokenization result above.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Run inside the Halo 1.3.1 training image with a clean checkout, writable scratch and 16 available CPU cores. The benchmark downloads the public tokenizer files and runs entirely on the CPU. With empty caches, the command took up to 1.44 minutes. [Reproduction evidence](artifacts/17777-source-built-worker-vs-stock/reproduction)

## What it builds on

- [White Circle Halo and reference kit](https://github.com/whitecircle/halo/tree/f46dfdbb0bd1217101ed308fd449485d0602d01e)
- [Mistral Small 4 tokenizer](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/a11f36bebf709121056b1dbcc943d1c6afbe494d)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)
- [Hugging Face Transformers 5.26.0 tokenizer wrapper](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/tokenization_utils_tokenizers.py)
- [Hugging Face Tokenizers 0.23.3 native encoding API](https://github.com/huggingface/tokenizers/blob/v0.23.3/tokenizers/src/tokenizer/mod.rs)
- [Hugging Face Datasets 5.2.0 shard and map API](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py)
- [Apache Arrow 24 array buffers and offsets](https://arrow.apache.org/docs/24.0/python/generated/pyarrow.Array.html)

- [Hugging Face packaged Parquet builder](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/parquet/parquet.py)
- [PyArrow Parquet decoder](https://arrow.apache.org/docs/24.0/python/generated/pyarrow.parquet.ParquetFile.html)
- [Apache Parquet metadata specification](https://github.com/apache/parquet-format/blob/master/src/main/thrift/parquet.thrift)
- [Apache Thrift compact wire format](https://github.com/apache/thrift/blob/v0.22.0/doc/specs/thrift-compact-protocol.md)
- [Original onig_sys 69.9.3 source archive, including Oniguruma 6.9.10](https://static.crates.io/crates/onig_sys/onig_sys-69.9.3.crate) · [Source hash and license notices](../halo/data/pipeline/native_text_source/UPSTREAM.md)

## Limits

Measured on Mistral Small 4 raw-text tokenization with 16 CPU cores and cold map caches. In the instrumented comparison with the preceding checkpoint, peak process-tree PSS rose from 6.740 to 9.443 GiB. Native acceleration needs supported Linux fork workers and a working local C/C++ toolchain. The packaged reader and tokenizer handle unsupported inputs. Changing special-token splitting on an existing single-process cache can reuse stale IDs in both upstream and this revision. The memory figure is one paired instrumented run on dgx14. [Worker CPU and phase-by-phase memory](https://github.com/krishnakalyan3/halo-private/blob/b2d413b4f961/competition/profiling/fused-native-worker-profile/README.md)

## Acknowledgment

- Rules read and accepted by: @krishnakalyan3, 2026-12-09
