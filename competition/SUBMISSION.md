# Mistral Small 4 tokenization baseline

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category: `tokenization`
- Reference row: `mistral-small-4-tokenization-cpu16`
- Best-use tracks: none
- Team lead: @krishnakalyan3
- Private development branch: `work`

## What changed and why

Both commits run Halo's stock tokenizer on the same FineWeb-Edu sample. The candidate adds competition metadata only. This measures how quickly the existing implementation processes text and how much its timing varies across runs.

## Result

The local reference kit reported **1.000×** on the whole sample. Median throughput was **3,838,501.2 text tokens/s** on the upstream commit and **3,808,914.7 text tokens/s** on the private baseline. The difference fell within the kit’s noise margin. All correctness and timing checks passed across three measured runs per side after one discarded warm-up each.

[Benchmark report](artifacts/mistral-tokenization-baseline/report.txt) · [Raw result](artifacts/mistral-tokenization-baseline/result.json) · [Per-run logs and output hashes](artifacts/mistral-tokenization-baseline/sample)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Run inside the Halo 1.3.1 training image with a clean checkout, writable scratch and 16 available CPU cores. The benchmark downloads the public tokenizer files and runs entirely on the CPU. With empty caches, the command took up to 1.44 minutes. [Reproduction measurements](artifacts/mistral-tokenization-baseline/reproduction)

## What it builds on

- [White Circle Halo and reference kit](https://github.com/whitecircle/halo/tree/f46dfdbb0bd1217101ed308fd449485d0602d01e)
- [Mistral Small 4 tokenizer](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/a11f36bebf709121056b1dbcc943d1c6afbe494d)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)

## Limits

The rate covers tokenizer initialization, sample loading and tokenization on 16 CPU cores. Both sides use the same implementation, so a difference in their times reflects baseline variability. Training throughput is outside the scope of this measurement.

## Acknowledgment

- Rules read and accepted by: @krishnakalyan3, 2026-12-09
