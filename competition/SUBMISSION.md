# Mistral Small 4 raw-text tokenization

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category: `tokenization`
- Reference row: `mistral-small-4-tokenization-cpu16`
- Best-use tracks: none
- Team lead: @krishnakalyan3
- Private development branch: `opt-mistral-tokenization`

## What changed and why

The raw-text tokenizer emits an all-ones attention mask for a valid token sequence and a zero or empty mask for a rejected row. The new filter reads the first mask value in Arrow. This avoids a second pass that decodes every token list into Python. Every input still goes through the existing tokenizer, including EOS and truncation handling.

## Result

The official reference kit measured **1.2204×** on our cluster. The upstream median was **3,908,500.1 text tokens/s** and the candidate median was **4,769,854.2 text tokens/s**. All input, token-digest and timing checks passed across three interleaved measurements per side, after one discarded warm-up each.

[Benchmark report](artifacts/17656-signed-indices/report.txt) · [Raw result](artifacts/17656-signed-indices/result.json) · [Experiment log](HILL_CLIMB.md)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Run inside the Halo 1.3.1 training image with a clean checkout, writable scratch and 16 available CPU cores. The benchmark downloads the public tokenizer files and runs entirely on the CPU. With empty caches, the command took up to 1.44 minutes. [Reproduction evidence](artifacts/17656-signed-indices/reproduction)

## What it builds on

- [White Circle Halo and reference kit](https://github.com/whitecircle/halo/tree/f46dfdbb0bd1217101ed308fd449485d0602d01e)
- [Mistral Small 4 tokenizer](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/a11f36bebf709121056b1dbcc943d1c6afbe494d)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)

## Limits

The rate covers tokenizer initialization, sample loading and tokenization on 16 CPU cores. On splits with rejections, the selection uses additional host memory for the indices of retained rows. The benchmark covers CPU tokenization throughput. It provides no direct measurement of full training time.

## Acknowledgment

- Rules read and accepted by: @krishnakalyan3, 2026-12-09
