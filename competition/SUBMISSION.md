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

This candidate reduces the cost of discarding invalid raw-text rows during preprocessing.

## Result

Pending the paired benchmark against upstream Halo.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Run inside the Halo 1.3.1 training image with a clean checkout, writable scratch and 16 available CPU cores. The benchmark downloads the public tokenizer files and runs entirely on the CPU.

## What it builds on

- [White Circle Halo and reference kit](https://github.com/whitecircle/halo/tree/f46dfdbb0bd1217101ed308fd449485d0602d01e)
- [Mistral Small 4 tokenizer](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/a11f36bebf709121056b1dbcc943d1c6afbe494d)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)

## Limits

The rate covers tokenizer initialization, sample loading and tokenization on 16 CPU cores. Training throughput is outside the scope of this measurement.

## Acknowledgment

- Rules read and accepted by: @krishnakalyan3, 2026-12-09
