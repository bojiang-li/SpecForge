# Qwen3 8B category benchmarks on DGX Spark

The benchmark uses the proposed category selector and plots the output from six saved reports. [Category selection](https://github.com/sgl-project/SpecForge/pull/1269) · [Multi-report plotting](https://github.com/sgl-project/SpecForge/pull/1270)

## Workload

One NVIDIA GB10 served Qwen3-8B in BF16. Each run selected ten published two-turn conversations from each of the four categories. In turn two the client rendered the original user message, the actual first answer and the original follow-up through the target tokenizer's chat template. Between methods the first answers could differ, which also changed some second-turn inputs. The benchmark reports zero scored samples. [Target weights](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)

Each configuration made 80 timed requests. The six runs generated 129,303 timed output tokens. Each category had one warmup conversation per concurrent client before the timed set, with the cache flushed between the two groups. The six configurations used 480 timed requests and 120 untimed warmup requests. Independent receipt checks matched all 24 report rows to the observed input identities, output counts and verification counts. For each speculative row the step-weighted acceptance calculation also matched the native report.

## Measured output tokens per second

| Method | Concurrency | Math | Extraction | Writing | Reasoning | Total output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Target only | 1 | 13.80 | 13.63 | 13.72 | 13.67 | 22,356 |
| EAGLE3 | 1 | 27.49 | 31.25 | 22.22 | 25.35 | 21,451 |
| DFlash | 1 | 84.68 | 68.70 | 27.36 | 41.27 | 21,492 |
| Target only | 4 | 42.97 | 42.37 | 47.38 | 44.77 | 21,427 |
| EAGLE3 | 4 | 77.54 | 96.39 | 73.68 | 78.51 | 21,171 |
| DFlash | 4 | 229.07 | 180.34 | 82.82 | 102.72 | 21,406 |

Each rate divides the output tokens for the category by its timed wall duration. This small set measures one GPU configuration. The output lengths and generated tokens varied across methods. The individual report files include step-weighted acceptance. The audit includes the stop counts. [Audit](audit.json)

## Matched token sequences

| Method and concurrency | Identical first-turn inputs | Identical second-turn inputs | Exact output sequences among identical inputs |
| --- | ---: | ---: | ---: |
| eagle-b1 | 40/40 | 18/40 | 30/58 |
| dflash-b1 | 40/40 | 19/40 | 27/59 |
| eagle-b4 | 40/40 | 20/40 | 31/60 |
| dflash-b4 | 40/40 | 18/40 | 29/58 |

The comparison uses the matching concurrency target-only run for each method. Input and output identities came from hashing the exact rendered text and the native output token ID array during the benchmark.

## Reproduction

Run SpecForge at `f92ca56bdb927f78b303cf06044960c69c492eac` with SGLang 0.5.23 from the ARM64 runtime `nvcr.io/nvidia/ai-dynamo/sglang-runtime@sha256:a6abb7a89dd71906facc88023d6f47bba4f58157722a71838a48b56577f93e26`. The three server setups share a BF16 target, Triton attention, PyTorch sampling, a context length of 8,192, a token pool of 24,576, and a static memory fraction of 0.45. Each setup used concurrency one and four. The benchmark sampling parameters were temperature zero, top-p one and 1,024 new tokens at most. Thinking was disabled through the chat template. Category selection uses the [published MT-Bench data](https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts/tree/e3a795c5e9a82ee40611c416b8a7786c73198991).

EAGLE3 used three steps, top-k one and four draft tokens. DFlash used block size 16. Model paths in the reports are container mount points. Each report includes the task, sampling and per-row configuration. [EAGLE3 weights](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3/tree/9629dfce7a4a10564dd48d3e5485c3976095653c) · [DFlash weights](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16/tree/9b41424b7109f9c5413454f481b09a82b85333f4)

Generate the throughput and acceptance plots from these six reports with the plotter at `23e5aa498510d6152397de58609f319a23526a86`.

```sh
python -m specforge.benchmarks.plot target-b1.json eagle-b1.json dflash-b1.json target-b4.json eagle-b4.json dflash-b4.json --dataset mtbench --metric output_throughput --output throughput.png
python -m specforge.benchmarks.plot eagle-b1.json dflash-b1.json eagle-b4.json dflash-b4.json --dataset mtbench --metric accept_length_micro --output acceptance.png
```

[Throughput plot](throughput.png) · [Step-weighted acceptance plot](acceptance.png)

[Conditional score checks for five selected first turns](first-divergence/README.md) compare exact token prefixes on a second GB10.
