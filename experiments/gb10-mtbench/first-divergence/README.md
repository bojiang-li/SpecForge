# Conditional checks on five public MT-Bench prompts

These five first turns were selected from [the six native benchmark runs](../README.md) based on the observed equality patterns. We regenerated each prompt on a second GB10 using three separately started SGLang workers, with the same 8B target and the same EAGLE3 and DFlash checkpoints. All 15 generations used concurrency one, greedy sampling and a fresh radix cache. This selection illustrates specific cases and does not estimate a general divergence rate.

For a differing output, we asked a fresh target-only forward pass to score one more token after the exact common prefix. The table shows the first differing position as a zero-based count of shared output IDs. Ranks are the returned positions in the independent target’s top eight, including ties. The logprob gap is the target-only logprob of the original target choice minus that of the speculative-mode choice. Two pairs had equal reported logprobs. In the third pair, the speculative-mode choice scored 0.25 higher. The original verifier scores are unavailable.

| Prompt ID | Category | Mode | Comparison | Shared output IDs | Target rank | Other rank | Logprob gap |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 37403084 | extraction | dflash | identical | 165 |  |  |  |
| 37403084 | extraction | eagle | identical | 165 |  |  |  |
| 45070360 | reasoning | dflash | different | 51 | 2 | 1 | -0.25000 |
| 45070360 | reasoning | eagle | different | 37 | 2 | 1 | 0.00000 |
| 68335013 | extraction | dflash | identical | 32 |  |  |  |
| 68335013 | extraction | eagle | identical | 32 |  |  |  |
| 82969860 | math | dflash | different | 30 | 1 | 2 | 0.00000 |
| 82969860 | math | eagle | identical | 89 |  |  |  |
| 96536319 | extraction | dflash | identical | 9 |  |  |  |
| 96536319 | extraction | eagle | identical | 9 |  |  |  |

Compared with the corresponding full output sequence on the first GB10, the target-only output hashes matched on 3/5 selected prompts, EAGLE3 on 5/5, and DFlash on 1/5. The JSON includes the paired output digests, generation finish reasons and conditional token scores recorded at the first branch.

## Reproduction

Use the pinned weights, package and container listed in the [original experiment](../README.md). The [public prompt dataset](https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts/tree/e3a795c5e9a82ee40611c416b8a7786c73198991) matches the locally used Parquet file SHA256 `576bd4f140305741667c386f4a3b2b993299189a7622f5ed056c0d883562cb97`. Mount these scripts and `selected-summary.json` in an empty writable `/job` directory, with the SGLang model and draft directories corresponding to `engine-commands.json`. From a SpecForge environment run `python3 /job/restore_five.py` to reconstruct and hash-check the inputs. Start one worker at a time using the argument lists in `engine-commands.json`. Run `python3 /job/branch_probe.py dflash`, then `eagle`, then `target` against their respective fresh workers. The final target run records conditional comparisons.
