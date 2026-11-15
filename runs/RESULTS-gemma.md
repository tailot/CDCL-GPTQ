# CDCL-GPTQ on a mid-size model: Gemma-2-2b-it

Measurement of 2026-11-14 on the same machine as `RESULTS-tinyllama.md` (Intel Core Ultra 9 285K, 24 cores; the RTX 5070 Ti is used only to capture the Hessians and to evaluate). Same binary: `target\release\cdclq.exe`, `cdclq 1.0.0`, release build (`opt-level=3`, `lto="fat"`, `codegen-units=1`).

This is the second check on a real LLM, and its purpose is to see how the CDCL repairer behaves when the layers have a large `d_in` (9216 in the MLP) and the architecture has softcapping + GQA with 4 kv heads.

## Protocol

| | |
|---|---|
| model | `Efficient-Large-Model/gemma-2-2b-it` — 2614 M parameters, Gemma-2: 26 layers, hidden 2304, MLP 9216, head dim 256 (8 q heads → 2048, 4 kv heads → 1024), `attn_logit_softcapping` 50, `final_logit_softcapping` 30. **Altup** (`per_layer_parameters`, 26 × 2304 = 59,904 weights) is not implemented by transformers 4.52.4 and stays fp16 together with embedding/lm_head/norm [3] |
| starting weights | the repo distributes two **bf16** shards (4990 + 241 MB = 5441 MB); fused and converted into a single fp16 safetensors: **5229 MB** (`models/gemma-2-2b-it-fp16/model.safetensors`), in order to start from the same footing as the TinyLlama grid [1] |
| calibration | WikiText-2 **train**, 128 sequences × 2048 tokens = 262,144 tokens (`scripts/capture_hessians.py`, GPU) |
| Hessians | two files, so as not to blow past 16 GB of VRAM: `hess-gemma-attnmlp.safetensors` (78 matrices + 78 aliases, q/k/v and gate/up shared) + `hess-gemma-down.safetensors` (26 `down_proj` matrices, `d_in`=9216) = **10.4 GB**. Captured with two manual passes; `--max-hessian-mem 6` automates that split today (see the limitations section) |
| quantized layers | 182 2-D tensors = **2024 M parameters**; left in fp16: `embed_tokens` and `lm_head` (590 M), the three per-layer norms, the altup weights and the softcaps [3]. Aliases: q/k/v share the Hessian (78 matrices + 78 aliases in the metadata), and so do gate/up |
| evaluation | WikiText-2 **test**, 285 non-overlapping chunks of 1024 = 291,555 counted tokens (`scripts/eval_ppl.py`): perplexity + top-1 next-token accuracy |
| comparison | GPTQ and CDCL with identical settings (act-order, damp 0.01, group 128, `--mse-grid`), fake-quant weights loaded in place of the originals |

Environment note: since the TinyLlama run of 13/11 the python environment has changed (now 3.14 + torch 2.14.1+cu130). On Windows there is no Triton, and transformers 4.52 calls `torch.compile` inside `generate()`: the evaluations need `TORCHINDUCTOR_DISABLE=1`, otherwise `eval_ppl.py` dies with `TritonMissing`. No file of the project was modified.

## Results

| configuration | effective bpw | model (MB) | vs original bf16 | quant time (s) | proxy-loss gain | perplexity | Δppl vs fp16 | top-1 % | rel. L2 weights |
|---|---|---|---|---|---|---|---|---|---|
| **fp16 (reference)** | 16.0 | 5229 | 1.04x [1] | — | — | **17.875** | — | 45.44 | — |
| 4 bit, g128, mse-grid, cdcl | 4.19 | 2242 | 2.43x [1] | 512 | −5.68% | **18.155** | +1.6% | 45.13 | 0.120 |
| 3 bit, g128, mse-grid, gptq | 3.19 | 1989 | 2.74x [1] | 173 | — | 20.053 | +12.2% | 43.95 | 0.233 |
| 3 bit, g128, mse-grid, cdcl | 3.19 | 1989 | 2.74x [1] | 640 | −6.84% | **19.926** | +11.5% | 43.94 | 0.234 |

The bf16 reference of the repo (5441 MB) on the same text gives ppl ~17.9, like the fp16 copy: the dtype conversion does not change the evaluation [2]. The **vs bf16** ratio is computed on the complete `packed` file, so it includes embedding + lm_head + norms left in fp16 (590 M parameters ≈ 1180 MB): they are the bottleneck of the final number. On the quantized weights alone the gain is 16/3.19 = **5.0×** at 3 bit and 16/4.19 = **3.8×** at 4 bit (the `dequant` file is always 5229 MB, identical to the original).

Reading:

- **3 bit:** CDCL brings the proxy loss down by **6.84%** (1826.68 → 1701.66) and perplexity by **0.63%** relative to GPTQ with everything else equal (20.053 → 19.926). On TinyLlama the very same set of settings was worth **16.6%**: here the advantage shrinks a lot.
- **4 bit:** almost no benefit (ppl +1.6% relative to fp16, the model is already practically intact), as expected: at 4 bit GPTQ is close to the floor.
- **Cost:** 3.7× the time of GPTQ (640 s vs 173 s for 2024 M weights on 24 cores) [4]. Of that, 63.6 s is preparation alone (the upper Cholesky of H⁻¹) and **2.1 s for each `down_proj`**, because there `d_in`=9216: the preparation phase scales cubically with the input size [4].
- **Where the repairer works** (proxy-loss gain per layer type, 3-bit run): `up_proj` +7.96%, `gate_proj` +7.34%, `q_proj` +6.37%, `v_proj` +6.13%, `k_proj` +5.84%, `o_proj` +4.10%, `down_proj` **+3.21%**. The pattern is clean: the CDCL gain rises when the Hessian is well conditioned and falls where it is more ill-conditioned. On Gemma the 552 M parameters of `down_proj` (27% of the quantized weights) are precisely the ones that benefit least, and they are also the most expensive to prepare: that is why the average benefit stops at −6.84% [5].

## Does the model still work?

Yes at 3 bit, but with a qualitative drop that is more visible than on TinyLlama (side-by-side greedy generation with `scripts/gen_compare.py`, fixed seed, temperature 0.8, top-p 0.95; full output in `runs/gemma-gen.txt`):

| prompt | fp16 | 3 bit mse cdcl (2.74× smaller) [1] |
|---|---|---|
| "The capital of France is" | "…known for its exquisite architecture, vibrant nightlife, and delicious food…" | "…" (stops immediately: no token generated) |
| "The three main causes of the French Revolution were" | "…the social structure of the French society, the economic crisis, and the political system." | "…the Enlightenment, the American Revolution, and the social inequalities that existed in France." (correct, and in fact more precise) |
| "Il giorno dopo andammo al mercato e" | "…ci fermammo davanti a un uomo che vendeva fiori…" | "…ci fermarono." (sentence truncated) |
| "def fibonacci(n):\n    if n <= 1:" | stops at the first line | same |

That is: the average (ppl +11.5%) does not tell everything. The 3-bit model still answers a knowledge question well, but it tends to **anticipate the end of the sentence** (premature EOS) exactly where fp16 kept going. This is how a 2.6 B model with an unquantized embedding pays for 3 bit: top-1 loses only 1.5 points, but the generated length collapses.
:)
Integrity check of the compact format: `cdclq dequant` on `runs/gemma-b3mse-cdcl-fp16/packed/model.safetensors` returns **the same 288 tensors, same dtypes and shapes, maximum difference 0.0** compared with `runs/gemma-b3mse-cdcl-fp16/dequant/model.safetensors`. So the `packed` file loses nothing relative to the fake-quant model evaluated above (and the ppl/top-1 numbers of `gemma-b3mse-gptq` and `gemma-b4mse-cdcl`, whose dequant files had been deleted for space, were recomputed by rebuilding the weights in memory from the `packed` file).

## What is still not right (from the Gemma run)

- **Hessians need more memory than the GPU has:** 10.4 GB of fp32 Hessians do not fit in 16 GB of VRAM next to the model, so the capture had to be split into two passes (`--skip down_proj`, then `--only down_proj`), and `HessianStore` merges them correctly (78 + 26 matrices, aliases preserved). The **manual** split is no longer needed: since `5e37ac2` (14/11 18:34) `capture_hessians.py --max-hessian-mem <GiB>` bins the distinct layer inputs itself, runs one forward pass per bin and prints the `--hessians a --hessians b` line to paste; the script documents a split capture as bit-identical to a single-pass one (not re-verified here). This run's artifacts are dated 15:45–16:43, i.e. they predate that commit, so the two manual passes above are what was actually used. For a 7 B model the binding constraint is no longer VRAM but **disk**: at hidden 4096 / MLP 14336 over 32 layers the fp32 Hessians are ~33 GB (67 MB qkv + 67 MB o_proj + 67 MB gate/up + 826 MB `down_proj` per layer) against 26.6 GB free on this machine.
- The two Hessian files still on disk carry only the `aliases` metadata: they were captured before `3515e00` (14/11 18:54) began writing `format=hessian_v1` and `calib_tokens`, the token count that bounds `rank(H) ≤ N`. They were checked by hand anyway: 2,593,390,592 fp32 elements, **zero non-finite** (21 s scan), so the numbers in this report rest on clean matrices and the load-time guard added in `3515e00` would have let them through. The binary on disk has since been rebuilt — plain `cargo build --release`, then again with the documented `RUSTFLAGS="-C target-cpu=native"` (cargo 1.100, 31 s) — and now reports `cdclq 1.0.1`. The `cdclq 1.0.0` executable that produced every number above was replaced by that rebuild; what `3515e00` changed (header metadata, a load-time guard) does not touch the quantization math, but the wall-clock times above have not been re-measured on 1.0.1.
- The overall ratio is held back by embedding + lm_head in fp16: **590 M parameters**, 23% of the model. Going below ~2.7× [1] would require quantizing them (it is enough to feed them into the Hessians with `--skip ""` for lm_head); with the same quantized weights one would reach ~4.6× on the complete file.
- `down_proj` is the bottleneck of the times (26 layers × 2.1 s of preparation alone [4]) and the point where CDCL gains least: a non-uniform bit budget per layer type would be more useful here than the repair.
- The advantage of CDCL on ppl depends a lot on the model: −16.6% on TinyLlama, −0.63% on Gemma with identical settings. With the current defaults (group 128, mse-grid) it is not guaranteed that the repair always pays off against its 3.7× time cost.

## How to reproduce

```powershell
# 0) environment (no source file touched)
& "$env:USERPROFILE\.cargo\bin\cargo.exe" build --release
#    transformers 4.52 + huggingface-hub < 1.0 in the virtualenv; since 14/11 also needed:
$env:TORCHINDUCTOR_DISABLE = "1"      # on Windows there is no Triton, otherwise generate() blows up

# 1) model: the repo is open (gated=false), but the weights are bf16 on two shards -> fused fp16
.venv\Scripts\python.exe runs\gemma-fp16.py        # merges the 2 shards and writes fp16 model.safetensors

# 2) Hessians (GPU, two passes to stay inside 16 GB of VRAM)
.venv\Scripts\python.exe scripts\capture_hessians.py --model models\gemma-2-2b-it `
   --text data\calib.txt --out hess-gemma-attnmlp.safetensors --nsamples 128 --seqlen 2048 --batch 2 --skip down_proj
.venv\Scripts\python.exe scripts\capture_hessians.py --model models\gemma-2-2b-it `
   --text data\calib.txt --out hess-gemma-down.safetensors   --nsamples 128 --seqlen 2048 --batch 2 --only down_proj
#    today one command does the same job: add --max-hessian-mem 6 (GiB) to a single capture and the
#    script bins the layer inputs itself, writing <out stem>.<i>of<n>.safetensors and printing the
#    --hessians ... line to paste (available since 5e37ac2, 14/11 18:34; this run predates it)

# 3) quantization (3 bit mse cdcl = the main configuration)
.\target\release\cdclq.exe quantize --weights models\gemma-2-2b-it-fp16\model.safetensors `
   --hessians hess-gemma-attnmlp.safetensors --hessians hess-gemma-down.safetensors `
   --out-dir runs\gemma-b3mse-cdcl-fp16 --bits 3 --group 128 --mse-grid
#    GPTQ variant: add --method gptq ; 4-bit variant: --bits 4

# 4) evaluation ppl + top-1 (pass the dequant FILE, not the directory: eval_ppl.py has a bug
#    in the "directory" branch, variable f reused inside a list comprehension)
.\.venv\Scripts\python.exe scripts\eval_ppl.py --model models\gemma-2-2b-it-fp16 `
   --text data\wikitext2-test.txt --dequant runs\gemma-b3mse-cdcl-fp16\dequant\model.safetensors `
   --json runs\gemma-b3mse-cdcl-fp16.eval.json
#    for runs with no dequant on disk: .\.venv\Scripts\python.exe runs\eval_from_packed.py <run-name>

# 5) generated text (the wrapper is needed to disable transformers' torch.compile)
.\.venv\Scripts\python.exe runs\gemma_gen_nocompile.py      # -> runs\gemma-gen.txt

# 6) bit-exact packed -> dequant check
.\target\release\cdclq.exe dequant --input runs\gemma-b3mse-cdcl-fp16\packed\model.safetensors `
   --output runs\gemma-b3mse-cdcl-fp16\roundtrip.safetensors
```

Files produced (huge, not to be versioned): `runs/<config>/{report.json,packed,dequant}`, `runs/<config>.eval.json`, `runs/<config>.log`, `hess-gemma-attnmlp.safetensors` (1.54 GB), `hess-gemma-down.safetensors` (8.83 GB), `models/gemma-2-2b-it-fp16/model.safetensors` (5.2 GB). The Gemma `dequant` files are 5.2 GB each and the `roundtrip` ones another 5.2 GB: they are needed only for the evaluation and for the integrity check, and they were deleted so as not to fill the disk (`packed` + `report.json` + the evaluation JSONs remain).

## Translator's notes

The translation above reproduces the Italian report as it was written, numbers included. Five points in it did not survive a check against the files on disk; they are marked in the text with [1]–[5] and are listed here so they can be applied or deleted independently of the translation. The only change made to the text itself is formatting: the first bullet under "Reading" started with a stray `|` in the Italian original, and is a normal list item here.

1. **The size baseline (5441 MB) and the ratios computed on it are wrong.** The two bf16 shards total 5,228,717,488 bytes and the fused fp16 file 5,228,717,224: bf16 and fp16 are both 16-bit, so the conversion costs 264 bytes of header and the baseline is **5229 MB** — "vs bf16" is the same ratio as "vs fp16". The arithmetic in the protocol line (4990 + 241) gives 5231, not 5441, and 5441 does not follow from anything on disk. On the 5229 MB baseline the column reads 1.00× / 2.33× / 2.63× / 2.63× instead of 1.04× / 2.43× / 2.74× / 2.74×, and the "~2.7× floor" sentence becomes ~2.6×. The packed files are byte-identical between GPTQ and CDCL at 3 bit: 1,989,184,244 bytes each.
2. **No bf16 perplexity run exists on disk.** `runs/gemma-fp16.eval.json` (17.875 ppl, 45.44% top-1) was produced from the fused fp16 copy; the only bf16 artifact is generated text (`runs/gemma-ask-bf16.txt`). The claim that the bf16 original scores ~17.9 is a reasonable expectation, not a measurement recorded here.
3. **There is no altup tensor in the released checkpoint**, so there is nothing to leave in fp16: 2024.3 M quantized + 589.8 M embedding + 0.24 M norms = 2614.3 M, exactly the declared parameter count. Also, the unquantized norms are **four per layer** (input_layernorm, post_attention_layernorm, pre_feedforward_layernorm, post_feedforward_layernorm) plus `model.norm`, i.e. 105 norm vectors, not three; and there is no separate `lm_head` tensor (tied to the embedding).
4. **Two different runs are mixed in the timing sentence.** The 640 s total belongs to the fp16-sourced run (`runs/gemma-b3mse-cdcl-fp16`), whose preparation phase was 75.8 s with up to 2.95 s per `down_proj`. The 63.6 s and 2.1 s figures are from `runs/gemma-b3mse-cdcl`, which ran on the bf16 weights (its phase-1 loss differs in the fourth decimal: 1826.679932 vs 1826.680250), took 494.4 s, and whose log is gone. Two runs of the same quantization configuration differ by ±29% in wall clock, so 3.7× should be read as a range.
5. **The causal explanation of the low average gain does not hold.** `down_proj` carries **0.12% of the total proxy loss** (2.11 of 1826.68), so it cannot be what stops the mean gain at −6.84%: that number is simply the loss-weighted mean of the 5.8–8.0% gains of the other layer types, and q/k/v + gate/up together hold 98.5% of the loss (attention 50.8%, gate/up 47.7%). The ordering of the gains is real; attributing it to Hessian conditioning is not tested here, and gain does not track loss-per-parameter (q_proj and k_proj are the densest at 3.86 and 3.97 loss per M parameters and gain mid-pack, while up_proj is the sparsest at 0.76 and gains most). `down_proj` being the most expensive layer to prepare is confirmed, and true.
