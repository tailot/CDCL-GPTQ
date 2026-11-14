# CDCL-GPTQ on a real model: TinyLlama-1.1B

Measurement of 2026-11-13 on this machine (Intel Core Ultra 9 285K, 24 cores; the RTX 5070 Ti is used
only to capture the Hessians and to evaluate). Rust 1.100 + MSVC Build Tools 2026,
`RUSTFLAGS="-C target-cpu=native"`.
This is the first check on a real LLM: until then there were only the synthetic layers of `cargo bench`.

## Protocol

| | |
|---|---|
| model | `TinyLlama/TinyLlama_v1.1` — 1,100 M parameters, Llama architecture, GQA (4 kv heads), 22 layers |
| starting weights | converted to fp16 safetensors: **2200 MB** (2098 MiB) |
| calibration | WikiText-2 **train**, 128 sequences × 2048 tokens = 262,144 tokens (`scripts/capture_hessians.py`, GPU, ~3 min) |
| Hessians | `hess-128x2048.safetensors`: 88 matrices + 66 layers in *alias* (q/k/v and gate/up share the input) = 3.7 GB [1] |
| quantized layers | 154 2-D tensors = **969 M parameters**; left in fp16: `embed_tokens` and `lm_head` (65.5 M each), layer norms and biases |
| evaluation | WikiText-2 **test**, 334,521 tokens in non-overlapping chunks of 1024 (`scripts/eval_ppl.py`): perplexity + top-1 next-token accuracy |
| comparison | GPTQ and CDCL with **identical settings** (act-order, damp 0.01, the group indicated), fake-quant weights (`out/dequant`) loaded in place of the originals |

## Results

| configuration | effective bpw | model (MB) | vs fp16 | quant time (s) | proxy-loss gain | perplexity | Δppl vs fp16 | top-1 % | Δppl vs GPTQ |
|---|---|---|---|---|---|---|---|---|---|
| **fp16 (reference)** | 16.0 | 2200 | 1.00x | — | — | **8.72** | — | 54.18 | — |
| 4 bit, g128, gptq | 4.19 | 771 | 2.85x | 78 | — | 9.10 | +4.4% | 53.55 | — |
| 4 bit, g128, cdcl | 4.19 | 771 | 2.85x | 235 | −8.3% | **9.06** | +4.0% | 53.62 | −0.4% |
| 3 bit, g128, mse-grid, gptq | 3.19 | 650 | 3.38x | 109 | — | 12.88 | +47.8% | 49.08 | — |
| 3 bit, g128, mse-grid, cdcl | 3.19 | 650 | 3.38x | 260 | −8.2% | **10.75** | +23.3% | 50.84 | **−16.6%** |
| 3 bit, g128, gptq | 3.19 | 650 | 3.38x | 55 | — | 13.67 | +56.7% | 47.94 | — |
| 3 bit, g128, cdcl | 3.19 | 650 | 3.38x | 234 | −13.9% | **12.44** | +42.6% | 49.04 | **−9.0%** |
| 2 bit, g64, mse-grid, gptq | 2.38 | 552 | 3.99x | 92 | — | 197.9 | +2170% | 22.32 | — |
| 2 bit, g64, mse-grid, cdcl | 2.38 | 552 | 3.99x | 257 | −10.4% | **47.2** | +442% | 33.49 | **−76.1%** |
| 2 bit, g128, gptq | 2.19 | 529 | 4.16x | 69 | — | 2.9e+04 | — | 0.34 | — |
| 2 bit, g128, cdcl | 2.19 | 529 | 4.16x | 250 | −37.8% | 1671 | — | 7.66 | −94.2% |

**effective bpw** includes the per-group metadata (f16 scale + 8-bit zero point): at 3 bit g128 that is 3.00
bits of code + 0.19 of metadata. The **vs fp16** ratio is computed on the complete `packed` file, so it also
includes embedding, lm_head, norms and biases left in fp16: they are ~131 M parameters ≈ 262 MB and they are
the bottleneck of the final number. On the quantized weights alone the gain is 16/3.19 = **5.0×** at 3 bit
(and the `dequant` file is indeed always 2200 MB, identical to the original).

Reading:

- **4 bit:** CDCL is worth almost nothing on ppl (−0.4%) — at 4 bit GPTQ is already close to the floor, as expected.
- **3 bit:** this is the useful zone. The proxy loss drops 13.9% and perplexity **9.0%** at equal bits, group
  and settings (top-1 +1.1 points). With `--mse-grid` the advantage rises to **16.6%** (12.88 → 10.75): in the
  real world the per-group MSE grid meshes better with the repair than it did in the synthetic case.
- **2 bit:** the difference is qualitative. GPTQ at 2 bit g128 produces a dead model (ppl 29,000, top-1 0.34%);
  CDCL brings it to 1671 (still unusable) and with g64 + mse-grid to **47 ppl**, where the English text is still
  syntactically correct (198 for GPTQ). The proxy-loss drop (−37.8%) does not carry over proportionally onto ppl:
  at 2 bit group and grid matter more than the repair.
- **Cost:** 3–4× GPTQ's time at the defaults (234–260 s vs 55–109 s for 969 M weights on 24 CPU cores).

## Does the model still work?

Yes, down to 3 bit. Beyond the numbers: generation with a fixed seed, temperature 0.8, top-p 0.95, same prompt
(TinyLlama base is repetitive even in fp16):

| | "The capital of France is" |
|---|---|
| fp16 | "…the The capital of Paris is the The capital of the world is the capital world is the capital…" |
| 3 bit mse cdcl (3.38× smaller) | "…divided with the capital of China, where the capital of Vietnam and the capital of Japan. and the capital of Hong Kong are divided into three countries: Indonesia, China, and Japan." |
| 2 bit g64 mse cdcl (3.99× smaller) | "…the royal of France is the royal of the capital of France is the royal of the royal…" (syntax ok, semantics collapsing) |
| 2 bit g128 cdcl | "…the The United States.." then garbage tokens → unusable |

Integrity check of the compact format: `cdclq dequant` on `runs/b3-cdcl/packed/model.safetensors` returns
**the same 201 tensors, same dtypes and shapes, maximum difference 0.0** compared with
`runs/b3-cdcl/dequant/model.safetensors` [3]. So the `packed` file loses nothing relative to the fake-quant
model evaluated above.

## What is still not right (from the real run)

- `scripts/capture_hessians.py` works (never run before): 88 Hessians + 66 aliases, q/k/v and gate/up genuinely
  shared.
- The overall compression ratio is held back by embedding + lm_head in fp16: to go below ~3.4× at 3 bit one needs
  non-linear weights quantized (or lm_head quantized: it is enough to pass it into the Hessians with `--skip ""`).
- 2 bit g128 remains unrealistically destructive: group 64 is mandatory, and a non-uniform bit budget per layer
  would be needed (layers 0–2 are the most sensitive) [2].
- `hess-128x2048.safetensors` weighs 3.7 GB [1] for a 1.1 B model: with large `d_in` (MLP) it dominates disk
  space. For a 7 B model the constraint is precisely disk space, not VRAM: at hidden 4096 / MLP 14336 over
  32 layers the fp32 Hessians come to ~33 GB (67 MB qkv + 67 MB o_proj + 67 MB gate/up + 826 MB of `down_proj`
  per layer) against the 26.6 GB free on this machine. The chunked capture no longer has to be done by hand with
  `--only`: since `5e37ac2` (14/11 18:34) `capture_hessians.py --max-hessian-mem <GiB>` packs the layer families
  itself into passes that fit the budget and prints the `--hessians ...` line to paste, with a result documented
  as bit-identical to a one-pass capture.

## How to reproduce

```powershell
# 0) environment
$env:RUSTFLAGS="-C target-cpu=native"; cargo build --release
#    transformers 4.52 requires huggingface-hub < 1.0 (the system environment had 1.33) -> virtualenv:
python -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install --no-deps "huggingface-hub==0.34.4"

# 1) model + texts (the TinyLlama repo only has fp32 pytorch_model.bin: converted to fp16 model.safetensors)
#    data\calib.txt and data\wikitext2-test.txt from Salesforce/wikitext, config wikitext-2-raw-v1

# 2) Hessians (GPU, ~3 min)
.venv\Scripts\python.exe scripts\capture_hessians.py --model models\TinyLlama-1.1B --text data\calib.txt `
       --out hess-128x2048.safetensors --nsamples 128 --seqlen 2048 --batch 2

# 3) 4/3 bit x gptq/cdcl grid + ppl evaluation
powershell -File scripts\run_matrix.ps1
.\.venv\Scripts\python.exe scripts\summarize.py --md runs\table.md

# 4) single experiments + generated text
.\target\release\cdclq.exe quantize --weights models\TinyLlama-1.1B\model.safetensors `
   --hessians hess-128x2048.safetensors --out-dir runs\b3-mse-cdcl --bits 3 --group 128 --mse-grid
.\.venv\Scripts\python.exe scripts\eval_ppl.py --model models\TinyLlama-1.1B --text data\wikitext2-test.txt `
   --dequant runs\b3-mse-cdcl\dequant\model.safetensors --json runs\b3-mse-cdcl.eval.json
.\.venv\Scripts\python.exe scripts\gen_compare.py --model models\TinyLlama-1.1B `
   --dequant runs\b3-mse-cdcl\dequant\model.safetensors --labels 3bit --seed 7
.\target\release\cdclq.exe dequant --input runs\b3-cdcl\packed\model.safetensors --output runs\b3-cdcl\roundtrip.safetensors
```

Files produced (huge, not to be versioned): `runs/<config>/{report.json,packed,dequant}`, `runs/<config>.eval.json`,
`runs/<config>.log`, `hess-128x2048.safetensors` (3.7 GB [1]), `models/TinyLlama-1.1B/model.safetensors` (2.2 GB).
`runs/*/roundtrip.safetensors` (2.2 GB) is needed only for the integrity check [3].

## Translator's notes

The translation above reproduces the Italian report as it was written, numbers included. The table in it is
**sound**: all eleven rows were re-checked against the files still on disk (point 4). The three notes below
flag one wrong size, one recommendation the run's own data points the other way on, and one check that can no
longer be reproduced from disk. They are marked [1]–[3] in the text so they can be applied or deleted
independently of the translation.

1. **The Hessian file is 3.90 GB, not 3.7 GB.** On disk it is 3,898,620,024 bytes, and that is what the
   geometry predicts: 3 matrices at `d_in`=2048 (attention input, `o_proj`, gate/up shared) plus one at
   `d_in`=5632 (`down_proj`) per layer = 44.29 M fp32 numbers × 22 layers = 3.90 GB. The README quotes the
   same 3.7 GB, so both need the same correction; the README's separate figure of ~3.9 GB for the accumulators
   during capture is right.
2. **"Layers 0–2 are the most sensitive" is not what the loss data says.** In the `b3-mse-cdcl` run
   (518.80 total final proxy loss) the loss is concentrated at depth: layer 21 holds 12.0%, 20 holds 10.8%,
   19 holds 9.0%, 18 holds 8.4%, while layers 0–2 together hold 2.9%. What does stand out early is the
   *repair* gain: layer 0 drops 55.3% (7.6 → 3.4) against 6.0–8.2% for every other layer. A non-uniform bit
   budget should follow loss share — the deep layers — and not the index order.
3. **The integrity check quoted above can no longer be re-run from disk.** `runs/b3-cdcl/packed/` and all
   TinyLlama `dequant` directories were deleted for space, and no `roundtrip.safetensors` remains; of the
   TinyLlama runs only `b4-cdcl` still has a `packed`. The recorded result itself is consistent: 201 tensors =
   154 quantized + `embed_tokens` + `lm_head` + 45 norm vectors.
4. **The table re-verified, and it matches.** From `runs/*.eval.json`: fp16 8.719 ppl / 54.185% top-1; 4-bit
   GPTQ 9.1018 / 53.549 and CDCL 9.0640 / 53.625; 3-bit mse GPTQ 12.8844 / 49.082 and CDCL 10.7503 / 50.835;
   3-bit plain GPTQ 13.6662 / 47.937 and CDCL 12.4355 / 49.039; 2-bit g64 mse GPTQ 197.923 / 22.323 and CDCL
   47.218 / 33.490; 2-bit g128 GPTQ 29,056.4 / 0.345 and CDCL 1671.27 / 7.656 — all on 334,521 tokens.
   Proxy gains from `report.json`: 8.32% (4 bit), 8.15% (3 bit mse, quoted as −8.2%), 13.92% (3 bit),
   10.37% (2 bit g64 mse), 37.82% (2 bit g128). The Δppl vs GPTQ column recomputes to −0.41%, −16.56%, −9.00%,
   −76.14%, −94.2%. The quantized-only ratio 16/3.19 = 5.02× and the packed sizes (2200 − 262 fp16 MB =
   1938 MB over 969 M parameters = 3.20 bpw) are consistent with the table.
