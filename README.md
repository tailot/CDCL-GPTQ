# CDCL-GPTQ
A weight-only *post-training quantizer* for LLMs (safetensors → grouped INT2–INT8), written in Rust.
It starts from GPTQ (exact Cholesky factorisation, blocked lazy updates) and then **repairs the
conflicts**: it exploits the exact decomposition of the proxy loss to locate the worst sub-blocks and
improves them with two exact, monotone moves — coordinate descent over integer codes plus a
closed-form refit of the group scales — alternated until convergence.

Both moves are *exact* with respect to the layer objective: every accepted update provably lowers
`tr(E H Eᵀ)`, and the loss tracked during quantization is verified by tests against an independent
direct evaluation. Nothing here is a heuristic retry/rollback scheme.

**The numbers are not in this README: they are the run reports under `runs/`.** There you find
`runs/RESULTS-tinyllama.md` and `runs/RESULTS-gemma.md` — protocol, result tables, generated text and
reproduction commands — and `runs/table.md`, the summary table built by `scripts/summarize.py`, with
perplexity, top-1, effective bits and timings for GPTQ and CDCL measured on identical settings. What
this document does guarantee is a property, not a number: at identical model size and identical GPTQ
settings, CDCL ends with a **lower proxy loss than GPTQ** on the layers it refines, at the price of a
multiple of GPTQ's one-off quantization time and of nothing at inference time.

## What was fixed relative to the specification

| # | Specification | Problem | Here |
|---|---|---|---|
| 1 | Pseudocode updating with a full, static `H_inv` | Not GPTQ: no Schur-complement update after each column, so the compensations are wrong | **Upper** Cholesky factor `U` of `H⁻¹` (`H⁻¹ = UᵀU`), computed with the flip trick (1 Cholesky + 1 triangular inverse). Test: `UᵀU·H = I`; codes match an independent float64 numpy GPTQ **exactly (100%)** (`scripts/ref_gptq_check.py`) |
| 2 | After 2 failed retries restore `checkpoint_W` and exit | The sub-block is left **unquantized** (still floating point) | No retry, no rollback: the repair is monotone and can never leave a weight unquantized |
| 3 | "Clause" forcing the opposite rounding on the worst weight | By construction it *worsens* that weight; no guarantee on the total | **Exact** per-coordinate minimisation: the grid point nearest `ŵⱼ + gⱼ/Hⱼⱼ`, with the exact block gradient `g = E H` |
| 4 | Conflict = relative error vs `‖WX‖` | Noisy signal, computed separately, not tied to the actual cost | Exact decomposition `L = Σⱼ εⱼ²`, `εⱼ = (w_cur − q)/Uⱼⱼ` (non-negative, free during the GPTQ pass, verified by a test) |
| 5 | Element-wise `C_ij` with a gradient over structural tokens | Expensive (per-element gradient), unstructured mask (scattered indices) | Criticality per **column group** `H_jj·‖W_:j‖²` (OBS saliency): whole groups kept at 8 bits. Structural tokens are instead folded into the Hessian (`--struct-weight` in the capture script). The element-wise gradient is **not** implemented |
| 6 | Cross-layer propagation `X ← X + βΔY` | The sign pushes the input back to its FP value: the next layer optimizes as if the previous one were perfect, without compensating | Exact **asymmetric calibration**: `W* = W·M·H̃⁻¹` with `M = X X̃ᵀ` (normal equations). Implemented in the engine and validated on synthetic data; the capture script does **not** yet emit `M` |
| 7 | "INT3" with 5% at INT8 | Effective bits were never counted | The report gives both code bits and total bits (f16 scale + 8-bit zero point per row/group); the skeleton raises bits/weight and the benchmark reports it |
| 8 | Groups, scales, damping, batch update `...` | Left unspecified | Implemented and configurable |

## Algorithm (per layer `W ∈ R^{d_out×d_in}`, `H = X Xᵀ`)

The objective is the standard GPTQ proxy loss, which upper-bounds the true output error of the layer
(`E = W − Ŵ`):

```text
    L(Ŵ) = Σ_rows  e_r H e_rᵀ          (rows are independent → embarrassingly parallel)
```

1. **Column order.** Protected "skeleton" groups first, if `--skeleton-pct > 0`, ranked by the OBS
   criticality `H_jj · ‖W_:j‖²`; then act-order (descending `H_jj`) or natural order. Whole groups are
   protected so that a group's scale/zero-point stay contiguous.
2. **Factorisation.** Damping (`--damp × mean(diag H)`), dead columns (zero activations) get a unit
   diagonal, then `U` with `H⁻¹ = UᵀU` in f64 (blocked, parallel). Shared between layers fed by the
   same input tensor (q/k/v, gate/up) whenever the permutation matches — one Cholesky per distinct
   input, not per linear layer.
3. **GPTQ pass** over blocks of `--block` columns with lazy batch updates (one GEMM per block instead
   of one rank-1 update per column). Rows are independent, so they are chunked and run under rayon.
   This pass also emits `εⱼ²` per column at no extra cost.
4. **Conflict selection.** The sub-blocks (`--sub_block` columns wide) with the largest exact loss
   contribution; `--refine-frac` is the fraction kept (default: all of them).
5. **Repair** (`--passes`, early stop when a pass improves the loss by less than `--tol`), alternating
   - **scale refit:** with `u = q − z` the loss is quadratic in the scale, so
     `Δs = (g·u)/(u H_CC uᵀ)` in closed form; the new scale is rounded to f16 and accepted only if it
     strictly decreases the loss;
   - **coordinate descent over the integer codes**, using the exact block gradient: the 1-D minimiser
     on the grid is the point nearest `ŵⱼ + gⱼ/Hⱼⱼ`, and the gradient is updated incrementally.

   Neither move can increase the loss (tested: the tracked loss matches a direct evaluation, and
   `loss_final ≤ loss_gptq`). Every layer also reports `loss_gptq`, i.e. what GPTQ alone would have
   achieved under exactly the same settings — that is the honest A/B baseline inside one run.

## Installation

Rust is required (https://rustup.rs). Dependencies are pinned in `Cargo.toml`/`Cargo.lock` and build
with Rust ≥ 1.75.

```bash
cargo build --release          # binary: target/release/cdclq (Windows: target\release\cdclq.exe)
cargo test --release           # 9 unit tests + 7 end-to-end tests (see "Test suite")
```

On PowerShell, with local-CPU codegen (optional): `$env:RUSTFLAGS="-C target-cpu=native"; cargo build
--release`. The GEMM kernels use AVX/FMA selected at runtime. Release assets for Linux x86_64 are
attached to each `v*` tag on GitHub; the binary there is statically linked and built for
`x86-64-v3`, so it runs on any x86-64 machine with AVX2.

## Usage

```bash
# 1) calibration Hessians (PyTorch + transformers; see the docstring for memory and --only)
python scripts/capture_hessians.py --model ./model --text calib.txt --out hess.safetensors \
       --nsamples 128 --seqlen 2048 [--struct-chars "(){}=<>" --struct-weight 4]
#    What costs GPU memory is the fp32 accumulator: d_in^2 * 4 bytes per *distinct layer input*
#    (21 MB at hidden 2304, 339 MB at down_proj's 9216). --max-hessian-mem 6 (GiB) bounds it and
#    splits the capture into hess.1of2.safetensors, hess.2of2.safetensors, ..., printing the
#    `--hessians a --hessians b` line to paste. A split Hessian is bit-identical to a single-pass one.
#    The header records `format=hessian_v1`, the generator and `calib_tokens` (N, which bounds
#    rank(H) <= N: keep N well above the widest d_in, or the layer is quantized against statistics
#    that leave most input directions unconstrained).

# 2) quantization
cdclq quantize --weights model.safetensors --hessians hess.safetensors --out-dir out \
       --bits 3 --group 128            # defaults: act-order on, full repair

# 3) outputs
#   out/dequant/<shard>.safetensors  dequantized weights, original dtype (for HF / lm-eval harnesses)
#   out/packed/<shard>.safetensors   bit-packed model (qweight, f16 scales, u8 qzeros, perm, gbits, gsize)
#   out/report.json                  GPTQ vs final loss, bits and timings per layer
cdclq dequant --input out/packed/model.safetensors --output rebuilt.safetensors

# 4) evaluation (ppl + top-1 on held-out text, fake-quant weights) and generated text
python scripts/eval_ppl.py --model ./model --text test.txt --dequant out/dequant/model.safetensors \
       --json out.eval.json
python scripts/gen_compare.py --model ./model --dequant out/dequant/model.safetensors --labels cdcl
python scripts/summarize.py            # markdown table from every report.json + *.eval.json under runs/
```

Main options (`cdclq quantize --help`): `--bits`, `--group` (0 = one scale per row), `--damp`,
`--no-act-order`, `--mse-grid`, `--skeleton-pct/--skeleton-bits`, `--method gptq|cdcl` (for A/B
comparison), `--passes`, `--tol`, `--refine-frac`, `--sub-block`, `--cd-sweeps`, `--no-refit-scales`,
`--only/--skip` (substring filters), `--threads`. For multiple shards:
`--weights a.safetensors b.safetensors` (output keeps the input file names). Hessians are looked up
as `<tensor name without .weight>.H`, with shared inputs resolved through the `aliases` metadata entry.

Speed profiles: `--passes 2 --refine-frac 0.5` (fast), `--passes 4` (balanced), defaults (full).

## Results: they live in `runs/`

This README describes the algorithm and the tool; the measurements are not duplicated here. **Under
`runs/` you find the reports of the runs**, and that is where to read the numbers:

- `runs/RESULTS-tinyllama.md` — TinyLlama-1.1B: protocol (calibration and evaluation text, flags,
  machine), the full result table, generated-text samples and the reproduction commands.
- `runs/RESULTS-gemma.md` — Gemma-2-2b-it: the same protocol on a different architecture, with the
  per-layer-type breakdown of where the proxy loss sits.
- `runs/table.md` — the table `scripts/summarize.py` builds from every `report.json` and `*.eval.json`
  it finds under `runs/`; after a new run, refresh it with `python scripts/summarize.py`. The committed
  copy was generated while only the TinyLlama matrix was on disk, so it lists those runs: the Gemma
  numbers are in `runs/RESULTS-gemma.md` until someone regenerates the table.

Next to each report, every run leaves its own artifacts. They are git-ignored (`/runs/*` except
`runs/*.md`), so they exist only on the machine that ran them: `runs/<name>/report.json` with the
per-layer GPTQ loss versus final loss, effective bits and timings; `runs/<name>/packed/` and
`runs/<name>/dequant/`; `<name>.log` with the engine's per-layer progress; `<name>.eval.json` and
`<name>.eval.log` with perplexity and top-1 from `scripts/eval_ppl.py`; the generated-text dumps from
`scripts/gen_compare.py`. The checkpoints under `models/` are git-ignored as well, so reproducing a
measurement starts with downloading the model into `models/`; the download commands are under
[Known limitations](#known-limitations), and each report states the calibration size, flags and Hessian
files its run used.

Two cautions that apply to all of those reports: the synthetic `cdclq bench` numbers are not a
prediction of real-model behaviour, and a reduction of the proxy loss is not automatically a reduction
of perplexity. On your own model the A/B is exact and costs one extra quantization run (`--method gptq`
then `--method cdcl`, same flags): `report.json` puts `loss_gptq` next to `loss_final` for every layer,
and that is the one comparison this project guarantees by construction.

The synthetic self-benchmark needs no report to be read, because it takes seconds to re-measure:

```
cdclq bench --rows 512 --cols 2048 --tokens 16384 --test-tokens 4096 [--bits 4] [--group 64] [--mse-grid] [--skeleton-pct 5] [--asym-noise 0.08]
```

## Checks performed

- 9 unit tests: blocked Cholesky, `UᵀU·H = I`, parallel GEMM == serial GEMM, mixed bit-width
  pack/unpack, exactness of the loss decomposition, monotonicity + exact bookkeeping of the repair,
  skeleton/act-order permutation, asymmetric case `M = H ⇒ W* = W`.
- 7 end-to-end tests over three real tiny-random checkpoints — see [Test suite](#test-suite); both groups
  run on every push in CI.
- Cross-check against an independent float64 numpy GPTQ: **identical codes (100%)**, relative loss
  difference 0.
- End-to-end CLI test on a toy model (q/k/v aliases, 1-D tensors and embeddings passed through):
  names/dtypes/shapes preserved, `packed → dequant` **bit-exact** versus the direct output, reported
  loss equal to an independent numpy computation (relative difference 3e-5).

## Test suite

```
cargo test --release          # 9 unit tests + 7 end-to-end tests over real checkpoints
```

The end-to-end file (`tests/toy_models.rs`) runs the whole pipeline against three ordinary
`LlamaForCausalLM` checkpoints from the tiny-random family — `llamafactory/tiny-random-Llama-3`
(hidden 16, **F16**), `tiny-random/llama-3` (hidden 8, GQA 16/8, **BF16**, so `q_proj` is 512×8 and
`o_proj` 8×512) and `Intel/tiny-random-llama2` (hidden 256, intermediate **172**, GQA 4/2, **F32**).
They are 4–68 MB instead of gigabytes, so the full suite takes a few seconds on a CI runner while still
exercising what the unit tests cannot: shard walking, name matching, the q/k/v and gate/up alias graph,
pass-through of uncalibrated tensors, three storage dtypes, ragged last groups (172 is not a multiple of
any group size) and the packed-file round-trip on real safetensors files.

The Hessians are **synthetic** (`scripts/gen_toy_hessians.py`: low-rank `AᵀA` plus a ridge, log-normal
channel scaling) and the weights are randomly initialized, so these tests say nothing about accuracy —
quality numbers live in the run reports under `runs/`, measured with real WikiText-2 Hessians. What
they do pin down is the machinery:

* per-layer proxy loss re-evaluated from the packed file (`tr(E H Eᵀ)` rebuilt from `.qweight`,
  `.scales`, `.qzeros` and `.perm`) agrees with the reported loss to 5e-3 relative;
* a CDCL run with `--refine-frac 0` is **bit-identical** to a GPTQ run (same permutation, same grid, same
  codes, same loss) — this is what makes every gain percentage in the run reports a like-for-like
  comparison instead of a difference between two algorithms; enabling the repair then lowers the loss on
  13/14, 14/14 and 14/14 layers without ever moving phase 1;
* act-order + skeleton: the permutation is a bijection, it reproduces the documented selection rule
  (descending `H_jj·‖W_:j‖²`, whole groups first, ties by index), promoted groups carry
  `skeleton_bits` in `.gbits`, and mixed-width rows still decode to legal codes;
* `--only`/`--skip` select exactly the layers a fixture calibrates (aliases included); an unmatched or
  shape-mismatched Hessian is a hard error, not a silent skip;
* dtypes are preserved, F32 widening is lossless, and `bits_total` in the report matches what the packed
  file actually costs (`bits + 24·ngroups/d_in`, not the nominal `24/group`).

Checkpoints live under `models/` (git-ignored) and the Hessians under `tests/fixtures/` (committed, ~3.4 MB
total). After a fresh clone the end-to-end tests **skip with a message** rather than fail; to fetch the
checkpoints and regenerate the fixtures:

```
python scripts/make_fixtures.py     # downloads the three checkpoints and rewrites tests/fixtures/
```

### Continuous integration

`.github/workflows/test.yml` runs the suite on `ubuntu-22.04` for every push to `main` and every pull
request, pinned to Rust 1.100 with `--locked` (the same toolchain `release.yml` ships, so a green test
run and the published binary are built against one dependency graph). The workflow fetches the three
tiny-random checkpoints from Hugging Face — weight tensors only, no tokenizer files — because they are
not in git.

A green `cargo test` alone would not prove much here: every end-to-end test *skips with a message* when
its checkpoint or fixture is missing, so a broken path leaves the job green while validating nothing but
the unit tests. The workflow therefore counts what the suite prints. Each check emits one labelled line
(`OK roundtrip <model>: …`, `PASS filters <model>: …`), and the job fails unless it sees exactly 19 of
them — 6 checks over all three models plus the bit-width sweep, which runs on one model only — and zero
`SKIP` lines. It also asserts that no scratch was left under `target/cdclq-test/`, which is how a test
that bailed out early would show up. The full log, including the engine's per-layer loss table, is
uploaded as the `test-log` artifact.

## Known limitations

- **The measurements are the run reports in `runs/`** (`RESULTS-tinyllama.md`, `RESULTS-gemma.md`),
  and this README does not restate their numbers. The checkpoints are not in this repository: to rerun a
  measurement, fetch the model into `models/` first (`huggingface-cli download TinyLlama/TinyLlama_v1.1
  --local-dir models/TinyLlama-1.1B`, or `huggingface-cli download
  Efficient-Large-Model/gemma-2-2b-it --local-dir models/gemma-2-2b-it`); each report lists the other
  inputs it used. Not measured: 7 B+ models — on this machine the binding cost there is disk, not
  VRAM (fp32 Hessians are ~33 GB at hidden 4096 / MLP 14336 over 32 layers) — other families
  (Mistral/Qwen), downstream benchmarks (lm-eval), and the sequential pipeline with quantized
  inputs. Do not use the synthetic `cdclq bench` numbers as a prediction at high bit-widths, and
  do not read a proxy-loss gain as a perplexity gain:
  the two are not proportional, and the reports show cases where one is large and the other is not.
- `scripts/capture_hessians.py` **runs and works** on TinyLlama (88 Hessians + 66 q/k/v and gate/up
  aliases, `--skip lm_head` by default). It captures the FP-model Hessians (symmetric calibration) and
  does not produce `M`. It needs an environment with `huggingface-hub < 1.0` (transformers 4.52 does not
  work with hub 1.x).
- The engine supports `M`, but a *sequential* pipeline (quantized inputs layer after layer) needs a
  driver that runs the quantized model; not included.
- The `packed` format stores an act-order permutation and 8-bit zero points (24 metadata bits per row
  and group): **there are no inference kernels**. To evaluate or serve the model today you need
  `out/dequant` (fake-quant weights).
- CPU only. The repair costs a multiple of GPTQ's quantization time — the reports put the two times
  side by side, run by run — and nothing at inference time. Peak memory per layer ≈ 24·d_in² bytes
  (d_in = 4096 → ~0.4 GB; 11008 → ~2.9 GB).
- Hessians are large: `hess-128x2048.safetensors` = 3.90 GB for a 1.1 B model (the fp32 accumulators
  during capture cost the same ~3.9 GB). `capture_hessians.py --max-hessian-mem 6` bounds that
  footprint, splits the capture into as many forward passes as fit the budget and writes one file per
  pass; `--hessians` then takes several files. `--only` still works for a manual split.
- Module A (`lllayer`) is untouched by this project.

## Layout

```
src/linalg.rs    parallel GEMM, blocked Cholesky, triangular inverse, U of H⁻¹
src/quant.rs     grids, f16 scales, bit packing, QLayer
src/engine.rs    GPTQ + conflicts + repair + asymmetric target (+ tests)
src/pipeline.rs  shards, aliases, report, packed → dequant
src/io.rs        safetensors (F32/F16/BF16), Hessian store
src/bench.rs     synthetic benchmark
tests/           toy_models.rs (end-to-end) + fixtures/<model>/hess.safetensors (synthetic Hessians)
scripts/         capture_hessians.py, ref_gptq_check.py, eval_ppl.py, gen_compare.py, summarize.py,
                 gen_toy_hessians.py, make_fixtures.py, run_matrix.ps1
runs/            run reports (markdown, committed): RESULTS-tinyllama.md, RESULTS-gemma.md = protocol,
                 full tables, generated text, reproduction commands; table.md = the table that
                 scripts/summarize.py rebuilds from whatever runs are on disk. Per-run directories with
                 report.json / packed / dequant / *.eval.json / *.log are git-ignored, like models/ and
                 data/
```
