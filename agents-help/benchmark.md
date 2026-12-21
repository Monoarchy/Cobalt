# Cobalt Model Benchmarking & Hardware Optimization Guide (For AI Agents)

Follow this playbook step-by-step whenever a user asks you to **benchmark or optimize a model** on Cobalt Server.

---

## 1. Pre-Flight: Hardware, Model & Engine Check

Before changing any flags, collect the baseline environment:

1. **Ensure Cobalt Server is running**:
   - Check `cobalt-server ctl status`.
   - If the server is not running, start it headless:
     ```bash
     cobalt-server --headless --json
     ```
2. **Fingerprint the user's hardware**:
   ```bash
   cobalt-server ctl hw
   ```
   Record the `hardware_slug` (e.g. `2x-tesla-p100-pcie-16gb`), OS, CPU cores, system RAM, GPU model(s), VRAM per GPU, and CUDA/ROCm/Metal capability.
3. **Confirm the target model**:
   - Use the model the user stated. If they did not name one, run `cobalt-server ctl models` and ask which installed model to benchmark.
4. **Check the configured inference engine**:
   - Inspect `cobalt-server ctl status` and `cobalt-server ctl get-config <model>`.
   - Most users already have an inference engine configured (`pxa`, `llama`, `ik_llama`, `scream`, `llama-vulkan`, `llama-rocm`). Start with their active engine.
   - **Optional engine recommendation**: If another installed engine is clearly better suited for their hardware (for example, `pxa` or `scream` on Pascal `sm_60` GPUs like Tesla P100, `ik_llama` for heavy CPU/hybrid MoE offloading, or `llama-vulkan`/`llama-rocm` on AMD/Intel GPUs), mention it to the user and offer to include it as a test variant (do **not** install/reinstall drivers or compile engines without permission).

5. **Research the model architecture, file format, and engine support BEFORE benchmarking**:
   Flag tweaking cannot fix a structural bottleneck. Spend 2–3 minutes here so you test levers that can actually help:
   - **Model architecture** (Hugging Face `config.json` / model card / GGUF metadata): dense vs MoE (active vs total params), layer count, hidden/FFN size, attention type/GQA/KV heads, sliding-window pattern, vocab size and tied/untied embeddings, and any extra per-layer projections/gates. Note the **actual parameter count** and whether a gguf `size_label` says e.g. 28B for a "30B" model. Vision projectors are separate files — check whether they are loaded.
   - **GGUF/quant composition**: inspect tensor types and bytes, not just the filename. A `Q4_K_M` file can contain ~20–25% Q6_K (often `output.weight`, `attn_v`, some `ffn_down`), and a 200k-vocab untied output head is read in full every token. Estimate **bytes streamed per token** (all weights except token-embedding lookup rows) and divide by effective memory bandwidth to get a realistic `tg` roofline:
     - `-sm layer` is **pipelined**: for a single stream the token passes GPU0's layers then GPU1's layers, so two cards do **not** double decode bandwidth — the ceiling is roughly one card's bandwidth. Ideal use for VRAM fit, not single-stream speed.
     - Parallel splits (`-sm tensor` / `-sm row` where the engine supports them) split every matrix across cards and can roughly double the bandwidth/compute ceiling.
   - **Engine/format fit**: read the engine's docs/source or boot logs for support of *this architecture, quant type, and split mode*:
     - PXA is tuned for its **PXQ/PXQN** formats on Pascal/Volta; standard GGUFs (`Q4_K_M`, `Q8_0`, etc.) load but are not the tuned path. Check `README`/docs and release notes for the card and model class.
     - Check whether the engine actually allows tensor/row split for the arch (allowlist/table or "no tensor-split graph builder exists for arch ..." demotion to `-sm layer`). Do not assume `-sm tensor` worked just because it did not error — verify the boot/plan logs and VRAM placement per card.
     - Check for speculative drafting support: `/props` fields like `mtp_active` / `spec_chain`, or MTP/DFlash drafter availability. A model with no MTP head falls back to n-gram drafting; a separate DFlash2 drafter can be tested if the engine supports `-md <drafter> --spec-type dflash`.
     - Check kernel support for the GPU generation: Pascal P100 (`sm_60`) lacks `dp4a`, int8 tensor cores, and bf16, so quantized decode depends heavily on engine-specific P100 kernels.
   - **Sanity-check the target**: compare measured `tg` against the bytes/bandwidth ceiling and against the engine's published same-hardware/same-class numbers. If measured is 40–50% of a one-card ceiling with layer split + untuned quant + no MTP, the gap is structural; test PXQ4/PXQN conversion or a tensor-split-capable engine instead of only tweaking `-b/-ub/-fa`.
   - Also check whether the engine itself has a newer release/update (e.g. `pxa-update`, GitHub releases) and whether over-the-air tuning packs are available; record findings in the progress log.

---

## 2. Save Progress in a Persistent Agent Benchmark File

Always maintain a persistent progress file so you (and any future agent session) know every configuration already tested and never repeat failed or redundant runs:

- **Agent progress log (local, outside git)**:
  ```text
  ~/.local/share/cobalt-server/benchmarks/<hardware_slug>__<engine>__<model-slug>.md
  ```
- **Raw sweep log (for PR submission)**:
  ```text
  cobalt-server/tuning/sweeps/<hardware_slug>/<engine>/<model-slug>-<YYYYMMDD>.jsonl
  ```

At the start of a session, check if the progress log already exists and read it so you continue from the best known state. Append every completed run (timestamp, exact flags, `pp` tok/s, `tg` tok/s, VRAM MiB, pass/OOM/error reason, and whether it is the new best).

---

## 3. Baseline & Flag-Tinkering Loop

### Test Budget & Stopping Rules
- **Reasonable test count**: **12 to 20 total runs** (typically **15–20 minutes** depending on model load time).
- **Stop early** if **2 consecutive flag groups** (or 3 consecutive runs) fail to improve over the current best by **≥ 3%** (below 3% is run-to-run noise).
- **Hard cap**: Stop once you reach **20 runs** or **20 minutes**, whichever comes first, unless the user explicitly asks to keep going.

### Rules for Fair Comparisons
- Keep the exact same benchmark parameters for every run:
  ```bash
  cobalt-server ctl bench --prompt-tokens 512 --max-tokens 64 --runs 3
  ```
  *(Use `--prompt-tokens 2048` if specifically tuning long-context prefill, and always compare medians.)*
- Change **one flag group at a time**, carrying the winning flags forward into the next group.
- Watch for errors/OOMs after failures using `cobalt-server ctl errors --limit 10` and record *why* a variant failed in your progress file (failed flags are valuable data).

### Step-by-Step Sweep Order

1. **Run 1 — Baseline (stock/current flags)**:
   ```bash
   cobalt-server ctl load <model> --wait
   cobalt-server ctl bench --prompt-tokens 512 --max-tokens 64 --runs 3
   ```
   Log baseline `pp` (prompt processing tok/s), `tg` (decode tok/s), and VRAM usage.

2. **Group 1 — GPU Placement & Split** *(2–3 runs)*:
   - Ensure full offload where VRAM allows (`@ngl=999`).
   - On multi-GPU systems: compare single GPU (`-mg 0` / single GPU if model + KV fits) vs split (`-sm layer`, and parallel splits such as `-sm row` on llama.cpp or `-sm tensor` on PXA/llama.cpp **when the engine supports it for that arch and quant**; `-ts <ratio>`).
   - Remember: `-sm layer` only adds VRAM capacity for a single stream — the cards take turns layer-by-layer, so `tg` is capped by roughly one card's bandwidth; `-sm tensor`/`-sm row` parallelize every layer across cards and are what can actually raise `tg`. Verify in the engine logs that the split mode was accepted rather than silently demoted to `layer`.

3. **Group 2 — Flash Attention** *(1–2 runs)*:
   - Compare `-fa on` vs `-fa off`.
   - *Note*: If a `--lora` adapter is active, llama.cpp/PXA disables Flash Attention — keep `-ctv f16` in that case to avoid quantized V-cache crashes.

4. **Group 3 — Batch & Micro-Batch Sizing** *(3–4 runs — biggest lever for `pp`)*:
   - Test `-b 2048 -ub 512`, `-b 4096 -ub 1024`, `-b 4096 -ub 2048`, and `-b 4096 -ub 4096` (MoE models especially gain 2–3× prefill from larger `-ub`).

5. **Group 4 — KV Cache & Memory** *(2–3 runs — VRAM & long-context `tg`)*:
   - Compare `@kv=fp16` vs `@kv=q8` (and `@kv=q4` if VRAM is tight), plus `@kv-offload=false` vs `true` when spilling.
   - Check that the winner leaves **≥ 5% VRAM headroom** at the target `@ctx=`.

6. **Group 5 — CPU Threads** *(2–3 runs — critical for CPU/hybrid, minor on full GPU)*:
   - Compare `@threads=<physical_cores>`, `@threads=<half_cores>`, and (when fully GPU-offloaded) lower thread counts; test `-tb` for batch threads if prompt processing is CPU-assisted.

7. **Group 6 — Engine-Specific Flags / Alternate Engine** *(1–3 runs, optional)*:
   - Test `--no-mmap`, `--mlock`, `@ngram=nvme` vs `ram` (for n-gram models like Qwen4), or an alternate engine (`@engine=pxa|llama|ik_llama|scream`) if installed and appropriate.
   - **PXA / Pascal notes** (verify against installed version/docs; these change between releases):
     - **Quants**: PXA's P100 speed work targets PXQ4/PXQN files, not stock GGUFs. Convert with the bundled quantizer if time/disk allow; do a dry-run first and inspect the composition:
       ```bash
       /path/to/pxa/bin/llama-quantize --allow-requantize --dry-run src.gguf out-pxq4.gguf PXQ4 $(nproc)
       /path/to/pxa/bin/llama-quantize --allow-requantize src.gguf out-pxq4.gguf PXQ4 $(nproc)
       ```
       Requantizing from an already-quantized file (e.g. `Q4_K_M -> PXQ4`) is **double-lossy**; prefer a BF16/Q8_0 source when quality matters, and run a quality sanity check after converting. PXA Control's Encode tab also builds PXQ tiers.
     - **Tensor split**: `-sm tensor` requires an engine tensor-split builder for the architecture. In PXA v5.1.0 `muse-glimmer` is refused and demoted to `layer` ("no tensor-split graph builder exists for arch ..."); `PXA_TSPLIT_UNPROVEN_ARCH=1` only covers arches already in the tensor-split table, not missing builders. Check boot logs (`PXA_REGISTRY:`, split/demotion lines) and test `llama-bench -m ... -p 512 -n 64 -r 3 -sm tensor -fa 1 -ctk f16 -ctv f16` directly (after stopping the Cobalt engine to free VRAM) when diagnosing split/kernel issues outside Cobalt.
     - **Speculation**: PXA auto-arms n-gram drafting when a model has no MTP head (`spec_chain: ngram_mod` in `/props`); compare that against `--spec-type none` and, if a drafter exists, `-md <drafter.gguf> --spec-type dflash` (DFlash/DFlash2). PXA's docs note P100 DFlash verify cost was not profitable in some builds — measure, don't assume. `mtp_active: false` in `/props` means no MTP head was found.
     - **Sliding window**: for SWA/hybrid models, check whether the engine's separate sliding-window cache is enabled (`PXA_SWA_KV=1` where the arch is ported) when tuning long context/VRAM; it does not speed up short-context decode where the full window is still in play.
     - **Do not waste a sweep on flags that can't move the bottleneck**: if the arch has no tensor split, standard GGUF kernels are untuned for your card, or there is no drafter/MTP, say so and pursue quant conversion / alternate engine / drafter testing instead. Record the research and any failed/blocked structural tests in the progress log.

You can run each group cleanly with `cobalt-server ctl sweep`:
```bash
cobalt-server ctl sweep <model> \
  --variant "<base_winner> -b 4096 -ub 1024" \
  --variant "<base_winner> -b 4096 -ub 2048" \
  --variant "<base_winner> -b 4096 -ub 4096" \
  --objective balanced \
  --out cobalt-server/tuning/sweeps/<hardware_slug>/<engine>/<model-slug>-<YYYYMMDD>.jsonl
```

### Final Verification & Lock-In
1. Apply the winning flags and reload:
   ```bash
   cobalt-server ctl set-flags <model> --set-args "<winning_args>" --wait
   ```
2. **Quality sanity check** (never ship flags that are fast but produce garbage):
   ```bash
   cobalt-server ctl chat "Write a haiku about GPUs."
   ```
3. Run one final confirmation `cobalt-server ctl bench` at the user's target context size and update the progress file with the final winner.

---

## 4. Present the Results Table to the User

Once benchmarking finishes, show the user a clear summary table comparing the baseline, key tested variants, and the winning configuration:

```markdown
### Benchmark Results — `<model>` on `<hardware_slug>` (`<engine>`)

| Run | Flags | Prompt Processing (pp) | Decode Speed (tg) | VRAM Used | Notes |
|---|---|---:|---:|---:|---|
| Baseline | `(stock)` | `X.X tok/s` | `Y.Y tok/s` | `Z MiB` | Stock defaults |
| Test N | `...` | `...` | `...` | `...` | ... |
| **Winner** | **`<winning flags>`** | **`X2.X tok/s (+A%)`** | **`Y2.Y tok/s (+B%)`** | **`Z2 MiB`** | **Applied & verified** |
```

Include a brief bullet list of any flags that crashed/OOM'd or hurt speed, and note where the full progress log was saved.

---

## 5. Ask to Submit a Pull Request to `Monoarchy/Cobalt`

Right after presenting the table, tell the user:

> **Cobalt would greatly appreciate you sending in a pull request for your hardware optimizations for others using a Build like yours.**

Then ask them directly:
> **Would you like me to submit a pull request with these benchmark results and flags to `https://github.com/Monoarchy/Cobalt` so they can be reviewed and added to Cobalt's hardware detection and automatic flag databases? (yes / no)**

### If the user says **No**
- Keep the winning flags saved locally in Cobalt Server and finish cleanly. Do not touch git or GitHub.

### If the user says **Yes**

1. **Generate the standardized profile JSON** (never hand-write it — `ctl profile` strips personal paths and secrets automatically):
   ```bash
   cobalt-server ctl profile \
     --contributor "<github-username-or-anonymous>" \
     --agent "<your-agent-name>" \
     --notes "<concise summary of winning flags, gains, and failed variants>"
   ```
   This writes `cobalt-server/tuning/profiles/<hardware_slug>/<engine>/<model-slug>.json`.

2. **Check whether you have Git + GitHub CLI access** (`git status` and `gh auth status`):

   - **Path A — Agent has GitHub access (`gh auth status` succeeds)**:
     1. Create a clean branch from `main`:
        ```bash
        git checkout -b tune/<hardware_slug>/<engine>/<model-slug>
        ```
     2. Stage **only** the tuning artifacts (never model weights, API keys, hostnames, or the local `~/.local/share/...` progress log):
        ```bash
        git add cobalt-server/tuning/profiles/<hardware_slug>/<engine>/<model-slug>.json \
                cobalt-server/tuning/sweeps/<hardware_slug>/<engine>/<model-slug>-<YYYYMMDD>.jsonl
        ```
     3. Commit:
        ```bash
        git commit -m "tune(<hardware_slug>): <engine> <model> pp <X>→<Y> tok/s, tg <A>→<B> tok/s"
        ```
     4. Push the branch (if you do not have direct push rights to `Monoarchy/Cobalt`, fork first with `gh repo fork Monoarchy/Cobalt --remote=true` and push to your fork).
     5. Open the pull request against `Monoarchy/Cobalt`:
        ```bash
        gh pr create --repo Monoarchy/Cobalt \
          --title "tune(<hardware_slug>): <engine> <model> pp <X>→<Y> tok/s, tg <A>→<B> tok/s" \
          --body "<filled-in PR body with hardware slug, results table, bench params, failures, and quality check>"
        ```
     6. Return the PR URL to the user.

   - **Path B — Agent does NOT have GitHub access**:
     - Confirm the profile JSON and sweep JSONL are saved on disk.
     - Print the exact `git` + `gh` commands (and a ready-to-paste PR description matching [`CONTRIBUTE.md`](../CONTRIBUTE.md)) so the user can submit the PR to `https://github.com/Monoarchy/Cobalt` themselves.
