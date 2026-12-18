# Sidewinder v1.0 Workflow Rules

1. **Strict No-Edit / No-Commit Gate**
   - Never create, modify, or delete files or run `git add` / `git commit` without explicit user go-ahead.
   - Never wipe or overwrite the user's explanatory comments.

2. **Commit-0 & Repo Hygiene**
   - Keep `build*/`, `cmake-build-*/`, `.idea/`, `.cache/`, `compile_commands.json`, `*.ncu-rep`, and `NOTES.txt` ignored in `.gitignore`.
   - Keep verified `results/*.csv` tracked in Git.
   - Ensure `git init` and Commit 0 are in place before running benchmarks so `provenance.h` stamps real Git commit hashes.

3. **Strict Pedagogical Hot-Path Split (Zero Spoilers)**
   - **Assistant owns off-hot-path plumbing:** `CMakeLists.txt`, `CMakePresets.json`, CLI harness, `cublasSgemm` baseline wrapper, CSV provenance logger, Linux/Colab runner scripts, `matplotlib` plotters, and decoding `-Xptxas=-v` / `compute-sanitizer` / `ncu` output.
   - **User owns 100% of `__global__` and `__device__` kernel bodies in CLion:** Scaffold clean signatures, invariants, ASCII memory-layout diagrams, and Socratic `// Q:` prompts only—never leak completed kernel logic inside comments. Review implementations rigorously afterward.

4. **Pre-Coding GPU Red-Team & AMD ROCm Translation Check**
   - Before each kernel, list exact silent-bug and hardware traps (RAW/WAR `__syncthreads()` hazards, 32-bank 4-byte SRAM conflicts, 16-byte `float4` alignment, `-INFINITY` out-of-bounds masking in online softmax, register-pressure occupancy cliffs).
   - Include a 2-line **CUDA -> AMD CDNA/RDNA (ROCm/HIP)** mapping note at every milestone (`kWarpSize = 32` vs. 64-lane AMD wavefronts, Shared Memory vs. 64 KB LDS, Tensor Cores vs. Matrix Cores).

5. **Two-Preset Build Discipline (Avoid the CUDA `-G` Trap)**
   - `Release` (`build/` — Daily Driver, Benchmarks & `ncu` Profiling): Host `-O3 -DNDEBUG -Wall -Wextra`; CUDA `-O3 -DNDEBUG -lineinfo -Xptxas=-v,-warn-lmem-usage,-warn-spills`. Never pass `-G` to optimized builds.
   - `Debug` (`build-debug/` — Emergency `cuda-gdb` Stepping Only): Host `-O0 -g`; CUDA `-O0 -g -G`. Never time or profile this build.

6. **Benchmark & Plot Integrity**
   - Zero synthetic/fallback arrays in `scripts/plot_roofline.py` (skip unmeasured series cleanly; never print false `PASS` labels).
   - Always visually inspect generated `.png` plots with `read_file` to catch and fix legend, callout, or axis collisions before presenting them.
   - Time kernels strictly with `cudaEventRecord` after warmup rounds, reset output buffers outside `[start, stop]` before every round, execute remote/Colab commands one step at a time, and write distinct CSV filenames per run.

7. **First-Class Live Engineering Journal**
   - Maintain `docs/analyses/gap_analysis.md` (write quantitative bottleneck hypotheses *before* running benchmarks) and `docs/journal.md` from Day 1 (`Entry -> Hypothesis -> Kernel Design -> PTXAS/Sanitizer/GFLOPS/NCU Result -> Root Cause & AMD HIP Note`), ending each milestone with 2–3 short reflection questions.
