# hydrography-gpu

[![CI](https://github.com/FelixOyeleke/hydrography-gpu/actions/workflows/ci.yml/badge.svg)](https://github.com/FelixOyeleke/hydrography-gpu/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](#license)

A native Rust + CUDA hydrographic processing engine for Kongsberg \`.kmall\` (\`#MRZ\` v0–v3) multibeam bathymetry:
- **\`kmall-rs\`**: Memory-mapped \`.kmall\` \`#MRZ\` v0–v3 binary parser, \`#MRZ\` v3→v0 compatibility converter, and \`.asvp\` / CARIS \`.svp\` (\`[SVP_VERSION_2]\`) sound-velocity profile parser.
- **\`raytrace-cpu\`**: Multi-threaded Rayon FP64 & FP32 constant-gradient Snell's-law circular-arc ray tracer with intermediate layer-boundary trajectory tracking.
- **\`raytrace-gpu\`**: Runtime-compiled CUDA (NVRTC) FP64 & FP32 ray-tracing and GPU-resident repeated multi-SVP / boresight kernels.
- **\`boresight-opt\`**: GPU-resident boresight optimizer with parameter observability checks, spatial residual autocorrelation block-size estimation, and 200-resample spatial-block-bootstrap 95% confidence intervals.
- **\`bench-runner\`**: Reproducible end-to-end benchmark & validation harness on public-domain **NOAA Ship *Ferdinand R. Hassler* \`FH2402T\`** (OPR-A366-FH-24, Gulf of Maine, Kongsberg EM 2040 Dual-Head, \`#MRZ v3\`).

## Reproducing All Paper Results (100% Public-Domain NOAA Data)

### 1. Download Public-Domain NOAA \`FH2402T\` Survey Data
All 15–16 Kongsberg EM 2040 \`.kmall.gz\` lines and the Gulf of Maine XBT \`.svp\` archive are hosted publicly by NOAA NCEI (no credentials required):
\`\`\`bash
python scripts/download_noaa_data.py
\`\`\`

### 2. Run CPU & Parser Verification Suite (No GPU Required)
\`\`\`bash
cargo test --release -p kmall-rs -p raytrace-cpu
\`\`\`

### 3. Run Full Benchmark, Boresight Rigor & Crossline Suite (NVIDIA CUDA GPU)
\`\`\`bash
cargo build --release --bin bench-runner
NOAA_SURVEY_DIR=/path/to/NOAA_Survey ./target/release/bench-runner
\`\`\`

### 4. Run Independent 50-Digit \`mpmath\` & \`DOP853\` ODE Math Validation
\`\`\`bash
python validation/independent_math_validation.py
python validation/noaa_phase1_and_phase7_audit.py
\`\`\`

## Reference Hardware & Verified Results (\`benchmarks/results_v5.json\`)
- **Hardware**: NVIDIA GeForce RTX 5070 Ti (Blackwell SM 12.0, 16 GB GDDR7), AMD Ryzen 9 5900X (12C/24T), 64 GB RAM, Samsung SSD 980 PRO 2TB NVMe.
- **Toolchain**: \`rustc 1.100.1 (20ddd0171 2026-11-25)\`, CUDA Driver 617.42 / NVRTC 12.9.
- **Dataset**: NOAA \`FH2402T\` (15 lines, 3.29 GB, 56,194 \`#MRZ v3\` pings, 22,477,600 soundings, 240-layer Gulf of Maine XBT SVP \`Δc = 26.8 m/s\`).
- **Key Verified Metrics** (see \`evidence_ledger.csv\` for full provenance):
  - **Ingestion**: Cold read \`1,075.5 ms\` (\`3,055 MB/s\`), warm mmap E2E \`738.4 ms\` (\`4,450 MB/s\`, **42.8× faster** than Python \`.kmall\` baseline at \`104.0 MB/s\`).
  - **Complete E2E Repeated Workloads vs. 24-Thread CPU**: 100-SVP FP32 re-trace **129.0×** (\`3.07 s\` vs \`396.7 s\`); 10-pass resident FP32 **82.3×**; 1,089-candidate 3D boresight **20.6×** (\`264.6 ms\` vs \`5,463.1 ms\`).
  - **Independent Math Verification (8 Regimes)**: Max GPU FP64 error \`≤ 5.35e-4 mm\` across all 8 regimes (including NOAA XBT SVP \`1.38e-8 mm\` and 500 m thermocline \`5.06e-9 mm\`), zero NaNs/Infs.
  - **Roll Recovery Rigor (20 Noisy MC Draws + Spatial Block Bootstrap, \`L_corr = 60 m\`, \`96 m\` blocks)**: Bias \`+0.0090°\`, RMSE \`0.0092°\`, 95% CI coverage \`100%\`, mean CI width \`0.0616°\`, failure rate \`0%\`.
  - **Independent Crossline Consistency (\`196,759\` comparisons, mean depth \`177.4 m\`)**: \`97.5%\` within IHO S-44 Special Order, \`100.0%\` within Order 1a.

## License
Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
