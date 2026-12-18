# System + GPU Overview

A lightweight, dependency-free Linux command-line app that combines CPU and RAM data from `top` with `nvidia-smi` and `amd-smi` into a single view. Designed around **NVIDIA-SMI 580.178.04** and **AMD-SMI 27.1.0** output, as provided in the sample.

## Example output

A snapshot from a mixed NVIDIA and AMD system, using `--amd-temperature edge`:

```text
SYSTEM + GPU OVERVIEW  •  2026-12-18T21:16:57+01:00  •  4 GPU devices  •  NV 580.196.07 / ROCm 10.1.0
═════════════════════════════════════════════════════════════════════════════════════════════════════
SYSTEM (from top)
CPU non-idle:                   11.4%  [===.....................]
RAM used:      55.1 / 60.5 GiB  91.2%  [======================..]

GPU MEMORY
Dedicated VRAM allocated: 45.4 / 79.7 GiB  [===========.........]  57%
(Combined allocations, not a single addressable memory pool)

GPU   MODEL                        GPU%   TEMP       POWER   FAN  VRAM USED / TOTAL       VRAM%  MEMORY
──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
NV0   NVIDIA GeForce RTX 4070 ...   25%   45°C     72/285W   30%  14.1 / 16.0 GiB           88%  [===========.]
AMD0  Radeon AI PRO R9700          100%   72°C    276/300W   55%  31.3 / 31.9 GiB           98%  [============]
AMD1  Radeon AI PRO R9700            2%   41°C     15/300W   25%  0.1 / 31.9 GiB             0%  [............]
AMD2  AMD Radeon Graphics             —   50°C           —     —  0.0 / 30.2 GiB             0%  shared
TOTAL                                             363/885W   (41% of caps)

GPU PROCESSES (VRAM reported per GPU)
──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
4865    /usr/lib/xorg/Xorg
         └─ NV0      0.00 GiB
1152957 strata-vision-
         └─ AMD0     1.30 GiB
1152984 strata
         └─ AMD0    29.00 GiB
1152993 ...127/mixed/engine-front/strata
         └─ NV0     14.06 GiB

* AMD Radeon Graphics uses a shared-memory pool; excluded from dedicated VRAM totals.
```

## Requirements

- Linux, Python 3.10+.
- `top` (procps/procps-ng) for CPU and RAM statistics.
- NVIDIA drivers with `nvidia-smi` and/or AMD-SMI with `amd-smi` available in `PATH`.
- No `pip install` required. One GPU vendor can be absent; the available vendor is shown.

## Run

```bash
python3 gpu_overview.py
```

Refresh the dashboard every two seconds:

```bash
python3 gpu_overview.py --watch 2
```

Show AMD edge temperatures instead of the default hotspot readings:

```bash
python3 gpu_overview.py --watch 2 --amd-temperature edge
```

AMD's hotspot (junction) is the hottest reported point on the GPU die. Edge is
a separate sensor reading, not a calculated average, and is typically lower
than hotspot. This option queries live `amd-smi metric --temperature --json`;
edge readings are unavailable with `--amd-file` or `--demo` and appear as `—`
when unsupported. NVIDIA temperatures are unchanged. The selected AMD reading
is also used for `temperature_c` in JSON output.

Show five snapshots then exit:

```bash
python3 gpu_overview.py --watch 2 --count 5
```

Export a machine-readable snapshot:

```bash
python3 gpu_overview.py --json > snapshot.json
```

Stream newline-separated JSON snapshots:

```bash
python3 gpu_overview.py --watch 2 --json >> gpu-history.jsonl
```

## Try the included data without GPUs

```bash
python3 gpu_overview.py --demo
```

The `--demo` mode includes **illustrative** CPU and RAM values in `examples/top.txt`; these were not measured on your host.

You can test your own captured raw outputs:

```bash
nvidia-smi > nvidia.txt
amd-smi > amd.txt
top -b -n 2 -d 0.2 > top.txt
python3 gpu_overview.py --nvidia-file nvidia.txt --amd-file amd.txt --top-file top.txt
```

To test a layout where one vendor isn't available, use `--nvidia-file` or `--amd-file` for just that vendor. The other will be run live or reported as missing.

## Metrics shown

- **CPU non-idle %** from the second `top` snapshot (`100 - %id`) with a utilization bar. This is not Linux's load average and includes I/O wait.
- **RAM used / total** and percent bar from the `top` physical-memory summary (excluding the `buff/cache` portion reported by `top`; RAM is separate from GPU VRAM).
- GPU index is **vendor-qualified**, e.g. `NV0`, `AMD0`, `AMD1`.
- Name, utilization, temperature, fan, power use / cap.
- A `TOTAL` row below the device rows shows **cumulative GPU power draw** in the POWER column (`used/cap W`, e.g. `234/600W`), aligned under the per-GPU power values, with the share of the combined caps, e.g. `(39% of caps)`, starting in the FAN column.
- Per-GPU memory used / total, relative utilization and bar chart.
- Overall dedicated VRAM allocated, **excluding an integrated Radeon Graphics shared-memory pool**.
- Processes grouped by PID, with per-device memory allocations. A `llama-server` PID appearing on three GPUs is grouped as one process.
- `--json` output for automation.

**Important interpretation notes:**

- `top -b -n 2 -d 0.2` samples twice with a 0.2-second interval. This avoids relying on the first CPU reading, which can reflect time since boot. Each refresh invokes the tool again.
- CPU or RAM statistics show `unavailable` if `top` cannot run or its summary is unrecognized; the GPU overview still works, with a warning.
- For locales with decimal commas, the application sets `LC_ALL=C` for command outputs so its parsers see decimal points.


- The `TOTAL` power row sums the per-device `power.draw` / `amd-smi` values captured in the same snapshot. A device that reports `N/A` contributes nothing and is not counted, so the total covers *N of M* GPUs and is not a whole-system (CPU + GPU) measurement. `--json` exposes `total_power_w`, `total_power_cap_w` and `power_reporting_gpu_count`.
- The displayed VRAM sum is an **accounting total** across discrete devices, *not* one memory pool. Actual model offload limits depend on the distribution of tensors/weights across GPUs.
- NVIDIA's MiB and AMD's MB/GB columns are normalized to MiB using the byte-scale convention commonly used in CLI GPU reporting (`1 GB = 1024 MiB`). As tools evolve, confirm units for your installed release if byte-level accuracy is essential.
- The snapshot process memory may not add up exactly to the GPU-level memory allocations; driver reservations, graphics workloads and accounting differ.
- NVIDIA and AMD utilization percentages come from separate tools, so they are **not synchronized** to precisely the same sampling instant.
- The application deliberately parses the *human-readable* output matching your example. New versions or alternative table layouts may require parser adjustments. The native tool JSON interfaces or direct AMD-SMI/NVML libraries are a natural next step for broader compatibility.
- `amd-smi` may return incomplete process names due to permissions; try running each vendor tool directly to diagnose access problems.

## Run tests

```bash
python3 -m unittest discover -s tests -v
```

## Files

- `gpu_overview.py` — application; no extra dependencies.
- `examples/nvidia-smi.txt`, `examples/amd-smi.txt`, `examples/top.txt` — captured GPU data and illustrative system data.
- `tests/test_gpu_overview.py` — parser and output tests.


## Rendering note

This version uses bracketed ASCII bars (`[====....]`) instead of Unicode block characters to improve compatibility with terminal fonts and line-height rendering.
