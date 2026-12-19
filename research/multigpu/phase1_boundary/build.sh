#!/usr/bin/env bash
# Build the Phase 1 baseline into a NEW directory and record what was built.
# Usage: build.sh NEW_OUTPUT_DIR CUDA_ARCH   (e.g. sm_80 for A100, sm_90 for H100, sm_87 for Orin)
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../../.." && pwd)"
out="${1:?Usage: build.sh NEW_OUTPUT_DIR CUDA_ARCH}"
arch="${2:?Specify a CUDA architecture such as sm_80}"
[[ "$arch" =~ ^sm_[0-9]+$ ]] || { echo "Architecture must look like sm_80" >&2; exit 2; }
mkdir "$out"   # refuses to overwrite an existing build
out="$(cd -- "$out" && pwd)"

python3 "$here/generate_physics.py" --check
c++ -std=c++17 -O2 "$here/lanemap_host_test.cpp" -o "$out/lanemap-host-test"
"$out/lanemap-host-test" | tee "$out/lanemap-host-test.log"

nvcc_bin="${NVCC:-nvcc}"
# Same flags as the earlier multi-GPU studies, so the oracle and the baseline
# share one floating-point configuration inside a single binary.
flags=(-O3 --use_fast_math -lineinfo -std=c++17 "-arch=$arch" -Xcompiler -pthread)
"$nvcc_bin" "${flags[@]}" "$here/baseline.cu" -o "$out/baseline"
"$nvcc_bin" --version > "$out/nvcc-version.txt"
printf '%s\n' "${flags[@]}" > "$out/build-flags.txt"

python3 - "$root" "$out" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2])
sources = ['research/multigpu/phase1_boundary/baseline.cu', 'research/multigpu/phase1_boundary/lanemap.cuh',
           'research/multigpu/phase1_boundary/generated_physics.cuh', 'research/multigpu/phase1_boundary/generate_physics.py',
           'research/multigpu/partitioned.cu', 'research/multigpu/gpu_resident_exchange/slots.cuh',
           'research/multigpu/gpu_resident_exchange/protocol.h', 'src/simulator/scalable_junction_simulator.cu',
           'src/simulator/mobil.cuh', 'src/simulator/junction_simulator.h', 'tools/motion_context.cuh',
           'tools/compact_motion.cuh', 'tools/leader_index.cuh', 'tools/leader_radix.cuh',
           'tools/junction_request_index.cuh', 'tools/incremental_leaders.cuh']
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def git(*args):
    try: return subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception: return None
manifest = {'commit': git('rev-parse', 'HEAD'), 'dirty': bool(git('status', '--porcelain')),
            'sources': {s: digest(root / s) for s in sources},
            'binaries': {b: digest(out / b) for b in ('baseline', 'lanemap-host-test')}}
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(out / 'manifest.json')
PY
