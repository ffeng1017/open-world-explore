"""Print the index of the least-busy GPU that fits the request, or -1 (shared servers).

usage: python3 scripts/gpu_pick.py [min_free_gb] [max_util_pct]   (defaults 20, 100)

Samples nvidia-smi 6 times over ~10 s and uses the mean utilisation and the
minimum free memory. Per-GPU numbers go to stderr. Examples: light work such as
rendering or VAE encoding: ``gpu_pick.py 20``; training only on an idle GPU:
``gpu_pick.py 90 10``. Export the result as both CUDA_VISIBLE_DEVICES and
MUJOCO_EGL_DEVICE_ID (plain mujoco EGL ignores CUDA_VISIBLE_DEVICES)."""
import subprocess, sys, time
min_free = float(sys.argv[1]) if len(sys.argv) > 1 else 20
max_util = float(sys.argv[2]) if len(sys.argv) > 2 else 100
util, free = {}, {}
for _ in range(6):
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free", "--format=csv,noheader,nounits"], text=True)
    for line in out.strip().splitlines():
        i, u, f = [x.strip() for x in line.split(",")]
        util.setdefault(int(i), []).append(float(u)); free.setdefault(int(i), []).append(float(f) / 1024)
    time.sleep(2)
cands = [(sum(u) / len(u), i) for i, u in util.items() if min(free[i]) >= min_free and sum(u) / len(u) <= max_util]
for i in sorted(util):
    print(f"# gpu {i}: util {sum(util[i])/len(util[i]):.0f}% free {min(free[i]):.0f} GB", file=sys.stderr)
print(min(cands)[1] if cands else -1)
