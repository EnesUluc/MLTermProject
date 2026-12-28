"""Rebuild training-only analyses and CV. Never import or call the final stage."""
import os
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    env = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="6")
    for name in ["run_m2", "m3_controlled_experiments", "m3_mlp_error_analysis", "m3_model_comparison"]:
        subprocess.run([sys.executable, "-u", Path(__file__).with_name(name+".py")],
                       env=env, check=True)
