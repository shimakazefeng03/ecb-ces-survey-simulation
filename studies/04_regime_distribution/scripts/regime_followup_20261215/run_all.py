"""Reproduce the follow-up from the packaged frozen inputs; no APIs."""
from pathlib import Path
import subprocess,sys
HERE=Path(__file__).resolve().parent
for name in ['diagnose.py','experiments.py','add_baselines.py','evaluate.py','verify_report.py']:
    subprocess.run([sys.executable,str(HERE/name)],cwd=HERE.parents[1],check=True)
