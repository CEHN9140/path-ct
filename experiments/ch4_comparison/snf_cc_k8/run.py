"""Replay the K=4 characterization workflow on the frozen K=8 consensus labels."""
import sys
from pathlib import Path
from shutil import copyfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from snf_cc_k4.run import main

if __name__ == "__main__":
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    for name in ("til_additional_audit.csv", "til_additional_metrics.csv"):
        copyfile(HERE.parent / "snf_cc_k4" / "outputs" / name, out / name)
    main(k=8, out=out)
