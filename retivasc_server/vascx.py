"""Run the official VascX (retinalysis-vascx, Eyened) on staged photos and read its biomarkers.

VascX is called through its own command line, unmodified, as AutoMorph v2 is: first
`vascx run-models` (its preprocessing and its quality, vessel, artery/vein, disc and fovea models),
then `vascx calc-biomarkers` with a feature set (by default full_v3, the one VascX recommends and its
web app uses). Its code is not part of RetiVASC: it is installed on its own (PolyForm Noncommercial),
for example in its own environment, and found through the settings:
  RETIVASC_VASCX            the `vascx` command               (default: `vascx` on the PATH)
  RETIVASC_VASCX_DEVICE     the device for run-models        (default: cpu; on Apple silicon its fovea
                            model needs an operator MPS lacks)
  RETIVASC_VASCX_FEATURES   the feature set                  (default: full_v3)
The same keys (vascx, vascx_device, vascx_feature_set) can be set in retivasc.local.json.
"""

from __future__ import annotations

import csv
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import config

VASCX = config.get("vascx", "RETIVASC_VASCX", shutil.which("vascx") or "vascx")
DEVICE = config.get("vascx_device", "RETIVASC_VASCX_DEVICE", "cpu")
FEATURE_SET = config.get("vascx_feature_set", "RETIVASC_VASCX_FEATURES", "full_v3")
LOG = "retivasc_vascx.log"
# what the web UI shows per photo, under <data_root>/seg/: VascX's own pictures (its vessel, artery/vein and
# disc files are label maps, 0-3, which look black; its overlay shows them)
IMAGES = {"overlay": "overlays", "photo": "preprocessed_rgb"}


def available() -> bool:
    return bool(shutil.which(VASCX) or Path(VASCX).is_file())


def run(data_root: Path | str, jobs: int = 4) -> None:
    """VascX on <data_root>/images: segmentations into seg/, biomarkers into report/."""
    data_root = Path(data_root)
    steps = [
        [VASCX, "run-models", str(data_root / "images"), str(data_root / "seg"), "--device", DEVICE],
        [VASCX, "calc-biomarkers", str(data_root / "seg"), str(data_root / "report"),
         "--feature-set", FEATURE_SET, "--n-jobs", str(jobs), "--no-report"],
    ]
    env = {"PYTORCH_ENABLE_MPS_FALLBACK": "1", **os.environ}
    with open(data_root / LOG, "w", encoding="utf-8") as log:
        for cmd in steps:
            log.write(" ".join(cmd) + "\n")
            log.flush()
            proc = subprocess.run(cmd, cwd=str(data_root), env=env, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                raise RuntimeError(f"VascX {cmd[1]} failed (exit {proc.returncode}); see {data_root / LOG}")


def failure_detail(data_root: Path | str, lines: int = 25) -> str:
    p = Path(data_root) / LOG
    if not p.exists():
        return ""
    return f"--- end of {LOG} ---\n" + "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


@dataclass
class RunOutputs:
    columns: list[str]                                  # VascX's biomarker columns, in its order
    biomarkers: dict[str, dict[str, float | None]]      # image id (the staged stem) -> column -> value
    names: dict[str, str]                               # column -> VascX's display name, when it gives one


def _number(text: str) -> float | None:
    if text is None or text.strip() == "":
        return None
    try:
        v = float(text)
    except ValueError:
        return None
    return None if math.isnan(v) or math.isinf(v) else v


def load(data_root: Path | str) -> RunOutputs:
    report = Path(data_root) / "report"
    with open(report / "biomarkers.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(report / "biomarkers.csv", newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    key = header[0]  # VascX names the image column "id"
    columns = header[1:]
    biomarkers = {r[key]: {c: _number(r.get(c, "")) for c in columns} for r in rows}
    names: dict[str, str] = {}
    for meta in ("biomarkers.metadata.csv", "data_dictionary.csv"):
        p = report / meta
        if p.exists():
            with open(p, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    var = r.get("variable") or r.get("name") or r.get("column")
                    label = r.get("display_name") or r.get("display") or r.get("label")
                    if var and label:
                        names[var] = label
            break
    return RunOutputs(columns, biomarkers, names)
