#!/usr/bin/env python3
"""Run the recovered original analyses against the checksum-pinned M13 input.

No archived results are overwritten. Uses Astropy when installed; otherwise
a minimal reader of the one known, hash-verified, unscaled FITS test fixture.
This launcher is new; the two files under src/ are the recovered originals.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from urllib.request import urlopen
import json
import platform

import numpy as np
import pandas as pd
import scipy
import matplotlib

ROOT = Path(__file__).resolve().parent
SHA = "eb3e208edbe302cae0ea45d17ab618930d85847da3f5e6ffd53d9410ec0a5a45"
FITS_URL = "https://raw.githubusercontent.com/astropy/astropy/main/astropy/io/fits/hdu/compressed/tests/data/m13.fits"


def check(path: Path) -> Path:
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError(f"Incorrect M13 FITS file: {path}. Expected SHA-256 {SHA}")
    return path.resolve()


def obtain(local: Path | None, allow_download: bool) -> Path:
    if local is not None:
        return check(local)
    candidate = ROOT / "data" / "m13.fits"
    if candidate.is_file():
        return check(candidate)
    try:
        import astropy
        for p in Path(astropy.__file__).resolve().parent.glob("**/m13.fits"):
            if hashlib.sha256(p.read_bytes()).hexdigest() == SHA:
                shutil.copy2(p, candidate)
                return check(candidate)
    except ImportError:
        pass
    if not allow_download:
        raise FileNotFoundError("Supply --fits /path/to/m13.fits or --download")
    with urlopen(FITS_URL, timeout=45) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Upstream FITS differs from the pinned input; download stopped.")
    candidate.parent.mkdir(parents=True, exist_ok=True)
    candidate.write_bytes(raw)
    return check(candidate)


@contextlib.contextmanager
def open_known_fits(path):
    """Only this exact FITS image; never use as a general FITS reader."""
    raw = check(Path(path)).read_bytes()
    header = raw[:2880].decode("ascii")
    cards = {header[i:i+8].strip(): header[i+10:i+80].split("/")[0].strip()
             for i in range(0, 2880, 80) if header[i+8:i+10] == "= "}
    assert cards["BITPIX"] == "16" and cards["NAXIS"] == "2"
    assert cards["NAXIS1"] == cards["NAXIS2"] == "300"
    assert "BSCALE" not in cards and "BZERO" not in cards
    image = np.frombuffer(raw[2880:2880+180000], dtype=">i2").reshape(300, 300)
    yield [SimpleNamespace(data=image, header=cards)]


def compare_outputs(output: Path) -> dict:
    archived = ROOT / "results" / "tables"
    generated = output / "results" / "tables"
    report = {}
    rtol, atol = 1e-9, 1e-10
    for p in sorted(archived.glob("*.csv")):
        a = pd.read_csv(p)
        b = pd.read_csv(generated / p.name)
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            raise AssertionError(f"Shape/columns changed: {p.name}")
        for column in a.columns:
            if p.name.startswith("table01") and column == "value":
                for av,bv in zip(a[column],b[column]):
                    try:
                        aa,bb = float(av),float(bv)
                    except (ValueError,TypeError):
                        if str(av) != str(bv):
                            raise AssertionError(f"{p.name}: {av!r} != {bv!r}")
                    else:
                        np.testing.assert_allclose(aa,bb,rtol=rtol,atol=atol)
            elif pd.api.types.is_numeric_dtype(a[column]):
                np.testing.assert_allclose(a[column], b[column], rtol=rtol, atol=atol, equal_nan=True)
            else:
                pd.testing.assert_series_equal(a[column], b[column], check_dtype=False)
        report[p.name] = "PASS (numeric tolerance; categorical fields identical)"
    fn = "Astropy_M13_projected_star_peaks_point_cloud.csv"
    a = pd.read_csv(ROOT / "data" / fn)
    b = pd.read_csv(output / "data" / fn)
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
    report[fn] = "PASS (all 139 peak coordinates and intensities)"
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fits", type=Path)
    p.add_argument("--download", action="store_true", help="Retrieve the public hash-pinned FITS if absent")
    p.add_argument("--output", type=Path, default=Path("rerun"))
    args = p.parse_args()
    out = args.output.resolve()
    if out == ROOT or ROOT in out.parents and out.parts[len(ROOT.parts)] in ("results", "data", "src", "revision_tools"):
        raise ValueError("Choose an independent output folder.")
    out.mkdir(parents=True, exist_ok=True)
    input_path = obtain(args.fits, args.download)
    # Stage the verified file under its original basename; the source note
    # in the original analysis includes the basename.
    staged = out / "data" / "m13.fits"
    staged.parent.mkdir(parents=True, exist_ok=True)
    if input_path != staged.resolve():
        shutil.copy2(input_path, staged)
    input_path = check(staged)
    sys.path.insert(0, str(ROOT / "src"))
    import ellipsoid_extreme_diameter_analysis as empirical
    empirical.locate_astropy_m13 = lambda: input_path
    if empirical.fits is None:
        empirical.fits = SimpleNamespace(open=open_known_fits)
        reader = "hash-pinned NumPy FITS reader (same original pixel array)"
    else:
        reader = f"Astropy {empirical.astropy.__version__}"
    settings = empirical.parse_args(["--source","astropy_m13","--output_root",str(out),
        "--bootstrap_reps","300","--seed","20260625","--peak_quantile","0.965",
        "--local_max_size","5","--smooth_sigma","1.0","--min_separation","4.0",
        "--top_pairs","60","--top_pair_fraction","0.01"])
    empirical.run_analysis(settings)
    subprocess.run([sys.executable,str(ROOT / "src" / "theorem_calibration_simulation.py"),
                    "--output_root",str(out),"--B","200","--seed","20260625"], check=True)
    report = compare_outputs(out)
    # Regenerate the two revised manuscript figures into the independent
    # rerun directory using the revision scripts (not the historical ones).
    revision_dest = out / "code"
    revision_dest.mkdir(exist_ok=True)
    for script in (ROOT / "revision_tools").glob("*.py"):
        shutil.copy2(script, revision_dest / script.name)
    for name in ("make_m13_figure.py", "make_scaling_figure.py"):
        subprocess.run([sys.executable, str(revision_dest / name)], check=True)
    manifest = {"reader":reader,"fits_sha256":SHA,"python":platform.python_version(),
        "numpy":np.__version__,"scipy":scipy.__version__,"pandas":pd.__version__,
        "matplotlib":matplotlib.__version__,"seed":20260625,"residual_bootstrap_seed":20260626,
        "ellipse_minor_semiaxis":0.55,"validation":report}
    (out / "verification.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))

if __name__ == "__main__":
    main()
