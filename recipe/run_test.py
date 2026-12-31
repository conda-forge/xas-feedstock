"""Import every xas module and exercise the main calculations.

All checks run even if some fail, so that one CI run reports every
incompatibility with current dependencies.
"""

import importlib
import os
import sys
import tempfile
import traceback

import numpy as np
import pandas as pd

MODULES = [
    "xas",
    "xas.bin",
    "xas.file_io",
    "xas.interpolate",
    "xas.math",
    "xas.pid",
    "xas.process",
    "xas.trajectory",
    "xas.xas_logger",
    "xas.xray",
]


def check_trajectory(trajectory_type):
    from xas.trajectory import trajectory

    traj = trajectory(hhm=None)
    traj.define(trajectory_type=trajectory_type)
    assert len(traj.time) == len(traj.energy)
    assert np.all(np.isfinite(traj.energy))
    traj.interpolate()
    assert len(traj.energy_grid) == len(traj.time_grid)


def make_scan():
    energy = np.linspace(11364.0, 12564.0, 2000)
    return pd.DataFrame(
        {"timestamp": np.arange(2000.0), "i0": np.ones(2000), "energy": energy}
    )


def check_interpolate():
    from xas.interpolate import interpolate

    t = np.arange(100.0)
    result = interpolate(
        {
            "i0": pd.DataFrame({"timestamp": t, "adc": np.ones(100)}),
            "energy": pd.DataFrame({"timestamp": t, "encoder": 11000.0 + t}),
        }
    )
    assert list(result.columns) == ["timestamp", "i0", "energy"]
    assert np.allclose(result["energy"], 11000.0 + t)


def check_bin():
    from xas.bin import bin as xas_bin

    result = xas_bin(make_scan(), e0=11564)
    assert "timestamp" not in result.columns
    assert {"i0", "energy"} <= set(result.columns)
    assert len(result) > 0


def check_file_round_trip():
    from xas import file_io

    # The loader sorts by the second column.
    scan = make_scan()[["timestamp", "energy", "i0"]]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "scan.txt")
        file_io.save_interpolated_df_as_file(path, scan, "# ")
        loaded, _ = file_io.load_interpolated_df_from_file(path)
    assert list(loaded.columns) == list(scan.columns)
    assert np.allclose(loaded["energy"], scan["energy"])


CHECKS = [(f"import {m}", importlib.import_module, (m,)) for m in MODULES]
CHECKS += [
    (f"trajectory: {t}", check_trajectory, (t,))
    for t in ("Step", "Sine", "Double Sine", "Double Sine/Constant Edge")
]
CHECKS += [
    ("interpolate a scan", check_interpolate, ()),
    ("bin a scan", check_bin, ()),
    ("save and load a scan", check_file_round_trip, ()),
]

failures = []
for name, func, args in CHECKS:
    try:
        func(*args)
    except Exception as exc:
        traceback.print_exc(file=sys.stdout)
        failures.append(f"{name}: {type(exc).__name__}: {exc}")
        print(f"FAILED  {name}", flush=True)
    else:
        print(f"PASSED  {name}", flush=True)

print(f"\n{len(CHECKS) - len(failures)} passed, {len(failures)} failed")
for failure in failures:
    print(f"  {failure}")
sys.exit(bool(failures))
