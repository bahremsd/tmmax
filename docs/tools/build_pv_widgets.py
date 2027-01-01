"""Compute the sweeps of the pages in ``docs/source/pv`` and write one self-contained HTML file for each.

    python docs/tools/build_pv_widgets.py            # write the files
    python docs/tools/build_pv_widgets.py --check    # compare the stored numbers with a new calculation

The pages contain data and a little JavaScript, no library and no network access. Numbers have three decimals, so small changes of JAX do not change the files.
"""

import argparse
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "source" / "_static" / "pv_widgets"
TOLERANCE = 2e-3


def sweeps():
    import jax

    jax.config.update("jax_enable_x64", True)
    import numpy as np

    import tmmax
    from tmmax import fields, pv
    from tmmax.materials import constant

    wl = np.arange(300, 821, 5) * 1e-9
    names = [
        "Air",
        "SodaLime_Rubin1985_clear",
        "ITO_Moerland2016",
        "TiO2_ALD_Siefke2016",
        "MAPbI3_Phillips2015",
        constant(1.65),
        "Ag_Jiang2016",
        "Air",
    ]
    d = np.array([1e-3, 110e-9, 30e-9, 350e-9, 120e-9, 120e-9])
    cell = lambda d: tmmax.make_stack(names, d, incoherent=[True, *[False] * 5])
    wafer = lambda t: tmmax.make_stack(["Air", "Si3N4_Luke2015", "Si_Green2008", "Al_McPeak2015"], [t, 180e-6], incoherent=[False, True])
    about = {"tmmax": tmmax.__version__, "spectrum": "AM1.5G, every absorbed photon gives one electron"}

    def one(stack, active, angle=0.0, pol="u", wavelengths=wl):
        A = fields.layer_absorption(stack, wavelengths, [angle], polarization=pol)
        good = np.asarray(A.A[0, :, active])
        rows = [A.T[0], A.A[0].sum(-1) - good, good, A.R[0]]
        return [np.round(np.asarray(r), 3).tolist() for r in rows], round(
            float(pv.to_mA_per_cm2(pv.short_circuit_current(A, wavelengths, active_layers=active))[0]), 2
        )

    series = [
        {"id": "T", "label": "transmitted"},
        {"id": "parasitic", "label": "lost in other layers"},
        {"id": "absorber", "label": "absorbed in the cell"},
        {"id": "R", "label": "reflected"},
    ]

    def sheet(title, label, unit, xs, start, results, stack, wavelengths=wl, behind="transmitted"):
        data, jsc = zip(*results)
        return title, {
            "meta": {**about, "stack": stack},
            "x_label": label,
            "x_unit": unit,
            "x": [int(x) for x in xs],
            "start": start,
            "wavelength_nm": np.round(wavelengths * 1e9).astype(int).tolist(),
            "series": [{**x, "label": behind} if x["id"] == "T" else x for x in series],
            "data": data,
            "jsc": jsc,
            "jsc_unit": "mA/cm²",
        }

    t = np.arange(50, 801, 15)
    yield (
        "thin_absorber",
        *sheet(
            "Thickness of a perovskite absorber",
            "Absorber thickness",
            "nm",
            t,
            20,
            [one(cell(np.where(np.arange(6) == 3, x * 1e-9, d)), 3) for x in t],
            "glass | ITO | TiO2 | perovskite | hole conductor | silver",
        ),
    )
    t = np.arange(0, 201, 4)
    wide = np.arange(300, 1201, 10) * 1e-9
    yield (
        "arc_thickness",
        *sheet(
            "Anti-reflection layer on silicon",
            "Silicon nitride thickness",
            "nm",
            t,
            19,
            [one(wafer(x * 1e-9), 1, wavelengths=wide) for x in t],
            "silicon nitride | silicon 180 um | aluminium",
            wide,
            "lost in the aluminium",
        ),
    )
    a = np.arange(0, 86, 5)
    yield (
        "angle",
        *sheet(
            "Angle of the sunlight",
            "Angle",
            "deg",
            a,
            0,
            [one(cell(d), 3, np.deg2rad(x)) for x in a],
            "glass | ITO | TiO2 | perovskite | hole conductor | silver",
        ),
    )


def stored(path):
    return json.loads(re.search(r"^const D = (.*);$", path.read_text(encoding="utf-8"), re.M)[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    import numpy as np

    template, bad = (HERE / "pv_widget_template.html").read_text(encoding="utf-8"), []
    for name, title, data in sweeps():
        path = OUT / f"{name}.html"
        if args.check:
            old = stored(path)
            error = max(np.abs(np.array(old[k]) - np.array(data[k])).max() / scale for k, scale in (("data", 1.0), ("jsc", 20.0)))
            print(f"{name}: largest change {error:.1e}")
            if error > TOLERANCE:
                bad.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                template.replace("__TITLE__", title).replace("__DATA__", json.dumps(data, separators=(",", ":"), ensure_ascii=False)),
                encoding="utf-8",
                newline="\n",
            )
            print(f"{path.name}: {path.stat().st_size / 1e3:.0f} kB")
    if bad:
        sys.exit(f"run docs/tools/build_pv_widgets.py again for: {', '.join(bad)}")


if __name__ == "__main__":
    main()
