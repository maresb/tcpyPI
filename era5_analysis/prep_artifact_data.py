"""Assemble the JSON payload for the Sounding Scope artifact (JMIN-aware).

Two conventions are compared on identical soundings, both from the real
tcpyPI kernels (compare/pi_replica.py):

    top   tcpyPI v1.5.0: integrate to the highest buoyant level
    max   maximum-work CAPE with the first layer integrated from the parcel's
          own buoyancy

Per-parcel CAPE and LNB are evaluated with the sounding retained up to 30 hPa
(ptop=20), on identical parcels: parcel A at the lowest level, parcels B and C
at the parcel pressure PP of the last "max" iteration. VMAX and PMIN come from
pi() with its own ptop=50, each convention at its own converged pressure.

The per-profile statistics table covers the FULL population (every column,
binary-packed little-endian, gzipped, base64) so that counts, class shares,
densities and the dVMAX scatters are exact under any filter. The flip-book
player carries curves for a stratified sample.

Reads from $ERA5_SCRATCH: profiles_converted.npz, topology_jmin.npz,
replica_top.npz, replica_max.npz. Writes artifact_data.json.
"""

import os as _os
from pathlib import Path as _Path
SCRATCH = _os.environ.get("ERA5_SCRATCH", str(_Path(__file__).resolve().parent / "work"))

import base64
import gzip
import json
import sys

import numpy as np

sys.path.insert(0, str(_Path(__file__).resolve().parent))

from scan_jmin import PTOP, buoyancy_nodes, parcel_states, topo_str
from tcpyPI import utilities

# materialize everything: NpzFile decompresses the whole array per access
_d = np.load(f"{SCRATCH}/profiles_converted.npz")
d = {k: _d[k] for k in _d.files}
_z = np.load(f"{SCRATCH}/topology_jmin.npz")
z = {k: _z[k] for k in ("A", "B", "C", "PP")}
_rt = np.load(f"{SCRATCH}/replica_top.npz")
_rm = np.load(f"{SCRATCH}/replica_max.npz")
RT = {k: _rt[k] for k in ("PI", "REF")}
RM = {k: _rm[k] for k in ("PI", "REF")}

P_full = d["P"].astype(np.float64)
nlvl = int((P_full > PTOP).sum())
P = P_full[:nlvl].copy()
N = d["TC"].shape[0]
PP = z["PP"]

# per-parcel populations: A is defined everywhere; B and C wherever the
# "max" iteration converged (SST > 5 C)
mA = np.isfinite(z["A"][:, 0])
mBC = np.isfinite(PP) & np.isfinite(z["B"][:, 0]) & np.isfinite(z["C"][:, 0])
popmask = {"A": mA, "B": mBC, "C": mBC}
pop = {p: np.where(popmask[p])[0] for p in "ABC"}
print("populations:", {p: len(pop[p]) for p in "ABC"})

t64 = d["time"].astype("datetime64[s]")
years = t64.astype("datetime64[Y]").astype(int) + 1970
doy = (t64.astype("datetime64[D]")
       - t64.astype("datetime64[Y]").astype("datetime64[D]")).astype(int) + 1
hours_all = (d["time"] // 3600) % 24
lon_all = np.where(d["lon"] > 180, d["lon"] - 360, d["lon"])

# ---- per-parcel CAPE and LNB under the two conventions (real kernels) ----
E = {}   # E[parcel] = (E_top, E_max), J/kg
L = {}   # L[parcel] = (LNB_top, LNB_max), hPa; NaN where there is no LNB
G = {}   # disagreement bitmask
for k, pname in enumerate("ABC"):
    et, em = RT["REF"][:, k, 0], RM["REF"][:, k, 0]
    lt, lm = RT["REF"][:, k, 2], RM["REF"][:, k, 2]
    E[pname] = (et, em)
    L[pname] = (lt, lm)
    jmin = np.where(popmask[pname], z[pname][:, 10], 0).astype(int)
    p_above = P[np.minimum(jmin + 1, nlvl - 1)]  # the level above JMIN
    with np.errstate(invalid="ignore"):
        # 1: top gives zero CAPE, max does not
        g = ((et == 0.0) & (em > 0.0)).astype(np.uint8)
        # 2: both positive, and a different LNB is selected
        g |= ((et > 0.0) & (em > 0.0) & (np.abs(lt - lm) > 10.0)).astype(np.uint8) << 1
        # 4: the max LNB lies in the parcel's first layer (below the level above JMIN)
        g |= (np.isfinite(lm) & (lm >= p_above)).astype(np.uint8) << 2
    g[~popmask[pname]] = 0
    G[pname] = g

# ---- PI under the two conventions, both outflow sources (real kernels) ----
V = {"top": RT["PI"][:, 0, 0], "max": RM["PI"][:, 0, 0],
     "topE": RT["PI"][:, 1, 0], "maxE": RM["PI"][:, 1, 0]}
IFL = {"top": RT["PI"][:, 0, 2], "max": RM["PI"][:, 0, 2],
       "topE": RT["PI"][:, 1, 2], "maxE": RM["PI"][:, 1, 2]}
legf = (IFL["top"] == 2) & (IFL["max"] == 1)
with np.errstate(invalid="ignore"):
    dv_all = V["max"] - V["top"]
    dv_hi = np.isfinite(dv_all) & (dv_all > 8.0)
    dv_lo = np.isfinite(dv_all) & (dv_all < -2.0)
gpi_all = np.where(legf, 1, np.where(dv_hi, 2, np.where(dv_lo, 3, 0))).astype(np.uint8)
# cape_env outflow: 1 = undefined in v1.5.0 (IFL=4), defined under max; 2 = the reverse
genv_all = np.where((IFL["topE"] == 4) & (IFL["maxE"] == 1), 1,
                    np.where((IFL["topE"] == 1) & (IFL["maxE"] == 4), 2, 0)).astype(np.uint8)
print("v1.5.0 non-convergent:", int(legf.sum()), " dv>8:", int(dv_hi.sum()), " dv<-2:", int(dv_lo.sum()),
      " cape_env newly defined:", int((genv_all == 1).sum()), " newly undefined:", int((genv_all == 2).sum()))

# ---- per-parcel class tables (top 7 topologies, then "other") ----
tables, labels, allstrs = {}, {}, {}
for pname in "ABC":
    o = z[pname]
    rows = pop[pname]
    strs = np.array([topo_str(o[i, 0], o[i, 1]) for i in rows])
    allstrs[pname] = strs
    uniq, cnt = np.unique(strs, return_counts=True)
    order = np.argsort(-cnt)
    top = [str(uniq[k]) for k in order[:7]]
    tables[pname] = {t: i for i, t in enumerate(top)}
    labels[pname] = [[str(uniq[k]), int(cnt[k]), float(round(100.0 * cnt[k] / len(rows), 2))]
                     for k in order[:7]]
    other = int(len(rows) - cnt[order[:7]].sum())
    labels[pname].append(["other", other, float(round(100.0 * other / len(rows), 2))])

clsv = {}
for pname in "ABC":
    ci = np.full(N, -1, np.int8)
    ci[pop[pname]] = np.array([tables[pname].get(s, 7) for s in allstrs[pname]], np.int8)
    clsv[pname] = ci

# ---- player pool: a uniform sample plus every class and every rare condition ----
rng = np.random.default_rng(42)
tc = (d["sst_C"] >= 26.0) & (d["sp_hPa"] >= 1000.0)
pool = set(rng.choice(pop["A"], 11000, replace=False).tolist())
pool.update(np.where(legf)[0].tolist())
for mask in (dv_hi, dv_lo, genv_all == 1, (genv_all == 1) & tc, genv_all == 2,
             ((G["B"] & 4) > 0) & tc, ((G["C"] & 2) > 0) & tc):
    rows = np.where(mask & mA)[0]
    if len(rows) > 400:
        rows = rng.choice(rows, 400, replace=False)
    pool.update(rows.tolist())
for pname in "ABC":
    for t in tables[pname]:
        rows = pop[pname][allstrs[pname] == t]
        pool.update(rng.choice(rows, min(600, len(rows)), replace=False).tolist())
pool = np.array(sorted(pool))
npool = len(pool)
print("player pool:", npool)

# ---- curves: (3, npool, nlvl) int16 in centi-K. Levels below the parcel carry
# GAP; the parcel's own node (pressure pp, buoyancy bp) is stored per row ----
GAP = -32768
SCALE = 100
curve_i2 = np.full((3, npool, nlvl), GAP, dtype="<i2")
bp = np.zeros((3, npool))
pn = np.empty(nlvl + 1)
bn = np.empty(nlvl + 1)
xvals = {p: [] for p in "ABC"}
for row, i in enumerate(pool):
    T = utilities.T_Ctok(d["TC"][i, :nlvl])
    R = d["R"][i, :nlvl] * 0.001
    for k, pname in enumerate("ABC"):
        if not popmask[pname][i]:
            continue
        TP, RP, PPk = parcel_states(k, d["sst_C"][i], d["sp_hPa"][i], T, R, P, PP[i])
        n, jmin, flag = buoyancy_nodes(TP, RP, PPk, T, R, P, nlvl, pn, bn)
        assert flag == 1
        levels = bn[n - (nlvl - jmin):n]
        assert np.abs(bn[:n]).max() < 320.0, "curve exceeds the int16 centi-K range"
        curve_i2[k, row, jmin:] = np.round(levels * SCALE).astype("<i2")
        bp[k, row] = bn[0]
        xvals[pname].append(bn[:n].copy())

# scope x-limits: lower bound = the most negative value a curve reaches BEFORE
# its last positive node (the terminal stratospheric plunge never sets the
# range), with a 10% margin; upper bound from the 99.9th percentile
xlims = {}
for pname in "ABC":
    lo = 0.0
    for c in xvals[pname]:
        posn = np.where(c > 0)[0]
        if len(posn):
            lo = min(lo, c[: posn[-1] + 1].min())
    hi = float(np.percentile(np.concatenate(xvals[pname]), 99.9))
    xlims[pname] = [round(float(lo * 1.1), 1), round(hi * 1.05 + 0.5, 1)]


def _r(x, nd=1, missing=-1):
    return [round(float(v), nd) if np.isfinite(v) else missing for v in x]


player = {
    "lat": _r(d["lat"][pool], 2), "lon": _r(lon_all[pool], 2),
    "year": [int(x) for x in years[pool]], "doy": [int(x) for x in doy[pool]],
    "hour": [int(x) for x in hours_all[pool]], "sst": _r(d["sst_C"][pool]),
    "pp": _r(PP[pool]),
    "Vtop": _r(V["top"][pool]), "Vmax": _r(V["max"][pool]),
    "VtopE": _r(V["topE"][pool]), "VmaxE": _r(V["maxE"][pool]),
    "IEtop": [int(x) for x in IFL["topE"][pool]], "IEmax": [int(x) for x in IFL["maxE"][pool]],
    "Ptop": _r(RT["PI"][pool, 0, 1]), "Pmax": _r(RM["PI"][pool, 0, 1]),
    "legfail": [int(x) for x in legf[pool]],
    "genv": [int(x) for x in genv_all[pool]],
}
for k, pname in enumerate("ABC"):
    m = popmask[pname][pool]
    o = z[pname]
    player[f"c{pname}"] = [int(x) for x in clsv[pname][pool]]
    player[f"g{pname}"] = [int(x) for x in G[pname][pool]]
    player[f"Etop{pname}"] = [int(round(v)) if ok and np.isfinite(v) else 0
                              for v, ok in zip(E[pname][0][pool], m)]
    player[f"Emax{pname}"] = [int(round(v)) if ok and np.isfinite(v) else 0
                              for v, ok in zip(E[pname][1][pool], m)]
    player[f"Ltop{pname}"] = [round(float(v), 1) if ok and np.isfinite(v) else 0
                              for v, ok in zip(L[pname][0][pool], m)]
    player[f"Lmax{pname}"] = [round(float(v), 1) if ok and np.isfinite(v) else 0
                              for v, ok in zip(L[pname][1][pool], m)]
    player[f"topo{pname}"] = [topo_str(o[i, 0], o[i, 1]) if popmask[pname][i] else "" for i in pool]
    player[f"bp{pname}"] = [round(float(v), 2) for v in bp[k]]


# ---- statistics table: FULL population, binary-packed ----
def _v10(x):
    """VMAX in deci-m/s; -10 encodes missing (decodes to -1.0)."""
    return np.where(np.isfinite(x), np.round(x * 10), -10).astype("<i2")


# int16 columns first so every offset stays 2-byte aligned
bincols = [
    ("lat", "i2", 100, np.round(d["lat"] * 100).astype("<i2")),
    ("lon", "i2", 100, np.round(lon_all * 100).astype("<i2")),
    ("doy", "i2", 1, doy.astype("<i2")),
    ("year", "i2", 1, years.astype("<i2")),
    ("Vtop", "i2", 10, _v10(V["top"])),
    ("Vmax", "i2", 10, _v10(V["max"])),
    ("VtopE", "i2", 10, _v10(V["topE"])),
    ("VmaxE", "i2", 10, _v10(V["maxE"])),
    ("hour", "u1", 1, hours_all.astype(np.uint8)),
    ("cA", "i1", 1, clsv["A"]), ("cB", "i1", 1, clsv["B"]), ("cC", "i1", 1, clsv["C"]),
    ("gA", "u1", 1, G["A"]), ("gB", "u1", 1, G["B"]), ("gC", "u1", 1, G["C"]),
    ("gpi", "u1", 1, gpi_all),
    ("genv", "u1", 1, genv_all),
]
blob = b"".join(a.tobytes() for _, _, _, a in bincols)
mapbin = {
    "n": int(N),
    "cols": [[name, dt, sc] for name, dt, sc, _ in bincols],
    "b64": base64.b64encode(gzip.compress(blob, 9)).decode(),
}
curvebin = {
    "n": int(npool), "nlvl": int(nlvl), "scale": SCALE, "gap": GAP,
    "b64": base64.b64encode(gzip.compress(curve_i2.tobytes(), 9)).decode(),
}
print(f"table blob: {len(blob)/1e6:.1f} MB raw -> {len(mapbin['b64'])/1e6:.1f} MB b64gz; "
      f"curves: {curve_i2.nbytes/1e6:.1f} MB raw -> {len(curvebin['b64'])/1e6:.1f} MB b64gz")

payload = {
    "P": [float(x) for x in P],
    "player": player,
    "mapbin": mapbin,
    "curvebin": curvebin,
    "classes": labels,
    "xlims": xlims,
    "years": [int(years[pop["A"]].min()), int(years[pop["A"]].max())],
    "npop": {p: int(len(pop[p])) for p in "ABC"},
}
js = json.dumps(payload, separators=(",", ":"))
open(f"{SCRATCH}/artifact_data.json", "w").write(js)
print(f"payload: {len(js)/1e6:.2f} MB; years {payload['years']}; xlims {xlims}")
for pname in "ABC":
    print(pname, labels[pname][:5])
    g = G[pname][popmask[pname]]
    print(f"   top=0<max {np.mean((g & 1) > 0)*100:.2f}%  different LNB {np.mean((g & 2) > 0)*100:.2f}%  "
          f"max LNB in first layer {np.mean((g & 4) > 0)*100:.2f}%")
