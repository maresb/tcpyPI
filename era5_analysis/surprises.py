"""Which of the July 2026 flipbook surprises survive JMIN-aware parcels?

Reads the outputs of compare/pi_replica.py (three code versions) and
scan_jmin.py from $ERA5_SCRATCH and prints the numbers quoted in README.md.

    replica_top.npz   tcpyPI v1.5.0                      ("top")
    replica_pr1.npz   v1.5.0 + maximum-work CAPE
    replica_max.npz   + first-layer trapezoid            ("max")
    topology_jmin.npz JMIN-aware topology of parcels A, B, C

"TC" is the TC-relevant subset: SST >= 26 C and surface pressure >= 1000 hPa.
"""
import os
from pathlib import Path

import numpy as np

SCRATCH = os.environ.get("ERA5_SCRATCH", str(Path(__file__).resolve().parent / "work"))
d = np.load(f"{SCRATCH}/profiles_converted.npz")
sst, sp, P = d["sst_C"], d["sp_hPa"], d["P"].astype(float)
topo = np.load(f"{SCRATCH}/topology_jmin.npz")
rep = {k: np.load(f"{SCRATCH}/replica_{k}.npz") for k in ("top", "pr1", "max")}
tc = (sst >= 26) & (sp >= 1000)


def pct(mask, base):
    return 100.0 * mask.sum() / max(1, base.sum())


def both_regimes(ok):
    return (("all", ok), ("TC ", ok & tc))


print("=" * 100)
print("(a) Buoyancy at the parcel's own pressure, and the first zero crossing above it")
for name in "BC":
    t = topo[name]
    ok = ~np.isnan(t[:, 0])
    for rname, m in both_regimes(ok):
        b = t[m, 9]
        print(f"  parcel {name} {rname} n={m.sum():6d}: buoyant at PP {np.mean(b > 0)*100:6.2f}%  not buoyant {np.mean(b <= 0)*100:5.2f}%"
              f"  | buoyancy at PP (K) p5/50/95 {np.percentile(b, 5):.2f}/{np.percentile(b, 50):.2f}/{np.percentile(b, 95):.2f}")
t = topo["A"]
ok = ~np.isnan(t[:, 0])
for rname, m in both_regimes(ok):
    print(f"  parcel A {rname} n={m.sum():6d}: leading region negative {np.mean(t[m, 0] < 0)*100:6.2f}%  positive {np.mean(t[m, 0] > 0)*100:6.2f}%")

print("\n  Where the buoyancy that the parcel starts with ends (first zero crossing above a buoyant parcel):")
for name in "BC":
    t = topo[name]
    ok = ~np.isnan(t[:, 0])
    jmin = np.where(ok, t[:, 10], 0).astype(int)
    pj = P[jmin]
    pj1 = P[np.minimum(jmin + 1, len(P) - 1)]
    pp = topo["PP"]
    pc = t[:, 11]
    buoyant = ok & (t[:, 9] > 0)
    launch = buoyant & (pc >= pj)                 # between the parcel and JMIN
    first = buoyant & (pc < pj) & (pc >= pj1)     # between JMIN and the next level
    lnb = t[:, 6]
    lnb_launch = ok & (lnb >= pj)
    lnb_first = ok & (lnb < pj) & (lnb >= pj1)
    nowork = ok & np.isnan(lnb)
    for rname, m in both_regimes(ok):
        depth = (pp - pc)[m & buoyant & ~np.isnan(pc)]
        print(f"  parcel {name} {rname}: first crossing inside the launch layer {pct(launch & m, m):5.2f}%, inside the first full layer {pct(first & m, m):5.2f}%"
              f"  | max-work LNB inside the launch layer {pct(lnb_launch & m, m):5.2f}%, first full layer {pct(lnb_first & m, m):5.2f}%, no positive work {pct(nowork & m, m):5.2f}%"
              f"  | depth of the first buoyant region (hPa) p5/50/95 {np.percentile(depth, 5):.1f}/{np.percentile(depth, 50):.1f}/{np.percentile(depth, 95):.1f}")

print("\n  Topology frequencies (JMIN-aware, sounding retained to 30 hPa):")


def topo_str(fs, n):
    if fs == 0:
        return "0"
    pair = "+-" if fs > 0 else "-+"
    return (pair * ((int(n) + 1) // 2))[: int(n)]


for name in "ABC":
    t = topo[name]
    ok = ~np.isnan(t[:, 0])
    for rname, m in both_regimes(ok):
        keys = t[m, 0] * t[m, 1]  # sign = first sign, magnitude = number of regions
        u, c = np.unique(keys, return_counts=True)
        order = np.argsort(-c)[:6]
        s = ", ".join(f"{topo_str(np.sign(u[o]), abs(u[o]))} {100*c[o]/m.sum():.1f}%" for o in order)
        print(f"  parcel {name} {rname}: {s}  | buoyant at the 30 hPa top: {np.mean(t[m, 12] > 0)*100:.3f}%")

print("\n" + "=" * 100)
print("(b) Net area between the lowest and the highest candidate LNB (parcels with two or more candidates)")
for name in "ABC":
    t = topo[name]
    ok = ~np.isnan(t[:, 0])
    multi = ok & (t[:, 2] >= 2)
    net = t[:, 4] - t[:, 3]
    for rname, m in both_regimes(ok):
        mm = multi & m
        x = net[mm]
        if mm.sum() == 0:
            continue
        low_wins = (t[mm, 13] == 0)
        print(f"  parcel {name} {rname}: two or more candidates {pct(mm, m):5.2f}% of parcels (n={mm.sum()}) | net area above the lowest candidate: negative {np.mean(x < 0)*100:5.1f}%"
              f"  positive {np.mean(x > 0)*100:5.1f}%  | median when negative {np.median(x[x < 0]) if (x < 0).any() else 0:8.1f} J/kg, when positive {np.median(x[x > 0]) if (x > 0).any() else 0:8.1f} J/kg"
              f"  | lowest candidate has the maximum work {np.mean(low_wins)*100:5.1f}%")

print("\n" + "=" * 100)
print("(c) Effect on PI (real kernels, default cape_star), by which parcel changed")
THRESH_LNB = 10.0   # hPa: a different candidate was selected
THRESH_CAPEA = 1.0  # J/kg


def moved(a, b):
    """LNB differs by more than THRESH_LNB, or is missing in exactly one."""
    return (np.abs(a - b) > THRESH_LNB) | (np.isnan(a) != np.isnan(b))


for src, dst, label in (("top", "pr1", "v1.5.0 -> maximum work only"), ("top", "max", "v1.5.0 -> maximum work + first layer")):
    A, B = rep[src], rep[dst]
    ok = (A["PI"][:, 0, 2] == 1) & (B["PI"][:, 0, 2] == 1)
    dv = B["PI"][:, 0, 0] - A["PI"][:, 0, 0]
    dp = B["PI"][:, 0, 1] - A["PI"][:, 0, 1]
    mC = moved(A["CONV"][:, 2, 2], B["CONV"][:, 2, 2])
    mB = moved(A["CONV"][:, 1, 2], B["CONV"][:, 1, 2])
    mA = np.abs(B["CONV"][:, 0, 0] - A["CONV"][:, 0, 0]) > THRESH_CAPEA
    print(f"\n  {label}")
    for rname, m in (("all", ok), ("TC ", ok & tc), ("20<=SST<26", ok & (sst >= 20) & (sst < 26)), ("SST<20", ok & (sst < 20))):
        print(f"   {rname} n={m.sum()}: dVMAX mean {dv[m].mean():+.3f}, up >1 m/s {np.mean(dv[m] > 1)*100:5.2f}%, down >1 m/s {np.mean(dv[m] < -1)*100:5.2f}%, range [{dv[m].min():+.2f}, {dv[m].max():+.2f}]"
              f" | dPMIN up >1 hPa {np.mean(dp[m] > 1)*100:5.2f}%, down >1 hPa {np.mean(dp[m] < -1)*100:5.2f}%, range [{dp[m].min():+.2f}, {dp[m].max():+.2f}]")
        cats = (("C (saturated) LNB moved", mC), ("B (boundary layer) LNB moved, C not", mB & ~mC),
                ("only A (environmental CAPE) changed", mA & ~mB & ~mC), ("no parcel changed candidate", ~mA & ~mB & ~mC))
        for cname, cm in cats:
            mm = m & cm
            if mm.sum() == 0:
                print(f"      {cname:38s} 0")
                continue
            x, y = dv[mm], dp[mm]
            print(f"      {cname:38s} {pct(mm, m):6.2f}% (n={mm.sum():6d}) dVMAX: up >1 {int((x > 1).sum()):5d}, down >1 {int((x < -1).sum()):5d}, range [{x.min():+6.2f}, {x.max():+6.2f}]"
                  f" | dPMIN range [{y.min():+6.2f}, {y.max():+6.2f}]")

print("\n  Non-convergent columns (IFL=2), cape_star / cape_env:")
for k in ("top", "pr1", "max"):
    PI = rep[k]["PI"]
    print(f"   {k:3s}: {int((PI[:, 0, 2] == 2).sum())} / {int((PI[:, 1, 2] == 2).sum())};  cape_env IFL=4: {int((PI[:, 1, 2] == 4).sum())}")
