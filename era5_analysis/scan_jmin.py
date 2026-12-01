"""JMIN-aware buoyancy topology of the three PI parcels.

Parcel A is the environmental parcel of pi(): lowest-level air lifted from
P[0]. Parcels B (boundary-layer air, moistened as its pressure drops) and C
(saturated at the sea surface temperature) are launched at the parcel
pressure PP of the last pi() iteration, taken from compare/pi_replica.py run
on the maximum-work + first-layer code.

Following tcpyPI v1.5.0 (JMIN) and the first-layer change, a parcel's
buoyancy profile starts at its own pressure: the first node is the parcel at
PP against the environmental density temperature interpolated linearly in
pressure, and the following nodes are the sounding levels at or above PP.
Levels below the parcel are not used.

Topology: the string of buoyancy signs from the parcel upward ("+-", "-+-",
...). A buoyancy of exactly zero at the parcel takes the sign of the first
non-zero node (parcel A always starts at zero).

Candidate levels of neutral buoyancy are the zero crossings from positive to
negative buoyancy, and the top of the retained sounding if the parcel is
still buoyant there. The work at each candidate uses the same area formulas
as cape(), so the maximum over candidates reproduces the maximum-work CAPE
(checked against the real cape() by --validate).

Usage:
    TCPYPI_SRC=<tree>/src python scan_jmin.py [--validate]
Reads $ERA5_SCRATCH/profiles_converted.npz and $ERA5_SCRATCH/replica_max.npz,
writes $ERA5_SCRATCH/topology_jmin.npz with one (n, 14) array per parcel:
    0 first sign (+1/-1; 0 if the profile is identically zero)
    1 number of sign regions
    2 number of candidates
    3 work at the lowest candidate (J/kg)
    4 work at the highest candidate
    5 maximum work over the candidates, at least zero
    6 pressure of the maximum-work candidate (hPa; missing if no positive work)
    7 pressure of the lowest candidate
    8 pressure of the highest candidate
    9 buoyancy at the parcel pressure (K)
    10 JMIN, the index of the lowest level at or above the parcel
    11 pressure of the first zero crossing above the parcel
    12 1 if the parcel is buoyant at the top of the retained sounding
    13 index of the maximum-work candidate, counted from the lowest (-1 if none)
"""
import os as _os
import sys
from pathlib import Path as _Path

SCRATCH = _os.environ.get("ERA5_SCRATCH", str(_Path(__file__).resolve().parent / "work"))
sys.path.insert(0, _os.environ.get("TCPYPI_SRC", str(_Path(__file__).resolve().parents[1] / "src")))

import numpy as np
from numba import njit, prange

from tcpyPI import constants, utilities
from tcpyPI.pi import solve_temperature_from_entropy

PTOP = 20.0  # levels with P > PTOP are retained: the top level is 30 hPa
RD = constants.RD
EPS = constants.EPS
NCOL = 14


@njit()
def buoyancy_nodes(TP, RP, PP, T, R, P, nlvl, pn, bn):
    """Fill the node pressures pn and buoyancies bn (K) of a parcel.

    Returns (number of nodes, jmin, flag); flag 1 ok, 0 improper parcel or no
    level at or above it, 2 entropy solver did not converge. Node 0 is the
    parcel itself unless the parcel sits on a level.
    """
    if (RP < 1e-6) or (TP < 200.0):
        return 0, 0, 0
    jmin = nlvl
    for j in range(nlvl):
        if P[j] <= PP:
            jmin = j
            break
    if jmin == nlvl:
        return 0, 0, 0
    TPC = utilities.T_ktoC(TP)
    RH = min(utilities.ev(RP, PP) / utilities.es_cc(TPC), 1.0)
    S = utilities.entropy_S(TP, RP, PP)
    PLCL = utilities.e_pLCL(TP, RH, PP)
    n = 0
    if PP != P[jmin]:
        # the parcel at its own pressure against the interpolated environment
        TV_J = utilities.Trho(T[jmin], R[jmin], R[jmin])
        if jmin > 0:
            A = (PP - P[jmin]) / (P[jmin - 1] - P[jmin])
            TV_PP = TV_J + A * (utilities.Trho(T[jmin - 1], R[jmin - 1], R[jmin - 1]) - TV_J)
        else:
            TV_PP = TV_J
        pn[0] = PP
        bn[0] = utilities.Trho(TP, RP, RP) - TV_PP
        n = 1
    for j in range(jmin, nlvl):
        if P[j] >= PLCL:
            TG = TP * (P[j] / PP) ** (constants.RD / constants.CPD)
            b = utilities.Trho(TG, RP, RP) - utilities.Trho(T[j], R[j], R[j])
        else:
            TG, RG, IFLAG = solve_temperature_from_entropy(S, P[j], RP, T[j])
            if IFLAG == 2:
                return 0, jmin, 2
            b = utilities.Trho(TG, RP, RG) - utilities.Trho(T[j], R[j], R[j])
        pn[n] = P[j]
        bn[n] = b
        n += 1
    return n, jmin, 1


@njit()
def summarize(pn, bn, n, jmin, out):
    """Topology and candidate works of one node profile (see module docstring)."""
    out[10] = jmin
    out[9] = bn[0]
    k0 = 0
    while k0 < n and bn[k0] == 0.0:
        k0 += 1
    if k0 == n:
        out[0] = 0.0
        out[1] = 1.0
        out[2] = 0.0
        out[5] = 0.0
        out[13] = -1.0
        return
    prev = bn[k0] > 0.0
    out[0] = 1.0 if prev else -1.0
    nreg = 1
    first_cross = np.nan
    for k in range(k0 + 1, n):
        cur = bn[k] > 0.0
        if cur != prev:
            nreg += 1
            if np.isnan(first_cross):
                b0, b1 = bn[k - 1], bn[k]
                first_cross = (pn[k] * b0 - pn[k - 1] * b1) / (b0 - b1)
            prev = cur
    out[1] = nreg
    out[11] = first_cross
    out[12] = 1.0 if bn[n - 1] > 0.0 else 0.0

    # running work with the area formulas of cape(): a trapezoid per layer and
    # the partial area up to the zero crossing above each candidate
    W = 0.0
    ncand = 0
    best = 0.0
    pbest = np.nan
    ibest = -1
    for k in range(n):
        if k > 0:
            W += RD * (bn[k] + bn[k - 1]) * (pn[k - 1] - pn[k]) / (pn[k] + pn[k - 1])
        if bn[k] > 0.0 and (k == n - 1 or bn[k + 1] <= 0.0):
            WC = W
            PC = pn[k]
            if k < n - 1:
                PC = (pn[k + 1] * bn[k] - pn[k] * bn[k + 1]) / (bn[k] - bn[k + 1])
                WC = W + RD * bn[k] * (pn[k] - PC) / (pn[k] + PC)
            if ncand == 0:
                out[3] = WC
                out[7] = PC
            out[4] = WC
            out[8] = PC
            if WC > best:
                best = WC
                pbest = PC
                ibest = ncand
            ncand += 1
    out[2] = ncand
    out[5] = best
    out[6] = pbest
    out[13] = ibest


@njit()
def parcel_states(k, SSTC, MSL, T, R, P, PP):
    """(TP, RP, PP) of parcel k = 0 (A), 1 (B), 2 (C); T in K, R in g/g."""
    if k == 0:
        return T[0], R[0], P[0]
    if k == 1:
        return T[0], EPS * R[0] * MSL / (PP * (EPS + R[0]) - R[0] * MSL), PP
    return utilities.T_Ctok(SSTC), utilities.rv(utilities.es_cc(SSTC), PP), PP


@njit(parallel=True)
def scan(SST, MSL, P, TCs, Rs, PPs, nlvl, OUT, FLAG):
    for i in prange(TCs.shape[0]):
        T = utilities.T_Ctok(TCs[i, :nlvl])
        R = Rs[i, :nlvl] * 0.001
        pn = np.empty(nlvl + 1)
        bn = np.empty(nlvl + 1)
        for k in range(3):
            if k > 0 and np.isnan(PPs[i]):
                continue
            if np.isnan(SST[i]) and k == 2:
                continue
            TP, RP, PP = parcel_states(k, SST[i], MSL[i], T, R, P, PPs[i])
            n, jmin, flag = buoyancy_nodes(TP, RP, PP, T, R, P, nlvl, pn, bn)
            FLAG[i, k] = flag
            if flag == 1:
                summarize(pn, bn, n, jmin, OUT[i, k])


def topo_str(first_sign, n):
    """Topology string from the first sign and the number of regions."""
    if first_sign == 0:
        return "0"
    pair = "+-" if first_sign > 0 else "-+"
    return (pair * ((int(n) + 1) // 2))[: int(n)]


def load_inputs():
    d = np.load(f"{SCRATCH}/profiles_converted.npz")
    P_full = d["P"].astype(np.float64)
    nlvl = int((P_full > PTOP).sum())
    return d, P_full[:nlvl].copy(), nlvl


def main():
    d, P, nlvl = load_inputs()
    rep = np.load(f"{SCRATCH}/replica_max.npz")
    PPs = rep["PP"]
    n = d["TC"].shape[0]
    OUT = np.full((n, 3, NCOL), np.nan)
    FLAG = np.zeros((n, 3), dtype=np.int64)
    scan(d["sst_C"], d["sp_hPa"], P, np.ascontiguousarray(d["TC"]), np.ascontiguousarray(d["R"]), PPs, nlvl, OUT, FLAG)
    OUT[FLAG != 1] = np.nan
    np.savez_compressed(f"{SCRATCH}/topology_jmin.npz", A=OUT[:, 0], B=OUT[:, 1], C=OUT[:, 2], PP=PPs, FLAG=FLAG)
    for k, name in enumerate("ABC"):
        ok = FLAG[:, k] == 1
        print(f"parcel {name}: {int(ok.sum())} profiles, solver failures {int((FLAG[:, k] == 2).sum())}")

    if "--validate" in sys.argv:
        # the maximum over the candidates must be the real maximum-work cape()
        REF = rep["REF"]
        for k, name in enumerate("ABC"):
            ok = (FLAG[:, k] == 1) & ~np.isnan(REF[:, k, 3])
            e_scan, e_real = OUT[ok, k, 5], REF[ok, k, 0]
            p_scan, p_real = OUT[ok, k, 6], REF[ok, k, 2]
            rel = np.abs(e_scan - e_real) / np.maximum(1.0, np.abs(e_real))
            both = ~np.isnan(p_scan) & ~np.isnan(p_real)
            print(f"   validate {name}: n={int(ok.sum())} max rel CAPE diff {rel.max():.2e}, "
                  f"LNB missing mismatch {int((np.isnan(p_scan) != np.isnan(p_real)).sum())}, "
                  f"max |LNB diff| {np.abs(p_scan[both] - p_real[both]).max():.2e} hPa")


if __name__ == "__main__":
    main()
