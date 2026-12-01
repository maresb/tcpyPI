"""Replicate the pi() iteration around the real cape() to expose its internals.

pi() returns only (VMAX, PMIN, IFL, TO, OTL). The diagnostics need the parcel
pressure of the last iteration and the three CAPEs with their levels of
neutral buoyancy. This script copies the body of tcpyPI.pi._pi_numba (which is
identical in v1.5.0 and in the maximum-work and first-layer branches), calls
whichever tcpyPI.pi.cape is importable, and returns those internals.

The copy is trusted only after it reproduces _pi_numba exactly: every output
of every column must be equal (NaN matching NaN), for both outflow sources.
The script aborts otherwise.

Usage:
    TCPYPI_SRC=<tcpyPI source tree>/src python pi_replica.py <profiles_converted.npz> <out.npz> [<pp_ref.npz>]

Outputs (n = number of columns; missing where pi() returns IFL=0):
    PI[n, 2, 5]    (VMAX, PMIN, IFL, TO, OTL) for cape_star, cape_env
    PP[n]          parcel pressure of the last iteration, min(PM, 1000), cape_star
    NIT[n]         number of iterations, cape_star
    CONV[n, 3, 4]  (CAPED, TOB, LNB, IFLAG) at convergence for the environmental
                   parcel (A), the boundary-layer parcel (B) and the saturated
                   parcel (C), with tcpyPI's own ptop=50, cape_star
    REF[n, 3, 4]   the same three parcels with B and C at a reference pressure
                   PP_REF and the sounding retained up to 30 hPa (ptop=20).
                   Parcel A is evaluated for every column.
                   PP_REF is this run's PP, or the PP stored in <pp_ref.npz>
                   so that two code versions are compared on identical parcels.
"""
import os
import sys
import time

if os.environ.get("TCPYPI_SRC"):
    sys.path.insert(0, os.environ["TCPYPI_SRC"])

import numpy as np
from numba import njit, prange

import tcpyPI
from tcpyPI import constants, utilities
from tcpyPI.pi import _pi_numba, cape

PTOP_DISPLAY = 20.0  # retains every level up to 30 hPa


@njit()
def pi_replica(SSTC, MSL, P, TC, R, CKCD, ascent_flag, diss_flag, V_reduc, ptop, miss_handle,
               outflow_source_flag, diag):
    """Body of tcpyPI.pi._pi_numba, statement for statement, plus diagnostics.

    diag[0] = PP of the last iteration, diag[1] = iterations,
    diag[2:6], diag[6:10], diag[10:14] = (CAPED, TOB, LNB, IFLAG) of the
    environmental, boundary-layer and saturated parcels at the last iteration.
    """
    SSTK = utilities.T_Ctok(SSTC)
    T = utilities.T_Ctok(TC)
    R = R * 0.001

    if (SSTC <= 5.0 or SSTC > 100):
        return (np.nan, np.nan, 0, np.nan, np.nan)
    elif (np.isnan(SSTC) == True):
        return (np.nan, np.nan, 0, np.nan, np.nan)

    if (np.min(T) <= 100 or np.max(TC) > 100):
        return (np.nan, np.nan, 0, np.nan, np.nan)

    R[np.isnan(R)] = 0.

    ES0 = utilities.es_cc(SSTC)
    NK = 0

    TP = T[NK]
    RP = R[NK]
    PP = P[NK]
    result = cape(TP, RP, PP, T, R, P, ascent_flag, ptop, miss_handle)
    CAPEA = result[0]
    IFLAG = result[3]
    diag[2] = result[0]
    diag[3] = result[1]
    diag[4] = result[2]
    diag[5] = result[3]
    if (IFLAG != 1) and (IFLAG != 4):
        IFL = int(IFLAG)

    NP = 0
    PM = 970.0
    PMOLD = PM
    PNEW = 0.0
    IFL = int(1)

    TO_ENV = np.nan
    OTL_ENV = np.nan
    T_NO_LNB = T[np.where(~np.isnan(T))[0][0]]
    ENV_NO_LNB = False
    STAR_NO_LNB = False

    while (np.abs(PNEW - PMOLD) > 0.5):
        TP = T[NK]
        PP = min([PM, 1000.0])
        RP = constants.EPS * R[NK] * MSL / (PP * (constants.EPS + R[NK]) - R[NK] * MSL)
        CAPEM, TOB_ENV, LNB_ENV, IFLAG = cape(TP, RP, PP, T, R, P, ascent_flag, ptop, miss_handle)
        diag[0] = PP
        diag[6] = CAPEM
        diag[7] = TOB_ENV
        diag[8] = LNB_ENV
        diag[9] = IFLAG
        ENV_NO_LNB = (IFLAG == 4)
        if (IFLAG != 1) and (IFLAG != 4):
            IFL = int(IFLAG)
        TO_ENV = TOB_ENV
        OTL_ENV = LNB_ENV

        TP = SSTK
        PP = min([PM, 1000.0])
        RP = utilities.rv(ES0, PP)
        result = cape(TP, RP, PP, T, R, P, ascent_flag, ptop, miss_handle)
        CAPEMS, TOMS, LNBS, IFLAG = result
        diag[10] = CAPEMS
        diag[11] = TOMS
        diag[12] = LNBS
        diag[13] = IFLAG
        STAR_NO_LNB = (IFLAG == 4)
        if (IFLAG != 1) and (IFLAG != 4):
            IFL = int(IFLAG)
        TO = TOMS
        OTL = LNBS
        NO_LNB = STAR_NO_LNB
        if outflow_source_flag == 1:
            TO = TO_ENV
            OTL = OTL_ENV
            NO_LNB = ENV_NO_LNB
        if NO_LNB:
            RAT = SSTK / T_NO_LNB
        else:
            RAT = SSTK / TO
        if (diss_flag == 0):
            RAT = 1.0

        RS0 = RP
        TV0 = utilities.Trho(T[NK], R[NK], R[NK])
        TVSST = utilities.Trho(SSTK, RS0, RS0)
        TVAV = 0.5 * (TV0 + TVSST)
        CAT = (CAPEM - CAPEA) + 0.5 * CKCD * RAT * (CAPEMS - CAPEM)
        CAT = max([CAT, 0.0])
        PNEW = MSL * np.exp(-CAT / (constants.RD * TVAV))

        PMOLD = PM
        PM = PNEW

        NP += 1
        diag[1] = NP
        if (NP > 200) or (PM < 400):
            return (np.nan, np.nan, 2, np.nan, np.nan)

    CATFAC = 0.5 * (1. + 1 / constants.b)
    CAT = (CAPEM - CAPEA) + CKCD * RAT * CATFAC * (CAPEMS - CAPEM)
    CAT = max([CAT, 0.0])
    PMIN = MSL * np.exp(-CAT / (constants.RD * TVAV))
    FAC = max([0.0, (CAPEMS - CAPEM)])
    VMAX = V_reduc * np.sqrt(CKCD * RAT * FAC)

    if (outflow_source_flag == 1) and ENV_NO_LNB:
        if (diss_flag != 0) and (CAPEMS != 0):
            VMAX = np.nan
            PMIN = np.nan
            if (IFL == 1):
                IFL = 4

    return (VMAX, PMIN, IFL, TO, OTL)


@njit(parallel=True)
def run(SST, MSL, P, TCs, Rs, PI, KERNEL, PP, NIT, CONV):
    n = TCs.shape[0]
    for i in prange(n):
        for s in range(2):
            diag = np.full(14, np.nan)
            v, p, f, t, o = pi_replica(SST[i], MSL[i], P, TCs[i], Rs[i], 0.9, 0, 1, 0.8, 50, 1, s, diag)
            PI[i, s, 0] = v
            PI[i, s, 1] = p
            PI[i, s, 2] = f
            PI[i, s, 3] = t
            PI[i, s, 4] = o
            v, p, f, t, o = _pi_numba(SST[i], MSL[i], P, TCs[i], Rs[i], 0.9, 0, 1, 0.8, 50, 1, s)
            KERNEL[i, s, 0] = v
            KERNEL[i, s, 1] = p
            KERNEL[i, s, 2] = f
            KERNEL[i, s, 3] = t
            KERNEL[i, s, 4] = o
            if s == 0:
                PP[i] = diag[0]
                NIT[i] = diag[1]
                for k in range(3):
                    for m in range(4):
                        CONV[i, k, m] = diag[2 + 4 * k + m]


@njit(parallel=True)
def reference_parcels(SST, MSL, P, TCs, Rs, PPREF, ptop, REF):
    n = TCs.shape[0]
    for i in prange(n):
        T = utilities.T_Ctok(TCs[i])
        R = Rs[i] * 0.001
        c, t, l, f = cape(T[0], R[0], P[0], T, R, P, 0, ptop, 1)
        REF[i, 0, 0] = c
        REF[i, 0, 1] = t
        REF[i, 0, 2] = l
        REF[i, 0, 3] = f
        if np.isnan(SST[i]) or np.isnan(PPREF[i]):
            continue
        PP = PPREF[i]
        RP = constants.EPS * R[0] * MSL[i] / (PP * (constants.EPS + R[0]) - R[0] * MSL[i])
        c, t, l, f = cape(T[0], RP, PP, T, R, P, 0, ptop, 1)
        REF[i, 1, 0] = c
        REF[i, 1, 1] = t
        REF[i, 1, 2] = l
        REF[i, 1, 3] = f
        c, t, l, f = cape(utilities.T_Ctok(SST[i]), utilities.rv(utilities.es_cc(SST[i]), PP), PP, T, R, P, 0, ptop, 1)
        REF[i, 2, 0] = c
        REF[i, 2, 1] = t
        REF[i, 2, 2] = l
        REF[i, 2, 3] = f


def main():
    src, out = sys.argv[1], sys.argv[2]
    d = np.load(src)
    P = d["P"].astype(np.float64)
    TCs = np.ascontiguousarray(d["TC"])
    Rs = np.ascontiguousarray(d["R"])
    SST = d["sst_C"]
    MSL = d["sp_hPa"]
    n = TCs.shape[0]
    PI = np.full((n, 2, 5), np.nan)
    KERNEL = np.full((n, 2, 5), np.nan)
    PP = np.full(n, np.nan)
    NIT = np.full(n, np.nan)
    CONV = np.full((n, 3, 4), np.nan)
    t0 = time.time()
    run(SST, MSL, P, TCs, Rs, PI, KERNEL, PP, NIT, CONV)
    print(f"tcpyPI from {tcpyPI.__file__}; {n} columns in {time.time() - t0:.1f}s", flush=True)

    same = (PI == KERNEL) | (np.isnan(PI) & np.isnan(KERNEL))
    if not same.all():
        bad = np.argwhere(~same)
        raise SystemExit(f"replica differs from _pi_numba in {len(bad)} values, e.g. {bad[:5].tolist()}")
    print("replica reproduces _pi_numba exactly on every column, both outflow sources")
    # a non-converged or SST<=5 column has no meaningful last parcel
    PP[PI[:, 0, 2] != 1] = np.nan

    PPREF = PP
    if len(sys.argv) > 3:
        PPREF = np.load(sys.argv[3])["PP"]
        print("reference parcel pressure taken from", sys.argv[3])
    REF = np.full((n, 3, 4), np.nan)
    reference_parcels(SST, MSL, P, TCs, Rs, PPREF, PTOP_DISPLAY, REF)
    np.savez_compressed(out, PI=PI, PP=PP, NIT=NIT, CONV=CONV, REF=REF, PPREF=PPREF)
    f = PI[:, 0, 2]
    print("IFL counts (cape_star):", {int(k): int((f == k).sum()) for k in np.unique(f)})
    print("entropy-solver failures among reference parcels:", int((REF[..., 3] == 2).sum()))


if __name__ == "__main__":
    main()
