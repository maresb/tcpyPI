"""Replica of the pi() iteration around whichever tcpyPI.pi.cape is importable.

pi() is identical in v1.5.0 and in the max-work, first-layer and log-pressure
branches (only cape() differs), so the same loop is valid for all of them. It
returns what pi() does not: the iteration count, the converged pressure at the
radius of maximum winds, the three CAPEs, and the boundary-layer parcel's LNB,
its temperature and its lifting condensation level.

Usage:
    TCPYPI_SRC=<tree>/src python run_era5_diag.py <profiles_converted.npz> <run_era5.py output> <out.npz>
The replica is checked against the kernel's own VMAX, PMIN, IFL, TO and OTL.

Output D[n, 2, 13] for outflow_source = cape_star, cape_env:
    VMAX, PMIN, IFL, TO, OTL, iterations, PP of the last iteration, CAPEA,
    CAPEM, CAPEMS, and the boundary-layer parcel's LNB, its temperature and
    its lifting condensation level.
"""
import os
import sys

if os.environ.get("TCPYPI_SRC"):
    sys.path.insert(0, os.environ["TCPYPI_SRC"])

import numpy as np
from numba import njit, prange
import tcpyPI
from tcpyPI import constants, utilities
from tcpyPI.pi import cape


@njit
def pi_diag(SSTC, MSL, P, TC, R, outflow_env, out):
    CKCD = 0.9; V_reduc = 0.8; ptop = 50; miss_handle = 1; ascent_flag = 0
    out[:] = np.nan
    SSTK = utilities.T_Ctok(SSTC)
    T = utilities.T_Ctok(TC)
    R = R * 0.001
    if (SSTC <= 5.0 or SSTC > 100) or np.isnan(SSTC) or (np.min(T) <= 100 or np.max(TC) > 100):
        out[2] = 0
        return
    R[np.isnan(R)] = 0.0
    ES0 = utilities.es_cc(SSTC)
    NK = 0
    CAPEA, _, _, IFLAG = cape(T[NK], R[NK], P[NK], T, R, P, ascent_flag, ptop, miss_handle)
    NP = 0
    PM = 970.0
    PMOLD = PM
    PNEW = 0.0
    IFL = 1
    TO_ENV = np.nan; OTL_ENV = np.nan
    T_NO_LNB = T[np.where(~np.isnan(T))[0][0]]
    ENV_NO_LNB = False; STAR_NO_LNB = False
    CAPEM = 0.0; CAPEMS = 0.0; RAT = 1.0; TVAV = 300.0; TO = np.nan; OTL = np.nan; PP = PM; RPM = 0.0
    while np.abs(PNEW - PMOLD) > 0.5:
        TP = T[NK]
        PP = min([PM, 1000.0])
        RPM = constants.EPS * R[NK] * MSL / (PP * (constants.EPS + R[NK]) - R[NK] * MSL)
        CAPEM, TOB_ENV, LNB_ENV, IFLAG = cape(TP, RPM, PP, T, R, P, ascent_flag, ptop, miss_handle)
        ENV_NO_LNB = (IFLAG == 4)
        if (IFLAG != 1) and (IFLAG != 4) and (IFLAG != 5):
            IFL = int(IFLAG)
        TO_ENV = TOB_ENV; OTL_ENV = LNB_ENV
        RP = utilities.rv(ES0, PP)
        CAPEMS, TOMS, LNBS, IFLAG = cape(SSTK, RP, PP, T, R, P, ascent_flag, ptop, miss_handle)
        STAR_NO_LNB = (IFLAG == 4)
        if (IFLAG != 1) and (IFLAG != 4) and (IFLAG != 5):
            IFL = int(IFLAG)
        TO = TOMS; OTL = LNBS; NO_LNB = STAR_NO_LNB
        if outflow_env:
            TO = TO_ENV; OTL = OTL_ENV; NO_LNB = ENV_NO_LNB
        if NO_LNB:
            RAT = SSTK / T_NO_LNB
        else:
            RAT = SSTK / TO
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
        if (NP > 200) or (PM < 400):
            out[2] = 2
            out[5] = NP
            return
    CATFAC = 0.5 * (1. + 1 / constants.b)
    CAT = (CAPEM - CAPEA) + CKCD * RAT * CATFAC * (CAPEMS - CAPEM)
    CAT = max([CAT, 0.0])
    PMIN = MSL * np.exp(-CAT / (constants.RD * TVAV))
    FAC = max([0.0, (CAPEMS - CAPEM)])
    VMAX = V_reduc * np.sqrt(CKCD * RAT * FAC)
    if outflow_env and ENV_NO_LNB and (CAPEMS != 0):
        VMAX = np.nan; PMIN = np.nan
        if IFL == 1:
            IFL = 4
    # lifting condensation level of the boundary-layer parcel at its final pressure
    RH = min([utilities.ev(RPM, PP) / utilities.es_cc(utilities.T_ktoC(T[NK])), 1.0])
    out[0] = VMAX; out[1] = PMIN; out[2] = IFL; out[3] = TO; out[4] = OTL
    out[5] = NP; out[6] = PP; out[7] = CAPEA; out[8] = CAPEM; out[9] = CAPEMS
    out[10] = OTL_ENV; out[11] = TO_ENV; out[12] = utilities.e_pLCL(T[NK], RH, PP)


@njit(parallel=True)
def run(SST, MSL, P, TCs, Rs, OUT):
    for i in prange(TCs.shape[0]):
        for s in range(2):
            pi_diag(SST[i], MSL[i], P, TCs[i], Rs[i], s == 1, OUT[i, s])


d = np.load(sys.argv[1])
n = d["TC"].shape[0]
OUT = np.full((n, 2, 13), np.nan)
run(d["sst_C"], d["sp_hPa"], d["P"].astype(np.float64), np.ascontiguousarray(d["TC"]), np.ascontiguousarray(d["R"]), OUT)
ref = np.load(sys.argv[2])["PI"]
ok = True
for s in range(2):
    for k, name in ((0, "VMAX"), (1, "PMIN"), (2, "IFL"), (3, "TO"), (4, "OTL")):
        a, b = OUT[:, s, k], ref[:, s, k]
        if k == 2:
            b = np.where(b == 5, 1, b)   # the replica does not raise the profile-top flag
        same = np.array_equal(a, b, equal_nan=True)
        ok &= same
        if not same:
            print(f"  MISMATCH {('cape_star','cape_env')[s]} {name}: {int((~((a==b)|(np.isnan(a)&np.isnan(b)))).sum())} columns")
print(f"{tcpyPI.__file__}: replica identical to the kernel on all columns: {ok}")
np.savez_compressed(sys.argv[3], D=OUT)
