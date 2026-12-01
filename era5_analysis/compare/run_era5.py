"""Version-agnostic driver: run one tcpyPI source tree on the ERA5 sample.

Usage:
    TCPYPI_SRC=<tcpyPI source tree>/src python run_era5.py <profiles_converted.npz> <out.npz>

Without TCPYPI_SRC it runs whichever tcpyPI is importable. Every code version
is run on the same file, so the soundings are identical. For every column:

  PI[i, s, :]   = (VMAX, PMIN, IFL, TO, OTL) from tcpyPI.pi._pi_numba with the
                  default options, for outflow_source s = 0 (cape_star), 1 (cape_env)
  CAPE[i, k, :] = (CAPED, TOB, LNB, IFLAG) from tcpyPI.pi.cape for fixed parcels k:
                  0      environmental parcel at the lowest level (PP = P[0])
                  1,2,3  saturated SST parcel (CAPE*) at PP = 1000, 987.5, 962.5 hPa
                  4,5,6  boundary-layer parcel (CAPE_M) at PP = 1000, 987.5, 962.5 hPa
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

PPS = np.array([1000.0, 987.5, 962.5])


@njit(parallel=True)
def run(SST, MSL, P, TCs, Rs, PPS, PI, CAPE):
    n = TCs.shape[0]
    for i in prange(n):
        for s in range(2):
            v, p, f, t, o = _pi_numba(SST[i], MSL[i], P, TCs[i], Rs[i],
                                      0.9, 0, 1, 0.8, 50, 1, s)
            PI[i, s, 0] = v
            PI[i, s, 1] = p
            PI[i, s, 2] = f
            PI[i, s, 3] = t
            PI[i, s, 4] = o
        if np.isnan(SST[i]):
            continue
        T = utilities.T_Ctok(TCs[i])
        R = Rs[i] * 0.001
        c, t, l, f = cape(T[0], R[0], P[0], T, R, P, 0, 50, 1)
        CAPE[i, 0, 0] = c
        CAPE[i, 0, 1] = t
        CAPE[i, 0, 2] = l
        CAPE[i, 0, 3] = f
        SSTK = utilities.T_Ctok(SST[i])
        ES0 = utilities.es_cc(SST[i])
        for k in range(3):
            PP = PPS[k]
            c, t, l, f = cape(SSTK, utilities.rv(ES0, PP), PP, T, R, P, 0, 50, 1)
            CAPE[i, 1 + k, 0] = c
            CAPE[i, 1 + k, 1] = t
            CAPE[i, 1 + k, 2] = l
            CAPE[i, 1 + k, 3] = f
            RP = constants.EPS * R[0] * MSL[i] / (PP * (constants.EPS + R[0]) - R[0] * MSL[i])
            c, t, l, f = cape(T[0], RP, PP, T, R, P, 0, 50, 1)
            CAPE[i, 4 + k, 0] = c
            CAPE[i, 4 + k, 1] = t
            CAPE[i, 4 + k, 2] = l
            CAPE[i, 4 + k, 3] = f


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
    CAPE = np.full((n, 7, 4), np.nan)
    t0 = time.time()
    run(SST[:64], MSL[:64], P, TCs[:64], Rs[:64], PPS, PI[:64], CAPE[:64])
    print(f"tcpyPI from {tcpyPI.__file__}; compile+warmup {time.time()-t0:.1f}s", flush=True)
    t0 = time.time()
    run(SST, MSL, P, TCs, Rs, PPS, PI, CAPE)
    print(f"{n} columns in {time.time()-t0:.1f}s", flush=True)
    np.savez_compressed(out, PI=PI, CAPE=CAPE, PPS=PPS)
    ifl = PI[:, 0, 2]
    print("IFL counts (cape_star):", {int(k): int((ifl == k).sum()) for k in np.unique(ifl[~np.isnan(ifl)])})


if __name__ == "__main__":
    main()
