"""Write the per-sample spectral coefficients (random Fourier features) of the three property fields
into a finished D2 HDF5 file (spec 5.6, R4-6d; Amendment B, B6). Run only after generation has
finished (HDF5 files must not be opened while the generator writes them).

/spectral/{support,sigma,lam}/{omega (N, K, dim) [rad/m], a (N, K), b (N, K)}; the field is
f(r) = K^-1/2 sum_k [a_k cos(omega_k . r) + b_k sin(omega_k . r)], then the log-normal map and clipping
with the stored scalars (hero_no.d2.sampling). Coefficients come from draw_sample(seed, ranges)
with the stored accepted seed, which reproduces each sample exactly."""
import sys
from pathlib import Path

import h5py
import numpy as np

from hero_no.d2.sampling import ID_RANGES, OOD_RANGES, draw_sample

FIELDS = {"support": "f_support", "sigma": "f_sigma", "lam": "f_lam"}


def write_spectral(path) -> int:
    with h5py.File(path, "r+") as f:
        name = f.attrs["name"]
        ranges = ID_RANGES if name == "id" else OOD_RANGES[name]
        rows = np.flatnonzero(f["done"][:])
        seeds = f["scalars/seed"][:]
        N = f["done"].shape[0]
        for i in rows:
            sp = draw_sample(int(seeds[i]), ranges)
            for key, attr in FIELDS.items():
                fld = getattr(sp, attr)
                for c in ("omega", "a", "b"):
                    arr = getattr(fld, c)
                    ds = f"spectral/{key}/{c}"
                    if ds not in f:
                        f.create_dataset(ds, (N,) + arr.shape, "f8", fillvalue=np.nan)
                    f[ds][i] = arr
        f["spectral"].attrs["formula"] = "K^-1/2 sum_k [a_k cos(omega_k.r) + b_k sin(omega_k.r)]"
        return int(rows.size)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, write_spectral(Path(p)), "samples")
