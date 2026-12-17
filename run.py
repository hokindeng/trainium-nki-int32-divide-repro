#!/usr/bin/env python3
"""int32 tensor_tensor divide: the device truncates toward zero, nki.simulate rounds to nearest.

    python run.py            # needs a trn2 instance (one NeuronCore)
"""
import sys
import numpy as np
import trn
import nki
import nki.isa as nisa
import nki.language as nl

P, F = 128, 512


@nki.jit
def int_divide(p, q):
    out = nl.ndarray(p.shape, nl.int32, buffer=nl.shared_hbm)
    a = nl.ndarray(p.shape, nl.int32, buffer=nl.sbuf)
    b = nl.ndarray(p.shape, nl.int32, buffer=nl.sbuf)
    r = nl.ndarray(p.shape, nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=p)
    nisa.dma_copy(dst=b, src=q)
    nisa.tensor_tensor(dst=r, data1=a, data2=b, op=nl.divide)
    nisa.dma_copy(dst=out, src=r)
    return out


def main():
    trn.header("int32 divide: device vs nki.simulate vs compiled-program simulation")
    rng = np.random.default_rng(0)
    p = rng.integers(-100000, 100000, (P, F)).astype(np.int32)
    q = (rng.integers(1, 1000, (P, F)) * rng.choice([-1, 1], (P, F))).astype(np.int32)
    p[0, :4], q[0, :4] = [7, -7, 7, -7], [2, 2, -2, -2]          # 3.5 / -3.5: the three rules differ
    rules = {"truncate toward zero (C)": np.trunc(p / q).astype(np.int32),
             "floor (Python //)": np.floor_divide(p, q).astype(np.int32),
             "round to nearest": np.rint(p / q).astype(np.int32)}

    sim = np.asarray(trn.simulate(int_divide, p, q))
    neff, comp = trn.compile_trn2(int_divide, p, q, simulate_compiled=True)
    comp = np.asarray(comp)
    dev = trn.Device(0).run(neff, {"p": p, "q": q})["output_0"]

    print(f"{p.size} elements, p in [-1e5, 1e5), |q| in [1, 1000)")
    print(f"first four: p = {p[0, :4].tolist()}, q = {q[0, :4].tolist()}")
    for name, got in (("device", dev), ("nki.simulate", sim), ("compiled-program simulation", comp)):
        print(f"\n{name}: first four = {got[0, :4].tolist()}")
        for rule, want in rules.items():
            print(f"   matches {rule:28s}: {np.mean(got == want) * 100:6.2f} %")
    diff = int((dev != sim).sum())
    print(f"\ndevice != nki.simulate on {diff} of {p.size} elements")
    return trn.verdict(diff > 0, f"device and nki.simulate disagree on {diff}/{p.size} int32 quotients")


if __name__ == "__main__":
    sys.exit(main())
