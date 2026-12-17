# int32 divide: the device truncates toward zero, nki.simulate rounds to nearest

**Area:** simulator vs device · **Status:** reproduces on the latest Neuron releases (2026-12-17) · **Run time:** under a minute

`nisa.tensor_tensor(op=nl.divide)` on int32 tiles. On a trn2 NeuronCore the quotient is truncated toward zero (C semantics); `nki.simulate` rounds to nearest. The compiler's own simulation of the compiled program agrees with the device, so only `nki.simulate` is wrong. Half of all quotients differ.

## Expected

`nki.simulate` should compute the same integer quotient as the hardware (truncate toward zero), or the documentation should state the rounding rule.

## Why it matters

Any index or bucket computation validated in `nki.simulate` (for example `i // n`, `i % n` built from divide) gives different results on the device, with no error.

## Run

Needs a trn2 instance; uses one NeuronCore.

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.8.0 neuronx-cc==2.29.16866.0 nrtpy==2.36.8 numpy
python run.py
```

The last line is `VERDICT: REPRODUCED` or `VERDICT: NOT REPRODUCED`. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the kernel and the check), `trn.py` (small helpers: compile once, run in `nki.simulate`, in the compiled-program simulation and on the device). `trn.py` uses private names of nki 0.8.0 to compile without executing; it is the only file to adapt on another release.

## Output on trn2

```text
int32 divide: device vs nki.simulate vs compiled-program simulation
65536 elements, p in [-1e5, 1e5), |q| in [1, 1000)
first four: p = [7, -7, 7, -7], q = [2, 2, -2, -2]

device: first four = [3, -3, -3, 3]
   matches truncate toward zero (C)    : 100.00 %
   matches floor (Python //)           :  50.52 %
   matches round to nearest            :  50.30 %

nki.simulate: first four = [4, -4, -4, 4]
   matches truncate toward zero (C)    :  50.30 %
   matches floor (Python //)           :  49.91 %
   matches round to nearest            : 100.00 %

compiled-program simulation: first four = [3, -3, -3, 3]
   matches truncate toward zero (C)    : 100.00 %
   matches floor (Python //)           :  50.52 %
   matches round to nearest            :  50.30 %

device != nki.simulate on 32572 of 65536 elements

VERDICT: REPRODUCED -- device and nki.simulate disagree on 32572/65536 int32 quotients
```

Full log: [`results/2026-12-17_trn2.log`](results/2026-12-17_trn2.log).

## Environment

| | |
|---|---|
| Instance | trn2.48xlarge, one NeuronCore, `NEURON_LOGICAL_NC_CONFIG=1` (also seen on trn2.3xlarge, 2026-12-10) |
| OS / driver | Ubuntu 24.04.5, aws-neuronx-dkms 2.32.6.0 |
| Packages | nki 0.8.0, neuronx-cc 2.29.16866.0, nrtpy 2.36.8, libnrt 2.36.8, numpy 2.5.5, Python 3.12.3 |

These are the newest releases on pip.repos.neuron.amazonaws.com as of 2026-12-17.

## Context

Found while writing numerical NKI kernels for Trainium2. Reported to the AWS Neuron team.

Author: Hokin Deng <hokinxqdeng@gmail.com> · License: Apache-2.0
