# IBM hardware runs (appendix C)

Raw measurement counts for the horizontal quantum edge detection runs on `ibm_kingston`
(30 November 2026). The input is five 4x4 MNIST images, and every circuit used 8192 shots.
The notebook that produced these files is `Codes/Hardware/QPIPE_IBM_hardware.ipynb`.

## Files

| File | Contents | Needs |
|---|---|---|
| `hardware_counts.json` | Hardware counts (same data as the .pkl) | nothing |
| `prediction_ibm_kingston.json` | Same-day noise-model prediction (Aer density matrix, `ibm_kingston` noise model) | nothing |
| `jobs.json` | IBM Quantum job IDs, backend and submission times | nothing |
| `hardware_counts.pkl` | Hardware counts, plain Python dict | Python only |
| `prediction_ibm_kingston.pkl` | Noise-model counts (`qiskit.result.Counts`) | Qiskit |
| `experiment.pkl` | Circuit templates, transpiled ISA circuits, parameter values, images | Qiskit 2.6.2 |

Only load pickle files you trust. The JSON files hold the same counts and need no special loader.

## Layout of the counts

Each key maps to a list of count dictionaries, one per parameter binding:

- `qpipe_q4` ... `qpipe_q8`: Q-PIPE with q estimation qubits, dynamical decoupling (XY4) and gate and measurement twirling. Ten entries: entries 0-4 are the five images; entries 5-9 are their 9-level surrogates (`I = m * 255/8`), used to estimate the depolarizing parameter lambda.
- `qpipe_q8_no_suppression`: same circuits at q = 8, without dynamical decoupling or twirling, run in a separate job.
- `qhed`: QHED baseline. Six entries: entries 0-4 are the five images; entry 5 is a constant image (all pixels 128), used to estimate lambda.

The bitstrings follow Qiskit's order, with classical bit 0 rightmost. With `K = int(bitstring, 2)` and `n = 4` position qubits:

- Q-PIPE: clbits `c[0..q-1]` are the estimation register, `c[q..q+n-1]` the pixel address. So `k = K & (2**q - 1)` and `x = K >> q`.
- QHED: clbit `c[0]` is the auxiliary qubit and `c[1..n]` the pixel address. So `a = K & 1` and `x = K >> 1`.

## Reproducing the hardware table and figures (no IBM account needed)

1. Open `Codes/Hardware/QPIPE_IBM_hardware.ipynb` in Colab (outside Colab, skip the Drive cell 2).
2. Set `OFFLINE_TEST=True` in the configuration cell.
3. Copy the files of this folder to `./qpipe_hardware` (the notebook's output folder in offline mode).
4. Run cells 1, 3, 4, 6, 7 and 9, then the last two cells (section 9).

Section 9 then loads `experiment.pkl` and `hardware_counts.pkl` instead of contacting IBM. It prints
the metrics and LaTeX rows of the hardware table and writes `qpipe_hardware_metrics` and
`qpipe_hardware_edgemaps` (PNG/PDF). Don't run sections 4-8 offline: section 4 rewrites
`experiment.pkl` for a fake backend.
