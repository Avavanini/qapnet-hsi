# MQ-BandNet

Few-shot hyperspectral classification that picks its spectral bands per task. A small network reads a few labelled support pixels and writes a QUBO, a solver picks `k` of `G` band-groups, and a prototypical classifier labels the query pixels. The generator is meta-trained through the solver, so exact, classical and quantum solvers are interchangeable. Support and query patches never share a pixel.

**Status:** the method is complete and tested. Real-scene experiments have started; no result is final.

## Install

```
python -m venv .venv
.venv\Scripts\activate
pip install -e .[test]
pytest
```

For GPU training, install a CUDA build of PyTorch first, from [pytorch.org](https://pytorch.org/get-started/locally/).

## Try it without data

```
python -m mqbandnet compare --config configs/synthetic.yaml
python -m mqbandnet solvers --config configs/synthetic.yaml --model runs/synthetic/qubo.pt --episodes 30
python -m mqbandnet interpret --config configs/synthetic.yaml --model runs/synthetic/qubo.pt
```

The synthetic scene carries class information only near 0.55, 0.70, 1.65 and 2.20 µm. In a trial run the learned QUBO chose exactly those regions. Its accuracies say nothing about real scenes.

## Data

Put these files in `data/` (not tracked by git), or anywhere else with `--set data_dir=<folder>`:

| Scene | Files |
| --- | --- |
| Indian Pines | `Indian_pines_corrected.mat`, `Indian_pines_gt.mat` |
| Salinas | `Salinas_corrected.mat`, `Salinas_gt.mat` |
| Pavia University | `PaviaU.mat`, `PaviaU_gt.mat` |
| Kennedy Space Center | `KSC.mat`, `KSC_gt.mat` |
| Chikusei | `HyperspecVNIR_Chikusei_20140729.mat`, `HyperspecVNIR_Chikusei_20140729_Ground_Truth.mat` |
| Houston 2013 | `Houston.mat`, `Houston_gt.mat` (cube and label map as `.mat`) |

The first four come from the [EHU remote sensing scenes page](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes), which returned error 403 when checked on 1 January 2027. Chikusei is also accepted as ENVI files (`.bsq` with `.hdr`, same base names); wavelengths are then read from the header.

Band wavelengths default to even spacing over each sensor's range. For final results, put the true centres in `data/<scene>_wavelengths.txt`, one per line in micrometres. This matters most for KSC, whose file does not say which bands were kept.

## Experiments

| Proposal | Command |
| --- | --- |
| E1 leakage audit | `python -m mqbandnet audit --config configs/main.yaml` |
| E2, E3 band selection, is the QUBO needed | `python -m mqbandnet compare --config configs/main.yaml` |
| E4 solver map | `python -m mqbandnet solvers --config configs/main.yaml --set G=48 --set k=8 --model runs/main_1shot/qubo.pt` |
| E5 cross-sensor | `python -m mqbandnet transfer --config configs/cross_sensor.yaml --set "in_sensor_scenes=[...]"` with scenes from the test scene's sensor |
| E6 ablations | `compare` with `--set "methods=[qubo, qubo_no_pair, qubo_no_code, qubo_reinforce, qubo_straight_through]"`, or `--set omega=4`, `--set k=6` |
| E6 QAOA mixer, start and noise | `python -m mqbandnet qaoa --config configs/main.yaml --model runs/main_1shot/qubo.pt --gate-error 0.003 --readout-error 0.01` |
| E7 interpretation | `python -m mqbandnet interpret --config configs/main.yaml --model runs/main_1shot/qubo.pt` |

Any setting in `mqbandnet/experiments.py` (`Config`) can be changed with `--set key=value`. Results are written to `out_dir` as JSON, with per-episode values in `.npz`.

## Code map

| Module | Proposal |
| --- | --- |
| `scenes.py`, `grouping.py` | Stage 0, M1, noise estimate of M2 |
| `episodes.py` | M7, leakage-free and random episodes |
| `model.py` | M2 features, M3 generator, M4 learning rules, M5 encoder and head |
| `qubo.py` | M3 energy and safe penalty, M6 quality `r` |
| `solvers/` | exact, simulated annealing, greedy, QAOA (state vector, matrix product state, noisy) |
| `stats.py` | M8 |
| `experiments.py` | E1 to E7 |

## Where the code differs from the proposal

- **Exact solver.** With a banded pair term, dynamic programming finds the certified optimum in time proportional to `G k 2^ω`, about 10 ms at G = 64. Gurobi is not needed. This also means the banded QUBO is easy classically at every size studied.
- **QAOA start.** One layer starting from a single bitstring gives samples that do not depend on the QUBO, because the cost layer is then only a global phase. The code refuses that setting and starts from the Dicke state by default.
- **QAOA angles.** They are tuned on the best 10% of shots (CVaR), not the mean energy, because only the best shot is used.
- **Mixer.** The XY mixer is applied as layers of two-qubit gates, as hardware would run it, not as the exact exponential.
- **Encoder cost.** The stem sees one channel at a time, so it runs once per episode for all groups. Training does not cost `M` times a prototypical network.
- **Fixed QUBO baseline.** Its Fisher relevance comes from the training scenes, carried over by wavelength, so no target labels are used. It is not a reproduction of a published method.

## Not included

- QAOA on IBM hardware. The noise model of the `qaoa` command covers gate and readout errors only. With Qiskit installed, the command also reports gate counts after transpilation to a heavy-hex chip.

## Published methods

- SPN is ported to PyTorch from the authors' MIT-licensed notebooks: `audit --method spn`.
- DCFSL has no licence, so its network is not in this repository. Clone https://github.com/Li-ZK/DCFSL-2021 and run `audit --method dcfsl --method-set folder=path/to/DCFSL-2021`.
- S4L-FSC is ported from the authors' MIT-licensed code: `audit --method s4l --method-set weights=... --method-set pictures=...`. It needs torchvision's `vgg16_bn-6c64b313.pth`, a folder with the training parquet files of the `timm/mini-imagenet` dataset, and the packages `pyarrow` and `pillow`.
- M3BS (`m3bs` in `methods`) is a reimplementation from the paper, not the authors' code. `mqbandnet/m3bs.py` lists every choice the paper leaves open.

The differences from the released code are listed in `mqbandnet/published.py` and `mqbandnet/s4l_fsc.py`, and licences in `THIRD_PARTY_NOTICES.md`. An audit saves after every scene, and the same command continues a stopped one.
