"""Hyperspectral scenes: loading from disk and a synthetic scene for tests and trial runs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import io as sio
from scipy.ndimage import gaussian_filter


@dataclass
class Scene:
    name: str
    cube: np.ndarray  # (H, W, B) raw values
    gt: np.ndarray  # (H, W) int, 0 = unlabelled
    wavelengths: np.ndarray  # (B,) micrometres, increasing
    sensor: str = "unknown"

    def __post_init__(self):
        if self.cube.ndim != 3 or self.cube.shape[:2] != self.gt.shape:
            raise ValueError(f"{self.name}: cube {self.cube.shape} and labels {self.gt.shape} do not match")
        if len(self.wavelengths) != self.cube.shape[2]:
            raise ValueError(
                f"{self.name}: {self.cube.shape[2]} bands but {len(self.wavelengths)} wavelengths"
            )
        if np.any(np.diff(self.wavelengths) <= 0):
            raise ValueError(f"{self.name}: wavelengths must increase")


def _without(n: int, removed_1based: list[int]) -> np.ndarray:
    return np.setdiff1d(np.arange(n), np.array(removed_1based) - 1)


def _linear(lo: float, hi: float, n: int, removed: list[int] | None = None) -> np.ndarray:
    full = np.linspace(lo, hi, n)
    return full if not removed else full[_without(n, removed)]


# Wavelengths are evenly spaced approximations of each sensor's range, with the bands that the
# "corrected" public files leave out removed. Put the exact centres in data/<scene>_wavelengths.txt
# (one value per line, micrometres) to override them. The KSC file does not say which 176 of the
# 224 bands it keeps, so its default is the coarsest of these approximations.
SCENES = {
    "indian_pines": dict(
        cube="Indian_pines_corrected.mat", gt="Indian_pines_gt.mat", sensor="AVIRIS",
        wavelengths=_linear(0.40, 2.50, 220, [*range(104, 109), *range(150, 164), 220]),
    ),
    "salinas": dict(
        cube="Salinas_corrected.mat", gt="Salinas_gt.mat", sensor="AVIRIS",
        wavelengths=_linear(0.40, 2.50, 224, [*range(108, 113), *range(154, 168), 224]),
    ),
    "pavia_university": dict(
        cube="PaviaU.mat", gt="PaviaU_gt.mat", sensor="ROSIS", wavelengths=_linear(0.43, 0.86, 103)
    ),
    # The KSC file stores small negative values as unsigned, so -1 appears as 65535.
    "ksc": dict(
        cube="KSC.mat", gt="KSC_gt.mat", sensor="AVIRIS", wavelengths=_linear(0.40, 2.50, 176), signed=True
    ),
    "chikusei": dict(
        cube="HyperspecVNIR_Chikusei_20140729.mat", gt="HyperspecVNIR_Chikusei_20140729_Ground_Truth.mat",
        sensor="Hyperspec-VNIR-C", wavelengths=_linear(0.363, 1.018, 128),
    ),
    "houston2013": dict(
        cube="Houston.mat", gt="Houston_gt.mat", sensor="CASI", wavelengths=_linear(0.38, 1.05, 144)
    ),
}


def _arrays(path: Path) -> list[np.ndarray]:
    """All numeric arrays in a .mat file, both the old format and the HDF5-based v7.3 format."""
    try:
        found = []
        for key, value in sio.loadmat(path).items():
            if key.startswith("__"):
                continue
            if value.dtype.names:  # a struct, e.g. Chikusei's GT.gt
                value = [value[n][0, 0] for n in value.dtype.names]
            else:
                value = [value]
            found += [v for v in value if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number)]
        return found
    except NotImplementedError:
        import h5py

        found = []

        def visit(_, obj):
            if isinstance(obj, h5py.Dataset) and np.issubdtype(obj.dtype, np.number):
                found.append(np.asarray(obj).T)  # MATLAB stores column-major

        with h5py.File(path, "r") as f:
            f.visititems(visit)
        return found


_ENVI_TYPES = {1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8", 12: "u2", 13: "u4"}


def read_envi(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """An ENVI .bsq file as a lazily read (H, W, B) array, and its wavelengths in micrometres if listed."""
    text = path.with_suffix(".hdr").read_text(encoding="latin-1")
    fields = {k.strip().lower(): v.strip() for k, v in re.findall(r"^([^=\n{}]+)=\s*({[^}]*}|[^\n]*)", text, re.M)}
    if fields.get("interleave", "bsq").lower() != "bsq":
        raise ValueError(f"{path}: only band-sequential ENVI files are supported")
    shape = tuple(int(fields[k]) for k in ("bands", "lines", "samples"))
    order = ">" if fields.get("byte order", "0") == "1" else "<"
    dtype = np.dtype(order + _ENVI_TYPES[int(fields["data type"])])
    cube = np.memmap(path, dtype, "r", int(fields.get("header offset", 0)), shape).transpose(1, 2, 0)
    if "wavelength" not in fields:
        return cube, None
    wavelengths = np.array([float(v) for v in fields["wavelength"].strip("{}").split(",") if v.strip()])
    return cube, wavelengths / 1000 if wavelengths.max() > 100 else wavelengths  # nanometres


def load_scene(name: str, data_dir: str | Path = "data") -> Scene:
    """Load a public scene, or build a synthetic one for names starting with ``synthetic``."""
    if name.startswith("synthetic"):
        # synthetic, synthetic:rosis, synthetic:aviris:7 (sensor, then seed)
        parts = name.split(":")
        return synthetic_scene(parts[1] if len(parts) > 1 else "aviris", int(parts[2]) if len(parts) > 2 else 0)
    if name not in SCENES:
        raise KeyError(f"unknown scene {name!r}; choose from {sorted(SCENES)}")
    spec, root = SCENES[name], Path(data_dir)
    override = root / f"{name}_wavelengths.txt"
    envi = [(root / spec[key]).with_suffix(".bsq") for key in ("cube", "gt")]
    if all(p.exists() for p in envi):
        (cube, wavelengths), (labels, _) = map(read_envi, envi)
        if override.exists():
            wavelengths = np.loadtxt(override)
        elif wavelengths is None:
            wavelengths = spec["wavelengths"]
        return Scene(name, cube, np.array(labels[..., 0], dtype=np.int64), wavelengths, spec["sensor"])
    for key in ("cube", "gt"):
        if not (root / spec[key]).exists():
            raise FileNotFoundError(f"{root / spec[key]} is missing; see the Data section of README.md")
    cubes = [a for a in _arrays(root / spec["cube"]) if a.ndim == 3]
    labels = [a for a in _arrays(root / spec["gt"]) if a.ndim == 2 and min(a.shape) > 1]
    if not cubes or not labels:
        raise ValueError(f"{name}: no 3-D cube or no 2-D label map in the files")
    cube, gt = max(cubes, key=np.size), max(labels, key=np.size)
    wavelengths = np.loadtxt(override) if override.exists() else spec["wavelengths"]
    if spec.get("signed") and cube.dtype == np.uint16:
        cube = cube.astype(np.int16)  # wraps 65535 back to -1
    return Scene(name, cube.astype(np.float32), gt.astype(np.int64), wavelengths, spec["sensor"])


def synthetic_scene(
    sensor: str = "aviris", seed: int = 0, size: int = 128, n_classes: int = 8, field: int = 16
) -> Scene:
    """A small scene whose classes differ only in a few known wavelength regions.

    Fields are square patches of one class. Each field also gets its own smooth offset, so nearby
    pixels look alike for reasons unrelated to class. That is what makes random splits optimistic.
    """
    rng = np.random.default_rng(seed)
    wl = {"aviris": np.linspace(0.4, 2.5, 120), "rosis": np.linspace(0.43, 0.86, 80)}[sensor]
    B, n = len(wl), size // field
    labels = np.concatenate([rng.permutation(n_classes) for _ in range(n * n // n_classes + 1)])[: n * n]
    fields = labels.reshape(n, n)
    gt = np.kron(fields, np.ones((field, field), dtype=int))

    base = 1.0 + 0.5 * np.sin(2.5 * wl)
    informative = np.array(INFORMATIVE_WAVELENGTHS)
    bumps = np.exp(-0.5 * ((wl[None] - informative[:, None]) / 0.035) ** 2)  # (R, B)
    spectra = base + rng.normal(0, 0.25, (n_classes, len(informative))) @ bumps

    # Nuisance: smooth in space and broad in wavelength, strongest away from the informative regions.
    centres = np.linspace(wl[0], wl[-1], 5)
    broad = np.exp(-0.5 * ((wl[None] - centres[:, None]) / (0.15 * (wl[-1] - wl[0]))) ** 2)
    maps = np.stack([gaussian_filter(rng.normal(size=(size, size)), 6) for _ in centres], -1)
    maps *= 0.25 / maps.std()
    cube = spectra[gt] + (maps @ broad) * (1 - 0.8 * bumps.max(0)) + rng.normal(0, 0.05, (size, size, B))
    return Scene(f"synthetic:{sensor}:{seed}", cube.astype(np.float32), gt + 1, wl, sensor.upper())


INFORMATIVE_WAVELENGTHS = (0.55, 0.70, 1.65, 2.20)
