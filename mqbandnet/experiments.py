"""Training and the experiments of the proposal: E1 to E7."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from .episodes import EpisodeSampler
from .grouping import GroupedScene, group_scene, pca_scene
from .m3bs import M3BS, M3BSConfig, best_groups
from .model import ModelConfig, MQBandNet, SceneTensors
from .published import audit_scene, make_published
from .qubo import Qubo, gap_closed
from .scenes import load_scene
from .solvers import QAOA, make_solver, solve_exact
from .solvers.noise import NoiseModel, circuit_cost, line_circuit, noisy_samples, transpiled_cost
from .stats import episode_metrics, holm, mean_ci, paired_p


@dataclass
class Config:
    train_scenes: list[str] = field(default_factory=lambda: ["chikusei", "houston2013"])
    test_scenes: list[str] = field(
        default_factory=lambda: ["indian_pines", "pavia_university", "salinas", "ksc"]
    )
    in_sensor_scenes: list[str] = field(default_factory=list)  # for the transfer command (E5)
    data_dir: str = "data"
    out_dir: str = "runs/main"
    # Methods compared in E2 and E3; see METHODS.
    methods: list[str] = field(
        default_factory=lambda: ["qubo", "qubo_no_pair", "gumbel", "fixed", "all_groups", "pca", "random"]
    )
    G: int = 16
    k: int = 4
    omega: int = 2
    w: int = 9
    block: int = 24
    n_way: int = 5
    k_shot: int = 1
    n_query: int = 15
    min_count: int | None = None  # None means 3 * (K + Q), the rule in the proposal
    train_episodes: int = 5000
    test_episodes: int = 1000
    lr: float = 1e-3
    M: int = 8
    M_random: int = 4
    seed: int = 0
    device: str = "auto"
    m3bs: dict = field(default_factory=dict)  # M3BSConfig settings to change

    def __post_init__(self):
        unknown = set(self.methods) - set(METHODS)
        if unknown:
            raise ValueError(f"unknown methods {sorted(unknown)}; choose from {sorted(METHODS)}")

    @property
    def torch_device(self) -> str:
        return ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device


# name -> (model settings, how the scene is turned into channels)
METHODS = {
    "qubo": (dict(selector="qubo"), "groups"),
    "qubo_no_pair": (dict(selector="qubo", omega=0), "groups"),
    "gumbel": (dict(selector="gumbel"), "groups"),
    "fixed": (dict(selector="fixed"), "groups"),
    "fixed_sa": (dict(selector="fixed"), "groups"),  # the same QUBO, other solvers
    "fixed_qaoa": (dict(selector="fixed"), "groups"),
    "m3bs": (dict(selector="fixed"), "groups"),  # one subset per scene, rebuilt from the M3BS paper
    "random": (dict(selector="random"), "groups"),
    "all_groups": (dict(selector="all"), "groups"),
    "all_bands": (dict(selector="all"), "bands"),
    "pca": (dict(selector="all"), "pca"),
    # fixes for a QUBO that hardly adapts, chosen on training scenes only
    "qubo_scaled": (dict(selector="qubo", scale_h=True), "groups"),
    "qubo_explore": (dict(selector="qubo", explore=1.0), "groups"),
    "qubo_scaled_explore": (dict(selector="qubo", scale_h=True, explore=1.0), "groups"),
    "gumbel_explore": (dict(selector="gumbel", explore=1.0), "groups"),
    # ablations (E6)
    "qubo_no_code": (dict(selector="qubo", use_code=False), "groups"),
    "qubo_reinforce": (dict(selector="qubo", estimator="reinforce"), "groups"),
    "qubo_straight_through": (dict(selector="qubo", estimator="straight_through"), "groups"),
}


class Workspace:
    """Loads each scene once and shares Stage 0, samplers and test episodes between methods."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._scenes, self._tensors, self._samplers, self._grouped, self._fixed = {}, {}, {}, {}, {}
        self._m3bs = None

    def scene(self, name):
        if name not in self._scenes:
            self._scenes[name] = load_scene(name, self.cfg.data_dir)
        return self._scenes[name]

    def grouped(self, name, view="groups") -> GroupedScene:
        if (name, view) not in self._grouped:
            scene, cfg = self.scene(name), self.cfg
            self._grouped[name, view] = (
                pca_scene(scene, cfg.k) if view == "pca" else group_scene(scene, cfg.G if view == "groups" else None)
            )
        return self._grouped[name, view]

    def tensors(self, name, view="groups") -> SceneTensors:
        if (name, view) not in self._tensors:
            self._tensors[name, view] = SceneTensors(self.grouped(name, view), self.cfg.w, self.cfg.torch_device)
        return self._tensors[name, view]

    def sampler(self, name, protocol="blocks", only_classes=None) -> EpisodeSampler:
        key = (name, protocol, None if only_classes is None else tuple(only_classes))
        if key not in self._samplers:
            c = self.cfg
            self._samplers[key] = EpisodeSampler(
                self.scene(name).gt, c.n_way, c.k_shot, c.n_query, c.w, c.block, protocol, c.seed,
                only_classes, c.min_count,
            )
        return self._samplers[key]

    def test_episodes(self, name, **kw):
        # An offset keeps test draws apart from training draws if a scene is used for both.
        return self.sampler(name, **kw).episodes(self.cfg.test_episodes, seed=self.cfg.seed + 1_000_003)

    # -- the fixed relevance-redundancy QUBO -----------------------------------------------------
    def fixed_subset(self, target: str, method: str = "fixed", budget: int = 1000) -> np.ndarray:
        """The subset of the fixed QUBO, from the solver that ``method`` names (exact by default)."""
        if (target, method) not in self._fixed and method == "m3bs":
            scores = self.m3bs().band_scores(self.scene(target))
            self._fixed[target, method] = best_groups(scores, self.grouped(target).edges, self.cfg.k)
        elif (target, method) not in self._fixed:
            qubo = self.fixed_qubo(target)
            if method == "fixed":
                solution = solve_exact(qubo)
            else:
                name, qaoa = method.removeprefix("fixed_"), None
                if name == "qaoa":  # angles come from the training scenes only
                    qaoa = QAOA.tuned([self.fixed_qubo(n) for n in self.cfg.train_scenes], seed=self.cfg.seed)
                solution = make_solver(name, budget, qaoa)(qubo, 1, np.random.default_rng(self.cfg.seed))
            self._fixed[target, method] = solution.x[0].astype(float)
        return self._fixed[target, method]

    def m3bs(self) -> M3BS:
        """M3BS meta-trained on the training scenes, once per workspace."""
        if self._m3bs is None:
            cfg = self.cfg
            self._m3bs = M3BS(M3BSConfig(**cfg.m3bs), cfg.torch_device, cfg.seed)
            self._m3bs.fit([self.scene(n) for n in cfg.train_scenes])
        return self._m3bs

    def fixed_qubo(self, target: str) -> Qubo:
        """One subset per scene from a hand-made QUBO, as in the fixed-selection baselines.

        Relevance is the Fisher score of each group. Labels of the target scene must not be used, so the
        score is measured on the training scenes and carried over by wavelength. Redundancy is the
        target's own unlabelled correlation, in the same window as the learned QUBO.
        """
        grid = self.grouped(target).wavelengths
        total, weight = np.zeros(len(grid)), np.zeros(len(grid))
        for name in self.cfg.train_scenes:
            g = self.grouped(name)
            score = fisher_scores(g)
            inside = (grid >= g.wavelengths[0]) & (grid <= g.wavelengths[-1])
            total[inside] += np.interp(grid[inside], g.wavelengths, score / score.max())
            weight[inside] += 1
        relevance = np.divide(total, weight, out=np.zeros_like(total), where=weight > 0)
        distance = np.abs(np.subtract.outer(np.arange(len(grid)), np.arange(len(grid))))
        J = np.abs(self.grouped(target).rho) * ((distance > 0) & (distance <= self.cfg.omega))
        return Qubo(-relevance, (J + J.T) / 2, self.cfg.k)


def fisher_scores(g: GroupedScene) -> np.ndarray:
    """Between-class over within-class variance of each group, from all labelled pixels."""
    v, y = g.maps[:, g.gt > 0].astype(np.float64), g.gt[g.gt > 0]
    between, within = np.zeros(g.G), np.zeros(g.G)
    for c in np.unique(y):
        vc = v[:, y == c]
        between += vc.shape[1] * (vc.mean(1) - v.mean(1)) ** 2
        within += vc.shape[1] * vc.var(1)
    return between / np.maximum(within, 1e-12)


def uses_fixed_subset(method: str) -> bool:
    return METHODS[method][0]["selector"] == "fixed"


def model_config(cfg: Config, method: str) -> ModelConfig:
    settings = dict(k=cfg.k, omega=cfg.omega, M=cfg.M, M_random=cfg.M_random)
    return ModelConfig(**{**settings, **METHODS[method][0]})


def train(ws: Workspace, method: str, log=print) -> MQBandNet:
    """Meta-train one method. Every method sees the same episodes in the same order."""
    cfg = ws.cfg
    torch.manual_seed(cfg.seed)
    model = MQBandNet(model_config(cfg, method)).to(cfg.torch_device)
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, max(cfg.train_episodes, 1))
    episodes, choices = np.random.default_rng(cfg.seed), np.random.default_rng(cfg.seed + 1)
    view = METHODS[method][1]
    fixed = {n: ws.fixed_subset(n, method) for n in cfg.train_scenes} if uses_fixed_subset(method) else {}
    running, start = [], time.time()
    model.train()
    for step in range(cfg.train_episodes):
        name = cfg.train_scenes[step % len(cfg.train_scenes)]
        ep = ws.sampler(name).sample(episodes)
        loss = model.training_loss(ep, ws.tensors(name, view), choices, fixed.get(name))
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimiser.step()
        schedule.step()
        running.append(loss.item())
        if (step + 1) % max(cfg.train_episodes // 5, 1) == 0:
            log(f"  {method} {step + 1}/{cfg.train_episodes} loss {np.mean(running):.3f} "
                f"({(time.time() - start) / (step + 1) * 1000:.0f} ms/episode)")
            running = []
    return model.eval()


def evaluate(ws: Workspace, model, method: str, scene: str, episodes, solver=None):
    """Per-episode (OA, AA, kappa) and the subsets used."""
    rng = np.random.default_rng(ws.cfg.seed)
    tensors = ws.tensors(scene, METHODS[method][1])
    fixed = ws.fixed_subset(scene, method) if uses_fixed_subset(method) else None
    metrics, subsets = [], []
    for ep in episodes:
        x = model.select(ep, tensors, rng, fixed, solver)
        metrics.append(episode_metrics(model.predict(ep, tensors, x)[0]))
        subsets.append(x[0].cpu().numpy() > 0)
    return np.array(metrics), np.array(subsets)


def save_model(model: MQBandNet, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.cfg), "state": model.state_dict()}, path)


def load_model(path: Path, device: str) -> MQBandNet:
    data = torch.load(path, map_location=device, weights_only=True)
    model = MQBandNet(ModelConfig(**data["config"])).to(device)
    model.load_state_dict(data["state"])
    return model.eval()


def _write(cfg: Config, name: str, result: dict):
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps({"config": asdict(cfg), **result}, indent=2), encoding="utf-8")


def compare(cfg: Config, log=print) -> dict:
    """E2, E3, E5 and E6: train each method, score all on the same episodes, test the differences.

    Cross-sensor transfer (E5) is the same run with training and test scenes from different sensors.
    """
    ws = Workspace(cfg)
    models = {}
    for method in cfg.methods:
        models[method] = train(ws, method, log)
        save_model(models[method], Path(cfg.out_dir) / f"{method}.pt")
    rows, raw, tests = [], {}, []
    for scene in cfg.test_scenes:
        episodes = ws.test_episodes(scene)
        for method in cfg.methods:
            m, subsets = evaluate(ws, models[method], method, scene, episodes)
            raw[f"{scene}|{method}|metrics"], raw[f"{scene}|{method}|subsets"] = m, subsets
            row = dict(scene=scene, method=method, dropped_classes=ws.sampler(scene).dropped)
            for i, key in enumerate(("OA", "AA", "kappa")):
                row[key], row[key + "_ci"] = mean_ci(m[:, i])
            rows.append(row)
            log(f"  {scene:>20} {method:<22} OA {row['OA']:.2f} ± {row['OA_ci']:.2f}")
        if "qubo" in cfg.methods:
            for method in cfg.methods:
                if method != "qubo":
                    a, b = raw[f"{scene}|qubo|metrics"][:, 0], raw[f"{scene}|{method}|metrics"][:, 0]
                    tests.append(dict(scene=scene, versus=method, delta_OA=float((a - b).mean()), p=paired_p(a, b)))
    for t, p in zip(tests, holm([t["p"] for t in tests]) if tests else []):
        t["p_holm"] = p
    result = {"accuracy": rows, "qubo_minus_other": tests}
    _write(cfg, "compare.json", result)
    np.savez_compressed(Path(cfg.out_dir) / "compare_episodes.npz", **raw)
    return result


def transfer(cfg: Config, log=print) -> dict:
    """E5: accuracy lost when a method is trained on another sensor instead of the target's own.

    Each method is trained twice, on ``train_scenes`` and on ``in_sensor_scenes``, and both models are
    scored on the same episodes of each test scene. A positive drop means the other sensor is worse.
    """
    if not cfg.in_sensor_scenes:
        raise ValueError("set in_sensor_scenes to scenes from the same sensor as the test scenes")
    if set(cfg.test_scenes) & {*cfg.train_scenes, *cfg.in_sensor_scenes}:
        raise ValueError("a test scene must not be used for training")
    cross, own = Workspace(cfg), Workspace(Config(**{**asdict(cfg), "train_scenes": cfg.in_sensor_scenes}))
    own._scenes = cross._scenes  # share the loaded cubes
    rows, drops = [], {}
    for method in cfg.methods:
        models = [(ws, train(ws, method, log)) for ws in (cross, own)]
        for scene in cfg.test_scenes:
            episodes = cross.test_episodes(scene)
            a, b = (evaluate(ws, m, method, scene, episodes)[0][:, 0] for ws, m in models)
            drops[scene, method] = b - a
            rows.append(dict(scene=scene, method=method, OA_cross=mean_ci(a), OA_in_sensor=mean_ci(b),
                             drop=mean_ci(b - a), p=paired_p(a, b)))
            log(f"  {scene} {method:<14} cross {a.mean():.2f}  in-sensor {b.mean():.2f}  drop {(b - a).mean():+.2f}")
    for row, p in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = p
    # H4 asks about the gain of adaptive over fixed selection, in each setting
    gains = [
        dict(scene=s, gain_cross=r["OA_cross"][0] - f["OA_cross"][0],
             gain_in_sensor=r["OA_in_sensor"][0] - f["OA_in_sensor"][0],
             p_difference=paired_p(drops[s, "fixed"], drops[s, "qubo"]))
        for s in cfg.test_scenes
        for r in rows if (r["scene"], r["method"]) == (s, "qubo")
        for f in rows if (f["scene"], f["method"]) == (s, "fixed")
    ]
    result = {"transfer": rows, "adaptive_over_fixed": gains}
    _write(cfg, "transfer.json", result)
    return result


def qaoa_study(cfg: Config, model_path: str, shots: int = 1000, n_episodes: int = 10, n_tune: int = 8,
               noise: NoiseModel = NoiseModel(), trajectories: int = 64, log=print) -> dict:
    """E6 for the quantum solver: ring or line mixer, Dicke or bitstring start, with and without noise.

    Every variant gets the same task QUBOs, its own angles tuned on training-scene QUBOs, and the same
    number of shots. Gate counts assume a line of qubits with simple routing (see solvers/noise.py); with
    Qiskit installed, the counts after transpilation to a heavy-hex chip are added.
    """
    if cfg.G > 20:
        raise ValueError("the noisy simulation needs G <= 20")
    ws, model = Workspace(cfg), load_model(Path(model_path), cfg.torch_device)
    model.cfg.k = cfg.k
    source = cfg.train_scenes[0]
    tune = [model.qubo(ep, ws.tensors(source)) for ep in ws.sampler(source).episodes(n_tune, cfg.seed)]
    tests = [model.qubo(ep, ws.tensors(s)) for s in cfg.test_scenes for ep in ws.test_episodes(s)[:n_episodes]]
    exact = [solve_exact(q).energy[0] for q in tests]
    rows = []
    for start in ("dicke", "bitstring"):
        for ring in (False, True):
            depth = 1 if start == "dicke" else 2
            qaoa = QAOA.tuned(tune, depth=depth, ring=ring, start=start, seed=cfg.seed)
            clean, noisy, expected, valid = [], [], [], []
            for i, (q, best) in enumerate(zip(tests, exact)):
                def quality(e):
                    return gap_closed(q, e, best, np.random.default_rng(i))

                clean.append(quality(qaoa.solve(q, shots, rng=i, backend="statevector").energy[0]))
                x, info = noisy_samples(q, qaoa, noise, shots, i, trajectories)
                x = x[x.sum(1) == q.k]  # invalid shots are paid for and thrown away
                valid.append(info["valid_fraction"])
                noisy.append(quality(q.energy(x).min()) if len(x) else 0.0)
                expected.append(quality(q.energy(x).mean()) if len(x) else 0.0)
            row = dict(start=start, mixer="ring" if ring else "line", layers=depth,
                       r_clean=float(np.nanmean(clean)), r_noisy=float(np.nanmean(noisy)),
                       r_noisy_average_shot=float(np.nanmean(expected)), valid_fraction=float(np.mean(valid)),
                       gammas=qaoa.gammas.tolist(), betas=qaoa.betas.tolist(),
                       **circuit_cost(line_circuit(tests[0], qaoa)),
                       **(transpiled_cost(tests[0], qaoa) if find_spec("qiskit") else {}))
            rows.append(row)
            log(f"  {start:<9} {row['mixer']}: r {row['r_clean']:.3f} clean, {row['r_noisy']:.3f} noisy, "
                f"{row['valid_fraction']:.0%} valid, {row['cnots']} CNOTs, depth {row['cnot_depth']}")
    result = {"shots": shots, "qubos": len(tests), "noise": asdict(noise), "variants": rows}
    _write(cfg, "qaoa_study.json", result)
    return result


def leakage_audit(cfg: Config, method: str = "all_groups", log=print) -> dict:
    """E1 with this project's own prototypical network: random against separated test episodes.

    ``published_audit`` does the same for published few-shot methods.
    """
    ws, rows = Workspace(cfg), []
    model = train(ws, method, log)
    for scene in cfg.test_scenes:
        classes = ws.sampler(scene).classes
        oa = {}
        for protocol in ("random", "blocks"):
            episodes = ws.test_episodes(scene, protocol=protocol, only_classes=classes)
            oa[protocol] = evaluate(ws, model, method, scene, episodes)[0][:, 0]
        rows.append(dict(
            scene=scene, OA_random=mean_ci(oa["random"]), OA_blocks=mean_ci(oa["blocks"]),
            inflation=float(oa["random"].mean() - oa["blocks"].mean()),  # different episodes, so not paired
        ))
        log(f"  {scene}: random {oa['random'].mean():.2f}, separated {oa['blocks'].mean():.2f}")
    result = {"method": method, "audit": rows}
    _write(cfg, "leakage_audit.json", result)
    return result


def published_audit(cfg: Config, method: str, runs: int = 5, settings: dict | None = None, log=print) -> dict:
    """E1 for a published few-shot method. Each run draws new labelled pixels and trains again.

    The interval is over runs, not episodes: episodes of one run share their labelled pixels. Results are
    written after every scene, and a repeated call continues a stopped one with the same settings.
    """
    ws, model = Workspace(cfg), make_published(method, settings or {})
    name_out = f"audit_{method}_{cfg.k_shot}shot.json"
    path, done = Path(cfg.out_dir) / name_out, {}
    same = json.loads(json.dumps({"config": asdict(cfg), "settings": asdict(model)}))
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if {k: old[k] for k in same} == same:
            done = old["raw"]
    sources = [ws.scene(n) for n in cfg.train_scenes]
    result = {}
    for run in range(runs):
        seed, state = cfg.seed + run, None
        for scene in cfg.test_scenes:
            if f"{scene}|{seed}" not in done:
                if state is None:
                    state = model.pretrain(sources, cfg.n_way, cfg.k_shot, cfg.torch_device,
                                           np.random.default_rng(seed), log)
                try:
                    out = audit_scene(model, sources, state, ws.scene(scene), n_way=cfg.n_way, k_shot=cfg.k_shot,
                                      n_query=cfg.n_query, block=cfg.block, min_count=cfg.min_count, seed=seed,
                                      n_episodes=cfg.test_episodes, device=cfg.torch_device, log=log)
                except ValueError as error:  # too few separated classes for this method's patch width
                    out = {"skipped": str(error)}
                    log(f"    {scene}: {error}")
                done[f"{scene}|{seed}"] = out
            rows = []
            for s in cfg.test_scenes:
                outs = [v for k, v in done.items() if k.split("|")[0] == s]
                ok = [o for o in outs if "random" in o]
                row = dict(scene=s, runs=len(ok), skipped=[o["skipped"] for o in outs if "skipped" in o])
                if ok:
                    a, b = (np.array([np.mean(o[p]) for o in ok]) for p in ("random", "blocks"))
                    row |= dict(OA_random=mean_ci(a), OA_blocks=mean_ci(b), inflation=mean_ci(a - b),
                                classes=[o["classes"] for o in ok])
                rows.append(row)
            result = {"method": method, "settings": asdict(model), "audit": rows, "raw": done}
            _write(cfg, name_out, result)
    return result


def solver_map(cfg: Config, model_path: str, budgets=(30, 100, 300, 1000, 3000), n_episodes: int = 100,
               n_tune: int = 8, qaoa_depth: int = 1, log=print) -> dict:
    """E4: the same task QUBOs, each solver at each budget; quality r, accuracy, and time.

    The trained generator works for any G, so cfg.G may differ from the G used in training.
    """
    ws, device = Workspace(cfg), cfg.torch_device
    model = load_model(Path(model_path), device)
    model.cfg.k = cfg.k
    # QAOA angles are tuned on training-scene QUBOs only. Above 32 groups that needs a smaller problem.
    tune_cfg = cfg if cfg.G <= 24 else Config(**{**asdict(cfg), "G": 16, "k": 4})
    tune_ws, scene = Workspace(tune_cfg), cfg.train_scenes[0]
    model.cfg.k = tune_cfg.k
    train_qubos = [model.qubo(ep, tune_ws.tensors(scene)) for ep in tune_ws.sampler(scene).episodes(n_tune, cfg.seed)]
    model.cfg.k = cfg.k
    qaoa = QAOA.tuned(train_qubos, depth=qaoa_depth, seed=cfg.seed)
    rows, points = [], []
    for scene in cfg.test_scenes:
        tensors, rng = ws.tensors(scene), np.random.default_rng(cfg.seed)
        cells: dict = {}
        for ep in ws.test_episodes(scene)[:n_episodes]:
            qubo = model.qubo(ep, tensors)
            best = solve_exact(qubo).energy[0]
            reference_seed = int(rng.integers(2**31))
            found = [("exact", 0, solve_exact)]
            found += [(s, b, make_solver(s, b, qaoa)) for s in ("random", "greedy", "sa", "qaoa") for b in budgets]
            xs = []
            for name, budget, solver in found:
                t = time.perf_counter()
                s = solver(qubo) if name == "exact" else solver(qubo, 1, rng)
                seconds = time.perf_counter() - t
                r = gap_closed(qubo, s.energy[0], best, np.random.default_rng(reference_seed))
                xs.append(s.x[0])
                cells.setdefault((name, budget), []).append([r, np.isclose(s.energy[0], best), seconds])
            pred = model.predict(ep, tensors, torch.as_tensor(np.array(xs), dtype=torch.float32, device=device))
            for (name, budget, _), p in zip(found, pred):
                cells[name, budget][-1].append(episode_metrics(p)[0])
        for (name, budget), v in cells.items():
            r, hit, seconds, oa = np.array(v, dtype=float).T
            rows.append(dict(scene=scene, solver=name, budget=budget, r=float(np.nanmean(r)),
                             optimum_found=float(hit.mean()), OA=float(oa.mean()), seconds=float(seconds.mean())))
            log(f"  {scene} {name:<7} β={budget:<5} r={np.nanmean(r):.3f} optimum {hit.mean():.0%} OA {oa.mean():.2f}")
            if name != "exact":
                # accuracy relative to the exact subset of the same episode, so episodes are comparable
                points += list(zip(r, oa - np.array(cells["exact", 0], dtype=float)[:, 3]))
    pts = np.array([p for p in points if np.isfinite(p[0])])
    varied = len(pts) > 2 and pts[:, 0].std() > 0 and pts[:, 1].std() > 0
    rho = spearmanr(*pts.T) if varied else None
    result = {
        "G": cfg.G, "k": cfg.k, "map": rows,
        "spearman_r_vs_OA": None if rho is None else dict(rho=float(rho.statistic), p=float(rho.pvalue)),
        "qaoa": dict(gammas=qaoa.gammas.tolist(), betas=qaoa.betas.tolist(), start=qaoa.start,
                     tuning_evaluations=qaoa.tuning_evaluations, **qaoa.gate_counts(qubo)),
    }
    _write(cfg, f"solver_map_G{cfg.G}.json", result)
    return result


def interpret(cfg: Config, model_path: str, method: str = "qubo", log=print) -> dict:
    """E7: which wavelengths are chosen, and how much the choice changes between tasks."""
    ws = Workspace(cfg)
    model, rows = load_model(Path(model_path), cfg.torch_device), []
    for scene in cfg.test_scenes:
        episodes, g = ws.test_episodes(scene), ws.grouped(scene)
        _, x = evaluate(ws, model, method, scene, episodes)
        x = x.astype(float)
        inter = x @ x.T
        size = x.sum(1)
        jaccard = inter / (size[:, None] + size[None] - inter)
        upper = np.triu_indices(len(x), 1)
        pairs: dict = {}
        for ep, row in zip(episodes, x):
            for i, a in enumerate(ep.classes):
                for b in ep.classes[i + 1 :]:
                    pairs.setdefault(tuple(sorted((int(a), int(b)))), []).append(row)
        rows.append(dict(
            scene=scene, wavelengths_um=g.wavelengths.tolist(), frequency=x.mean(0).tolist(),
            mean_jaccard=float(jaccard[upper].mean()), adaptivity=float(1 - jaccard[upper].mean()),
            class_pairs={f"{a}-{b}": np.mean(v, 0).tolist() for (a, b), v in sorted(pairs.items())},
        ))
        top = np.argsort(-x.mean(0))[: cfg.k]
        log(f"  {scene}: adaptivity {rows[-1]['adaptivity']:.2f}, most chosen "
            + ", ".join(f"{g.wavelengths[i]:.2f} µm ({x[:, i].mean():.0%})" for i in top))
    result = {"method": method, "interpretation": rows}
    _write(cfg, "interpretation.json", result)
    return result
