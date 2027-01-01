"""Command line: python -m mqbandnet <command> --config configs/main.yaml"""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields

import yaml

from .experiments import Config, compare, interpret, leakage_audit, published_audit, qaoa_study, solver_map, transfer
from .published import PUBLISHED
from .solvers.noise import NoiseModel


def read_pairs(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"settings need key=value, got {item!r}")
        out[key] = yaml.safe_load(value)
    return out


def read_config(path: str | None, overrides: list[str]) -> Config:
    data = {}
    if path:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    data |= read_pairs(overrides)
    unknown = set(data) - {f.name for f in fields(Config)}
    if unknown:
        raise SystemExit(f"unknown settings: {sorted(unknown)}")
    return Config(**data)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mqbandnet", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in [
        ("compare", "train and compare band-selection methods (E2, E3, E5, E6)"),
        ("audit", "random against leakage-free episodes (E1)"),
        ("solvers", "solver quality and accuracy by budget (E4)"),
        ("transfer", "accuracy lost by training on another sensor (E5)"),
        ("qaoa", "QAOA mixers and starts, with and without noise (E6)"),
        ("interpret", "chosen wavelengths and adaptivity (E7)"),
    ]:
        p = sub.add_parser(name, help=text)
        p.add_argument("--config")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one setting")
        if name in ("solvers", "interpret", "qaoa"):
            p.add_argument("--model", required=True, help="a .pt file written by compare")
        if name == "audit":
            p.add_argument("--method", choices=["own", *PUBLISHED], default="own", help="network to audit")
            p.add_argument("--runs", type=int, default=5, help="repeats of a published method")
            p.add_argument("--method-set", action="append", default=[], metavar="KEY=VALUE",
                           help="setting of a published method, e.g. folder=path/to/DCFSL-2021")
        if name == "solvers":
            p.add_argument("--episodes", type=int, default=100)
            p.add_argument("--depth", type=int, default=1, help="QAOA layers")
        if name == "qaoa":
            p.add_argument("--episodes", type=int, default=10)
            p.add_argument("--shots", type=int, default=1000)
            p.add_argument("--trajectories", type=int, default=64, help="random error patterns per problem")
            p.add_argument("--gate-error", type=float, default=3e-3, help="average two-qubit gate error")
            p.add_argument("--readout-error", type=float, default=1e-2)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # µ and β on a Windows console
    cfg = read_config(args.config, args.set)
    if args.command == "compare":
        for t in compare(cfg)["qubo_minus_other"]:
            print(f"  {t['scene']}: qubo - {t['versus']}: {t['delta_OA']:+.2f} OA, Holm p = {t['p_holm']:.3g}")
    elif args.command == "audit":
        if args.method == "own":
            leakage_audit(cfg)
        else:
            published_audit(cfg, args.method, args.runs, read_pairs(args.method_set))
    elif args.command == "transfer":
        transfer(cfg)
    elif args.command == "qaoa":
        qaoa_study(cfg, args.model, args.shots, args.episodes,
                   noise=NoiseModel(args.gate_error, args.readout_error), trajectories=args.trajectories)
    elif args.command == "solvers":
        solver_map(cfg, args.model, n_episodes=args.episodes, qaoa_depth=args.depth)
    else:
        interpret(cfg, args.model)
    print(f"Results are in {cfg.out_dir}")


if __name__ == "__main__":
    main()
