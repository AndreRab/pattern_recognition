from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Oxford-IIIT Pet · lab 4b (petseg)")
    parser.add_argument(
        "step",
        choices=("download", "sizes", "tune", "finetune", "evaluate", "timing", "figures", "all"),
    )
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--models",
        default="deeplab,unet,yolo,unet_voc",
        help="comma-separated: deeplab,unet,yolo,unet_voc",
    )
    parser.add_argument("--epochs", type=int, default=None, help="override training epochs (finetune)")
    args = parser.parse_args(argv)

    from petseg.runtime import apply_cli_flags

    apply_cli_flags(
        retrain=args.retrain,
        recompute=args.recompute,
        device=args.device,
        epochs=args.epochs,
    )
    models = {m.strip() for m in args.models.split(",") if m.strip()}

    steps = {
        "download": lambda: _download(),
        "sizes": lambda: _sizes(args.device),
        "tune": lambda: _tune(models, args.device),
        "finetune": lambda: _finetune(models, args.device),
        "evaluate": lambda: _evaluate(models, args.device),
        "timing": lambda: _timing(models, args.device),
        "figures": lambda: _figures(models, args.device),
    }

    if args.step == "all":
        for name in ("download", "sizes", "tune", "finetune", "tune", "evaluate", "timing", "figures"):
            print(f"\n=== {name} ===", flush=True)
            if name == "tune" and steps:
                _tune(models, args.device)
            elif name == "download":
                _download()
            elif name == "sizes":
                _sizes(args.device)
            elif name == "finetune":
                _finetune(models, args.device)
            elif name == "evaluate":
                _evaluate(models, args.device)
            elif name == "timing":
                _timing(models, args.device)
            elif name == "figures":
                _figures(models, args.device)
        return 0

    steps[args.step]()
    return 0


def _download() -> None:
    from download_dataset import ensure_dataset

    ensure_dataset()


def _sizes(device: str) -> None:
    from petseg.model_size import run_sizes

    run_sizes(device)


def _tune(models: set[str], device: str) -> None:
    from petseg.tune import run_tune

    run_tune(models, device)


def _finetune(models: set[str], device: str) -> None:
    from petseg.finetune import run_finetune

    run_finetune(models, device)


def _evaluate(models: set[str], device: str) -> None:
    from petseg.evaluate import run_evaluate

    run_evaluate(models, device)


def _timing(models: set[str], device: str) -> None:
    from petseg.timing import run_timing

    run_timing(models, device)


def _figures(models: set[str], device: str) -> None:
    from petseg.figures import run_figures

    run_figures(models, device)


if __name__ == "__main__":
    sys.exit(main())