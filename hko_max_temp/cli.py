from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .api import (
    backtest,
    build_snapshots,
    predict,
    predict_with_verification,
    read_snapshot_table,
    train_models,
)
from .features import DEFAULT_CUTOFFS


def _cutoffs(value: str) -> tuple[str, ...]:
    values = tuple(item.strip().zfill(4) for item in value.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("At least one cutoff is required")
    return values


def _edges(value: str) -> list[float]:
    try:
        return [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hko-max-temp",
        description="HKO rolling daily maximum-temperature forecasting",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="Build normalized observations and snapshot features")
    build.add_argument("--data-root", default=".")
    build.add_argument("--output-dir", default="outputs")
    build.add_argument("--cutoffs", type=_cutoffs, default=DEFAULT_CUTOFFS)
    build.add_argument("--no-normalized", action="store_true")

    bt = sub.add_parser("backtest", help="Run monthly expanding-window backtests")
    bt.add_argument("--snapshots", default="outputs/snapshots.csv.gz")
    bt.add_argument("--output-dir", default="outputs")

    train = sub.add_parser("train", help="Train deployable core and rain-candidate models")
    train.add_argument("--snapshots", default="outputs/snapshots.csv.gz")
    train.add_argument("--backtest-predictions", default="outputs/backtest_predictions.csv.gz")
    train.add_argument("--rain-gate", default="outputs/rain_gate.json")
    train.add_argument("--model-dir", default="outputs/models")

    pred = sub.add_parser("predict", help="Predict one date/cutoff from a snapshot table")
    pred.add_argument("--snapshots", default="outputs/snapshots.csv.gz")
    pred.add_argument("--model-dir", default="outputs/models")
    pred.add_argument("--date", help="YYYY-MM-DD; defaults to the latest snapshot date")
    pred.add_argument("--cutoff", default="1330")
    pred.add_argument("--bin-edges", type=_edges)
    pred.add_argument("--output")

    verify = sub.add_parser(
        "predict-verify",
        help="Predict one historical snapshot and compare it with official/actual maximum",
    )
    verify.add_argument("--snapshots", default="outputs/snapshots.csv.gz")
    verify.add_argument("--model-dir", default="outputs/models")
    verify.add_argument("--date", help="YYYY-MM-DD; defaults to the latest snapshot date")
    verify.add_argument("--cutoff", default="1330")
    verify.add_argument("--bin-edges", type=_edges)
    verify.add_argument("--output")

    run = sub.add_parser("run-all", help="Build data, backtest, train, and emit latest predictions")
    run.add_argument("--data-root", default=".")
    run.add_argument("--output-dir", default="outputs")
    run.add_argument("--cutoffs", type=_cutoffs, default=DEFAULT_CUTOFFS)
    run.add_argument("--no-normalized", action="store_true")
    return parser


def _prediction_row(snapshots, date: str | None, cutoff: str):
    cutoff = str(cutoff).zfill(4)
    subset = snapshots[snapshots["cutoff"].astype(str).str.zfill(4) == cutoff]
    if date:
        try:
            requested_date = pd.Timestamp(date).date()
        except (TypeError, ValueError) as error:
            raise SystemExit(
                f"Invalid date {date!r}; use a calendar date such as 2025-07-14"
            ) from error
        subset = subset[subset["date"].dt.date == requested_date]
    else:
        subset = subset[subset["date"] == subset["date"].max()]
    if subset.empty:
        raise SystemExit(f"No snapshot found for date={date or 'latest'}, cutoff={cutoff}")
    return subset.iloc[-1]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "build":
        print("Loading raw data and building snapshot features...", flush=True)
        snapshots = build_snapshots(
            args.data_root,
            args.cutoffs,
            output_dir=args.output_dir,
            write_normalized=not args.no_normalized,
        )
        print(f"Built {len(snapshots):,} snapshot rows in {args.output_dir}")
        return 0

    if args.command == "backtest":
        print("Running monthly expanding-window backtests...", flush=True)
        result = backtest(args.snapshots, output_dir=args.output_dir)
        core = result.metrics[
            (result.metrics["variant"] == "core") & (result.metrics["model_kind"] == "hgb")
        ]
        print(core[["cutoff", "mae", "within_0_5", "interval_80_coverage"]].to_string(index=False))
        return 0

    if args.command == "train":
        print("Training final models and quantile estimators...", flush=True)
        manifest = train_models(
            args.snapshots,
            output_dir=args.model_dir,
            backtest_predictions=args.backtest_predictions,
            rain_gate=args.rain_gate,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    if args.command in {"predict", "predict-verify"}:
        snapshots = read_snapshot_table(args.snapshots)
        row = _prediction_row(snapshots, args.date, args.cutoff)
        if args.command == "predict":
            text = predict(
                row,
                model_dir=args.model_dir,
                bin_edges=args.bin_edges,
            ).to_json()
            stdout_text = text
        else:
            result = predict_with_verification(
                row,
                model_dir=args.model_dir,
                bin_edges=args.bin_edges,
            )
            text = json.dumps(result, ensure_ascii=False, indent=2)
            # Windows conda-run can corrupt captured non-ASCII stdout before
            # printing it through a GBK parent process. Keep the saved file
            # human-readable UTF-8, but make terminal output transport-safe.
            stdout_text = json.dumps(result, ensure_ascii=True, indent=2)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(stdout_text)
        return 0

    if args.command == "run-all":
        output = Path(args.output_dir)
        print("[1/4] Building observations and snapshot features...", flush=True)
        snapshots = build_snapshots(
            args.data_root,
            args.cutoffs,
            output_dir=output,
            write_normalized=not args.no_normalized,
        )
        print("[2/4] Running monthly expanding-window backtests...", flush=True)
        result = backtest(snapshots, output_dir=output)
        print("[3/4] Training final models...", flush=True)
        train_models(
            snapshots,
            output_dir=output / "models",
            backtest_predictions=result.predictions,
            rain_gate=result.rain_gate,
        )
        print("[4/4] Writing latest-date prediction examples...", flush=True)
        latest = snapshots["date"].max()
        records = []
        for cutoff in args.cutoffs:
            row = snapshots[
                (snapshots["date"] == latest)
                & (snapshots["cutoff"].astype(str).str.zfill(4) == cutoff)
            ].iloc[0]
            records.append(predict(row, model_dir=output / "models").to_dict())
        (output / "latest_predictions.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Complete. Outputs are in {output.resolve()}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
