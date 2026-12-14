"""Acoustic rain gauge research CLI.

    python -m raingauge collect   [--hours 24] [--no-davis] [--infer --run RUN]
    python -m raingauge prepare   --session data/<session> [--session ...] --out datasets/NAME
    python -m raingauge train     --dataset datasets/NAME [--feature mfcc --model lstm --epochs 30]
    python -m raingauge infer     --audio-dir DIR | --live   [--run RUN | --weights FILE]
    python -m raingauge evaluate  --run RUN [--dataset datasets/OTHER]
    python -m raingauge evaluate  --estimates estimates.csv --labels davis_label.csv
    python -m raingauge benchmark --dataset datasets/NAME [--only logmel_ds_cnn,logmel_tcn --epochs 10]
    python -m raingauge profile   --run RUN      (export model.tflite, size and latency)

Global options go before the command: --config FILE, --set section.key=value, --log-level.
"""
from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from datetime import datetime
from pathlib import Path

from .config import load_config, merged, resolve, timestamp_name
from .logs import configure_logging

logger = logging.getLogger("raingauge")


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser with one sub-command per stage.

    Returns:
        The configured parser.
    """
    p = argparse.ArgumentParser(prog="python -m raingauge", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, help="config YAML (default config/config.yaml)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set train.epochs=5 (repeatable)")
    p.add_argument("--log-level", help="DEBUG, INFO, WARNING (default $LOG_LEVEL or INFO)")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")

    def model_args(sp):
        """Adds the mutually exclusive ``--run`` / ``--weights`` options.

        Args:
            sp: Sub-command parser to add the options to.
        """
        g = sp.add_mutually_exclusive_group()
        g.add_argument("--run", help="trained run folder (runs/...)")
        g.add_argument("--weights", help="weight file; uses infer.feature / infer.model from config")

    c = sub.add_parser("collect", help="record audio + Davis labels on the Raspberry Pi")
    c.add_argument("--hours", type=float, help="session length (default collect.hours)")
    c.add_argument("--session", type=Path, help="session folder (default data/<timestamp>)")
    c.add_argument("--no-davis", action="store_true", help="record audio only")
    c.add_argument("--infer", action="store_true", help="also log live model estimates")
    model_args(c)

    pr = sub.add_parser("prepare", help="build a training dataset from clips + labels")
    pr.add_argument("--session", type=Path, action="append", default=[],
                    help="collect session folder with wav/ and davis_label.csv (repeatable)")
    pr.add_argument("--audio-dir", type=Path, action="append", default=[], help="extra wav folder (repeatable)")
    pr.add_argument("--labels", type=Path, action="append", default=[], help="extra label CSV (repeatable)")
    pr.add_argument("--out", type=Path, help="output folder (default datasets/<timestamp>)")

    t = sub.add_parser("train", help="train a model on a prepared dataset")
    t.add_argument("--dataset", required=True, type=Path)
    t.add_argument("--feature", help="stft | mfcc | chroma | logmel (default train.feature)")
    t.add_argument("--model", help="cnn_lstm | lstm | ds_cnn | ds_cnn_attn | tcn | crnn_small | "
                                   "segment_cnn (default train.model)")
    t.add_argument("--epochs", type=int)
    t.add_argument("--batch-size", type=int)
    t.add_argument("--run-dir", type=Path, help="output folder (default runs/<timestamp>_<feature>_<model>)")
    t.add_argument("--no-eval", action="store_true", help="skip test-set evaluation after training")
    t.add_argument("--no-profile", action="store_true", help="skip TFLite export and latency measurement")

    i = sub.add_parser("infer", help="test inference on recorded clips or live audio")
    src = i.add_mutually_exclusive_group(required=True)
    src.add_argument("--audio-dir", type=Path, help="folder of timestamp-named wav clips")
    src.add_argument("--live", action="store_true", help="record from the microphone")
    i.add_argument("--hours", type=float, help="live: stop after this long")
    i.add_argument("--out", type=Path, help="estimates CSV (default logs/estimates_<timestamp>.csv)")
    model_args(i)

    e = sub.add_parser("evaluate", help="metrics for a run, or estimates vs Davis labels")
    e.add_argument("--run", help="evaluate this run (its test split unless --dataset)")
    e.add_argument("--dataset", help="evaluate on every window of this prepared dataset")
    e.add_argument("--estimates", type=Path, help="estimates CSV from infer / collect --infer")
    e.add_argument("--labels", type=Path, help="Davis label CSV to compare --estimates with")
    e.add_argument("--tolerance", type=float, default=90, help="max seconds between estimate and label")
    e.add_argument("--out", type=Path, help="output folder")

    b = sub.add_parser("benchmark", help="compare feature/model combinations (benchmark.experiments)")
    b.add_argument("--dataset", required=True, type=Path)
    b.add_argument("--only", help="comma-separated experiment names")
    b.add_argument("--epochs", type=int, help="override epochs for every experiment")
    b.add_argument("--out", type=Path, help="output folder (default runs/benchmark_<timestamp>)")
    pf = sub.add_parser("profile", help="export a run to TFLite and measure size / latency")
    pf.add_argument("--run", required=True, help="trained run folder (runs/...)")
    return p


def _now() -> str:
    """Returns the current time as ``yyyy_mm_dd_hh_mm_ss`` for folder names."""
    return timestamp_name(datetime.now())[:19]


def _estimator(cfg, args):
    """Loads the estimator selected by ``--run`` or ``--weights``.

    Args:
        cfg: Loaded config.
        args: Parsed arguments with ``run`` and ``weights``.

    Returns:
        A :class:`~raingauge.estimator.RainfallEstimator`.
    """
    from .estimator import RainfallEstimator
    return RainfallEstimator.from_config(cfg, run=args.run, weights=args.weights)


def cmd_collect(cfg, args, stop):
    """Runs ``collect``: records a session, also logging to ``collect.log`` in it.

    Args:
        cfg: Loaded config, with ``--set`` overrides applied.
        args: Parsed command-line arguments.
        stop: Event that ends long-running loops when set.
    """
    from .collect import collect, new_session_dir

    est = _estimator(cfg, args) if args.infer else None
    session = resolve(args.session) if args.session else new_session_dir(cfg)
    session.mkdir(parents=True, exist_ok=True)
    configure_logging(args.log_level, log_file=session / "collect.log")
    collect(cfg, session, args.hours, davis=not args.no_davis, estimator=est, stop=stop)


def cmd_prepare(cfg, args, stop):
    """Runs ``prepare``: builds a dataset from sessions or audio/label folders.

    Args:
        cfg: Loaded config, with ``--set`` overrides applied.
        args: Parsed command-line arguments.
        stop: Event that ends long-running loops when set.

    Raises:
        SystemExit: If no audio or no labels are given.
    """
    from .collect import LABEL_FILE
    from .dataset import prepare

    audio_dirs = [resolve(s) / "wav" for s in args.session] + [resolve(d) for d in args.audio_dir]
    labels = [resolve(s) / LABEL_FILE for s in args.session] + [resolve(f) for f in args.labels]
    if not audio_dirs or not labels:
        raise SystemExit("prepare needs --session, or both --audio-dir and --labels")
    out = args.out or Path(cfg["paths"]["datasets_dir"]) / _now()
    prepare(audio_dirs, labels, out, cfg)


def cmd_train(cfg, args, stop):
    """Runs ``train`` with the CLI options overriding the ``train`` section.

    Args:
        cfg: Loaded config, with ``--set`` overrides applied.
        args: Parsed command-line arguments.
        stop: Event that ends long-running loops when set.
    """
    from .train import train

    cfg = merged(cfg, "train", feature=args.feature, model=args.model, epochs=args.epochs,
                 batch_size=args.batch_size)
    train(cfg, args.dataset, args.run_dir, evaluate=not args.no_eval, profile=not args.no_profile)


def cmd_infer(cfg, args, stop):
    """Runs ``infer`` on a folder of clips or live from the microphone.

    Args:
        cfg: Loaded config, with ``--set`` overrides applied.
        args: Parsed command-line arguments.
        stop: Event that ends long-running loops when set.
    """
    from .infer import infer_folder, infer_live

    est = _estimator(cfg, args)
    out = resolve(args.out) if args.out else resolve(cfg["paths"]["logs_dir"]) / f"estimates_{_now()}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.live:
        infer_live(cfg, est, out, args.hours, stop)
    else:
        infer_folder(est, resolve(args.audio_dir), out, cfg["audio"]["clip_sec"], cfg["window_sec"])


def cmd_evaluate(cfg, args, stop):
    """Runs ``evaluate`` for a run, or for estimates against Davis labels.

    Args:
        cfg: Loaded config, with ``--set`` overrides applied.
        args: Parsed command-line arguments.
        stop: Event that ends long-running loops when set.

    Raises:
        SystemExit: If neither ``--run`` nor ``--estimates`` with ``--labels`` is given.
    """
    from .evaluate import compare_with_labels, evaluate_run

    if args.run:
        evaluate_run(args.run, args.dataset, args.out)
    elif args.estimates and args.labels:
        compare_with_labels(resolve(args.estimates), resolve(args.labels), args.tolerance, args.out)
    else:
        raise SystemExit("evaluate needs --run, or both --estimates and --labels")


def cmd_benchmark(cfg, args, stop):
    """Runs ``benchmark`` over the configured experiments.

    Args:
        cfg: Loaded config, with ``--set`` overrides applied.
        args: Parsed command-line arguments.
        stop: Event that ends long-running loops when set.
    """
    from .benchmark import benchmark

    if args.epochs:
        cfg = merged(cfg, "train", epochs=args.epochs)
    only = [s.strip() for s in args.only.split(",")] if args.only else None
    benchmark(cfg, args.dataset, only, args.out)


def cmd_profile(cfg, args, stop):
    """Runs ``profile``: exports ``model.tflite`` and writes ``efficiency.json``.

    Args:
        cfg: Loaded config, with ``--set`` overrides applied.
        args: Parsed command-line arguments.
        stop: Event that ends long-running loops when set.
    """
    from .edge import profile_run

    profile_run(args.run)


COMMANDS = {"collect": cmd_collect, "prepare": cmd_prepare, "train": cmd_train,
            "infer": cmd_infer, "evaluate": cmd_evaluate, "benchmark": cmd_benchmark,
            "profile": cmd_profile}


def _raise_interrupt(signum, frame):
    """SIGTERM handler that raises ``KeyboardInterrupt`` so cleanup code runs.

    Args:
        signum: Signal number.
        frame: Current stack frame.

    Raises:
        KeyboardInterrupt: Always.
    """
    raise KeyboardInterrupt


def main(argv=None) -> int:
    """Parses arguments, loads the config and runs the selected command.

    Args:
        argv: Arguments without the program name; defaults to ``sys.argv[1:]``.

    Returns:
        Exit code: 0 on success, 130 if interrupted.
    """
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    cfg = load_config(args.config, args.overrides)

    stop = threading.Event()  # lets callers embedding main() stop collect / live inference
    if threading.current_thread() is threading.main_thread():
        # Treat SIGTERM (`kill`) like Ctrl+C so recorders and GPIO are cleaned up.
        signal.signal(signal.SIGTERM, _raise_interrupt)
    try:
        COMMANDS[args.command](cfg, args, stop)
    except KeyboardInterrupt:
        logger.info("Interrupted")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
