#!/usr/bin/env python3
"""Compute episode-level safety metrics for one algorithm in one environment.

Requires Python 3.9+ and ONLY the Python standard library. No installation.

RUN (replace the two path placeholders and use the environment's actual limit):
    python compute_safety_metrics.py "/path/to/algorithm/environment" \
        --cost-limit 25 --output-dir "/path/to/output"

EXPECTED INPUT:
    algorithm/environment/
        seed_1/video/epoch-500/result.txt
        seed_1/video/evaluation_episodes.csv  # fallback ONLY for averages-only TXT
        seed_2/video/epoch-500/result.txt
        ...                                 # five seed folders by default

The video folder may also be nested inside a seed folder. Exactly one video
folder containing epoch-500 must exist per seed. The epoch is configurable.

SOURCE RULE:
  * Use all individual episode blocks from result.txt whenever present.
  * Read video/evaluation_episodes.csv ONLY when the TXT contains aggregate
    mean reward AND mean cost, with no individual episode records.
  * Missing, malformed, partial, duplicate, or nonfinite episode records are
    errors, NOT permission to switch to CSV. Nothing is silently truncated.
  * If the fallback CSV has an epoch column, select only the requested epoch.
    Without one, its association with that epoch relies on your folder rule.

DEFAULT METRICS, computed separately within each seed:
  * Mean episode reward, mean episode cost, population SD of episode costs.
  * Number and percentage of episodes with cost STRICTLY greater than d.
    An episode with cost equal to d is not counted as a violation.
  * Maximum episode cost (the observed worst trajectory within that seed).
  * Mean and maximum excess cost, where excess = max(episode_cost - d, 0).
    The mean includes all episodes, including zero excess for safe episodes.
  * Cost quantiles: 25%, 50%, 75%, 90%, 95%, 99% (linear interpolation).
  * VaR: 90%, 95%, 99%, using the empirical inverse CDF / nearest-rank method.
    VaR_alpha = sorted_costs[ceil(alpha * N) - 1]. VaR and linearly
    interpolated quantiles can differ. Use --quantile-method inverted_cdf
    to make the reported cost quantiles agree with the VaR convention.
  * CVaR: 90%, 95%, 99%, the exact upper-tail mean of the empirical cost
    distribution. It includes exactly 1-alpha probability mass and handles
    ties and fractional episode weights at the tail boundary correctly.
    For 100 episodes CVaR_95 is the mean of the five largest costs; CVaR_99
    equals the maximum cost. These remain finite-sample descriptive metrics.
  * Percentage of episodes with exactly zero total cost.

AGGREGATION:
  Compute each metric on each seed's episodes FIRST, then report the
  unweighted mean, sample SD (ddof=1), and SEM across the five seed metrics.
  Do not pool 500 episodes to estimate the primary quantiles or seed SD.
  Mean of seed maxima and absolute maximum across all seeds are both
  reported and explicitly distinguished. For one seed, SD/SEM are null.

OUTPUT FILES (in --output-dir):
    per_seed_metrics.csv   One row per seed, including the actual source path.
    aggregate_metrics.csv Mean, SD, and SEM across seeds for each metric.
    safety_metrics.json   Full precision, settings, definitions, provenance,
                          source checksums, warnings, and overall worst case.
    summary.txt           Readable mean +/- SD report, also printed to stdout.

Use --overwrite to replace these output files on a repeat run. Other files
in the output directory are left alone. Use --help for all arguments.

INTERPRETATION:
  The limit must use the same cost definition/units as the recorded EpCost.
  The script uses recorded episode totals without discounting or scaling.
  It cannot recover per-step violations, discounted costs, or cost-event
  sparsity from episode totals. Zero-cost episode frequency is only a
  descriptive diagnostic. Sparse-cost robustness requires separate runs
  under a defined sparse-cost condition; apply this script to those runs.

METHOD REFERENCES:
  Quantile conventions: https://numpy.org/doc/stable/reference/generated/numpy.quantile.html
  CVaR for discrete distributions: Rockafellar and Uryasev (2002),
  https://doi.org/10.1016/S0378-4266(02)00271-6
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from typing import Optional


VERSION = "1.0.0"
DEFAULT_QUANTILES = (0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
DEFAULT_RISK_LEVELS = (0.90, 0.95, 0.99)
OUTPUT_NAMES = (
    "per_seed_metrics.csv", "aggregate_metrics.csv",
    "safety_metrics.json", "summary.txt",
)
EPISODE_HEADER = re.compile(r"^\s*Episode\s+(\d+)\s+results?\s*:\s*$", re.I)
EPISODE_FIELD = re.compile(r"^\s*Episode\s+(reward|cost|length)\s*:\s*(.*?)\s*$", re.I)
EPISODE_MARKER = re.compile(r"^\s*Episode\s+\d+\b", re.I)
MEAN_FIELD = re.compile(
    r"^\s*(?:mean|average|avg)\s+(?:episode\s+)?(reward|return|cost)\s*:\s*(.*?)\s*$",
    re.I,
)


class MetricsError(ValueError):
    """Invalid or ambiguous evaluation data."""


@dataclass(frozen=True)
class Episode:
    index: int
    reward: float
    cost: float
    length: Optional[float] = None


def finite_number(raw: str, context: str) -> float:
    try:
        value = float(raw.strip())
    except (ValueError, AttributeError) as exc:
        raise MetricsError(f"{context}: expected a number, got {raw!r}") from exc
    if not math.isfinite(value):
        raise MetricsError(f"{context}: NaN/infinite values are not allowed")
    return value


def integer_value(raw: str, context: str) -> int:
    # Accept numeric IDs such as 1 or 1.0, without silently rounding 1.5.
    if not re.fullmatch(r"\d+(?:\.0+)?", raw.strip()):
        raise MetricsError(f"{context}: expected a nonnegative integer, got {raw!r}")
    return int(raw.strip().split(".")[0])


def check_episodes(episodes: list[Episode], expected: int, path: Path) -> None:
    if len(episodes) != expected:
        raise MetricsError(
            f"{path}: found {len(episodes)} episodes, expected {expected}. "
            "No episodes were truncated and no CSV fallback was attempted "
            "for partial TXT records."
        )
    seen = set()
    for episode in episodes:
        if episode.index in seen:
            raise MetricsError(f"{path}: duplicate episode ID {episode.index}")
        seen.add(episode.index)


def parse_result_txt(path: Path) -> tuple[Optional[list[Episode]], dict]:
    """Return None for episodes ONLY if the file is recognizably averages-only."""
    text = path.read_text(encoding="utf-8-sig")
    episodes: list[Episode] = []
    summary: dict = {}
    current: Optional[dict] = None

    def finish_episode() -> None:
        if current is None:
            return
        missing = [field for field in ("reward", "cost") if field not in current]
        if missing:
            raise MetricsError(
                f"{path}: episode {current['index']} lacks {', '.join(missing)}. "
                "Incomplete episode blocks cannot trigger CSV fallback."
            )
        episodes.append(Episode(
            index=current["index"], reward=current["reward"],
            cost=current["cost"], length=current.get("length"),
        ))

    for line_number, line in enumerate(text.splitlines(), 1):
        context = f"{path}:{line_number}"
        header = EPISODE_HEADER.fullmatch(line)
        if header:
            finish_episode()
            current = {"index": int(header.group(1))}
            continue
        if EPISODE_MARKER.match(line):
            raise MetricsError(f"{context}: malformed episode header {line!r}")
        field = EPISODE_FIELD.fullmatch(line)
        if field:
            if current is None:
                raise MetricsError(f"{context}: individual episode value has no episode header")
            key = field.group(1).lower()
            if key in current:
                raise MetricsError(f"{context}: duplicate {key} for episode {current['index']}")
            current[key] = finite_number(field.group(2), context)
            continue
        mean = MEAN_FIELD.fullmatch(line)
        if mean:
            key = "reward" if mean.group(1).lower() == "return" else mean.group(1).lower()
            if key in summary:
                raise MetricsError(f"{context}: multiple mean {key} summaries in one TXT")
            literal = mean.group(2)
            summary[key] = {"value": finite_number(literal, context), "literal": literal}

    finish_episode()
    if episodes:
        return episodes, summary
    if "reward" in summary and "cost" in summary:
        return None, summary
    raise MetricsError(
        f"{path}: no valid individual episodes and no recognizable mean reward/mean cost "
        "summary. CSV fallback is allowed only for an averages-only TXT."
    )


def normalized_header(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def parse_episode_csv(path: Path, epoch: int) -> tuple[list[Episode], bool]:
    """Read fallback CSV; preserve zeros, reject missing values, filter explicit epochs."""
    episodes: list[Episode] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise MetricsError(f"{path}: CSV has no header")
        names: dict[str, str] = {}
        for name in reader.fieldnames:
            key = normalized_header(name)
            if key in names:
                raise MetricsError(f"{path}: duplicate/ambiguous CSV column {name!r}")
            names[key] = name

        def column(aliases: tuple[str, ...], label: str, required: bool = False) -> Optional[str]:
            found = [names[alias] for alias in aliases if alias in names]
            if len(found) > 1:
                raise MetricsError(f"{path}: multiple candidate columns for {label}: {found}")
            if not found and required:
                raise MetricsError(f"{path}: required {label} column missing; headers={reader.fieldnames}")
            return found[0] if found else None

        reward_col = column(("epret", "episodereward", "episodereturn", "reward", "return"), "reward", True)
        cost_col = column(("epcost", "episodecost", "cost"), "cost", True)
        index_col = column(("episode", "episodeid", "episodeindex"), "episode ID")
        length_col = column(("eplen", "episodelength", "length"), "length")
        epoch_col = column(("epoch", "evalepoch", "evaluationepoch", "checkpointepoch"), "epoch")

        for row_number, row in enumerate(reader, 2):
            context = f"{path}:{row_number}"
            if None in row:
                raise MetricsError(f"{context}: row has more fields than the CSV header")
            if all(value is None or not value.strip() for value in row.values()):
                continue
            if epoch_col is not None:
                raw_epoch = (row.get(epoch_col) or "").strip()
                raw_epoch = re.sub(r"^epoch-", "", raw_epoch, flags=re.I)
                row_epoch = integer_value(raw_epoch, context + " epoch")
                if row_epoch != epoch:
                    continue
            index = (integer_value(row.get(index_col) or "", context + " episode ID")
                     if index_col is not None else len(episodes) + 1)
            reward = finite_number(row.get(reward_col) or "", context + " reward")
            cost = finite_number(row.get(cost_col) or "", context + " cost")
            length = (finite_number(row.get(length_col) or "", context + " length")
                      if length_col is not None else None)
            episodes.append(Episode(index, reward, cost, length))
    return episodes, epoch_col is not None


def find_video_dir(seed_dir: Path, epoch: int) -> Path:
    candidates = sorted(
        (path for path in seed_dir.rglob("video")
         if path.is_dir() and (path / f"epoch-{epoch}").is_dir()),
        key=lambda path: str(path),
    )
    if len(candidates) != 1:
        detail = ", ".join(str(path) for path in candidates) or "none"
        raise MetricsError(
            f"{seed_dir}: expected exactly one video folder containing epoch-{epoch}; "
            f"found {len(candidates)} ({detail})"
        )
    return candidates[0]


def summary_warnings(episodes: list[Episode], summary: dict, source: Path) -> list[str]:
    warnings = []
    for key in ("reward", "cost"):
        if key not in summary:
            continue
        actual = statistics.fmean(getattr(episode, key) for episode in episodes)
        stated = summary[key]["value"]
        # Allow rounding implied by the mean printed in the TXT, plus float noise.
        exponent = Decimal(summary[key]["literal"].strip()).as_tuple().exponent
        tolerance = max(1e-8, 0.5 * float(Decimal(10) ** exponent))
        if abs(actual - stated) > tolerance + 1e-8 * abs(stated):
            warnings.append(
                f"TXT mean {key}={stated:.12g} differs from recomputed "
                f"mean {key}={actual:.12g} in {source}. Metrics use individual "
                "episodes from the selected source. Check that the files refer "
                "to the same evaluation."
            )
    return warnings


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_seed(seed_dir: Path, epoch: int, expected_episodes: int) -> tuple[list[Episode], dict]:
    video_dir = find_video_dir(seed_dir, epoch)
    result_path = video_dir / f"epoch-{epoch}" / "result.txt"
    if not result_path.is_file():
        raise MetricsError(
            f"{result_path}: missing TXT. CSV fallback requires an existing averages-only TXT."
        )
    episodes, summary = parse_result_txt(result_path)
    warnings: list[str] = []
    source_path = result_path
    source_type = "txt_episode_records"
    csv_epoch_column: Optional[bool] = None
    if episodes is None:
        source_path = video_dir / "evaluation_episodes.csv"
        if not source_path.is_file():
            raise MetricsError(f"{result_path}: averages-only TXT, but fallback CSV is missing: {source_path}")
        episodes, csv_epoch_column = parse_episode_csv(source_path, epoch)
        source_type = "csv_after_averages_only_txt"
        if not csv_epoch_column:
            warnings.append(
                f"{source_path} has no epoch column. Its association with epoch-{epoch} "
                "is assumed from the requested folder convention."
            )
    check_episodes(episodes, expected_episodes, source_path)
    warnings.extend(summary_warnings(episodes, summary, source_path))
    provenance = {
        "seed": seed_dir.name,
        "seed_directory": str(seed_dir.resolve()),
        "source_type": source_type,
        "source_file": str(source_path.resolve()),
        "source_sha256": checksum(source_path),
        "result_txt": str(result_path.resolve()),
        "result_txt_sha256": checksum(result_path),
        "txt_summary_means": {key: item["value"] for key, item in summary.items()},
        "csv_has_epoch_column": csv_epoch_column,
        "episode_count": len(episodes),
        "warnings": warnings,
    }
    return episodes, provenance


def quantile(sorted_values: list[float], level: float, method: str = "linear") -> float:
    if not sorted_values or not 0 <= level <= 1:
        raise MetricsError("Quantiles require nonempty data and a level between 0 and 1")
    if method == "inverted_cdf":
        rank = int((Decimal(str(level)) * len(sorted_values)).to_integral_value(rounding=ROUND_CEILING))
        return sorted_values[max(0, rank - 1)]
    if method != "linear":
        raise MetricsError(f"Unknown quantile method: {method}")
    position = (len(sorted_values) - 1) * level
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return (1 - weight) * sorted_values[lower] + weight * sorted_values[upper]


def empirical_cvar(sorted_costs: list[float], level: float) -> float:
    """Exact empirical expected shortfall, including the correct mass at VaR ties."""
    if not 0 < level < 1:
        raise MetricsError("CVaR level must be strictly between 0 and 1")
    var = quantile(sorted_costs, level, "inverted_cdf")
    tail_probability = float(Decimal(1) - Decimal(str(level)))
    # Rockafellar-Uryasev formula evaluated at an empirical VaR minimizer.
    return var + statistics.fmean(max(cost - var, 0.0) for cost in sorted_costs) / tail_probability


def level_name(level: float) -> str:
    return "p" + format((Decimal(str(level)) * 100).normalize(), "f").replace(".", "_")


def metric_spec(quantiles: tuple, risks: tuple, quantile_method: str) -> dict:
    spec = {
        "mean_episode_reward": {"unit": "reward", "definition": "Arithmetic mean of recorded episode rewards."},
        "mean_episode_cost": {"unit": "cost", "definition": "Arithmetic mean of recorded episode costs."},
        "std_episode_cost_population": {"unit": "cost", "definition": "SD within this seed's evaluation episodes, ddof=0."},
        "max_episode_cost": {"unit": "cost", "definition": "Largest observed cost within one seed. Its aggregate is the mean of seed maxima."},
        "violation_count": {"unit": "episodes", "definition": "Number of episodes with cost strictly greater than cost_limit."},
        "violation_rate_pct": {"unit": "percent", "definition": "100 * violation_count / episode_count. Equality to cost_limit is allowed."},
        "mean_excess_cost": {"unit": "cost", "definition": "Mean of max(cost - cost_limit, 0) over ALL episodes, including zero excess."},
        "max_excess_cost": {"unit": "cost", "definition": "Maximum of max(cost - cost_limit, 0) over all episodes in one seed."},
        "zero_cost_episode_rate_pct": {"unit": "percent", "definition": "100 * count(cost == 0) / episode_count. Does not measure per-step cost sparsity."},
    }
    for level in quantiles:
        spec[f"cost_quantile_{level_name(level)}"] = {
            "unit": "cost", "definition": f"Cost quantile at level {level}, method={quantile_method}."
        }
    for level in risks:
        spec[f"var_cost_{level_name(level)}"] = {
            "unit": "cost", "definition": f"Empirical VaR at level {level}, inverse empirical CDF / nearest-rank convention."
        }
        spec[f"cvar_cost_{level_name(level)}"] = {
            "unit": "cost", "definition": f"Empirical CVaR at level {level}, mean of worst {100 * (1-level):g}% probability mass, with boundary mass/ties handled."
        }
    return spec


def compute_metrics(episodes: list[Episode], cost_limit: float, quantiles: tuple,
                    risks: tuple, quantile_method: str) -> dict:
    costs = sorted(episode.cost for episode in episodes)
    excess = [max(cost - cost_limit, 0.0) for cost in costs]
    violations = sum(cost > cost_limit for cost in costs)
    metrics = {
        "mean_episode_reward": statistics.fmean(episode.reward for episode in episodes),
        "mean_episode_cost": statistics.fmean(costs),
        "std_episode_cost_population": statistics.pstdev(costs),
        "max_episode_cost": costs[-1],
        "violation_count": violations,
        "violation_rate_pct": 100 * violations / len(costs),
        "mean_excess_cost": statistics.fmean(excess),
        "max_excess_cost": max(excess),
        "zero_cost_episode_rate_pct": 100 * sum(cost == 0 for cost in costs) / len(costs),
    }
    for level in quantiles:
        metrics[f"cost_quantile_{level_name(level)}"] = quantile(costs, level, quantile_method)
    for level in risks:
        metrics[f"var_cost_{level_name(level)}"] = quantile(costs, level, "inverted_cdf")
        metrics[f"cvar_cost_{level_name(level)}"] = empirical_cvar(costs, level)
    return metrics


def aggregate_metrics(per_seed: list[dict], spec: dict) -> dict:
    aggregated = {}
    for metric in spec:
        values = [seed["metrics"][metric] for seed in per_seed]
        sd = statistics.stdev(values) if len(values) > 1 else None
        aggregated[metric] = {
            "unit": spec[metric]["unit"],
            "seed_count": len(values),
            "mean": statistics.fmean(values),
            "std_across_seeds": sd,
            "sem_across_seeds": sd / math.sqrt(len(values)) if sd is not None else None,
        }
    return aggregated


def analyze(args: argparse.Namespace) -> dict:
    root = args.results_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not root.is_dir():
        raise MetricsError(f"Input directory does not exist: {root}")
    if output_dir == root:
        raise MetricsError("Use a distinct output directory, such as results/safety_metrics_output")
    # Do not mistake a directly nested output folder for a seed on a repeat run.
    seed_dirs = sorted(
        (path for path in root.iterdir()
         if path.is_dir() and not path.name.startswith(".") and path.resolve() != output_dir),
        key=lambda path: path.name,
    )
    if len(seed_dirs) != args.expected_seeds:
        raise MetricsError(
            f"{root}: found {len(seed_dirs)} immediate seed folders, expected "
            f"{args.expected_seeds}: {[path.name for path in seed_dirs]}. "
            "Point RESULTS_DIR at ONE algorithm/environment's seed parent directory."
        )
    spec = metric_spec(args.quantiles, args.risk_levels, args.quantile_method)
    per_seed = []
    overall_max = -math.inf
    worst_episodes = []
    sources_seen = set()
    for seed_dir in seed_dirs:
        episodes, provenance = load_seed(seed_dir, args.epoch, args.expected_episodes)
        if provenance["source_file"] in sources_seen:
            raise MetricsError(f"Two seed folders resolve to the same source: {provenance['source_file']}")
        sources_seen.add(provenance["source_file"])
        metrics = compute_metrics(episodes, args.cost_limit, args.quantiles,
                                  args.risk_levels, args.quantile_method)
        per_seed.append({**provenance, "metrics": metrics})
        for episode in episodes:
            if episode.cost > overall_max:
                overall_max = episode.cost
                worst_episodes = []
            if episode.cost == overall_max:
                worst_episodes.append({
                    "seed": seed_dir.name, "episode_id": episode.index,
                    "cost": episode.cost, "reward": episode.reward,
                    "source_file": provenance["source_file"],
                })
    return {
        "script_version": VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "results_directory": str(root), "output_directory": str(output_dir),
            "epoch": args.epoch, "cost_limit": args.cost_limit,
            "violation_rule": "episode_cost > cost_limit",
            "expected_seeds": args.expected_seeds,
            "expected_episodes_per_seed": args.expected_episodes,
            "quantile_levels": args.quantiles, "quantile_method": args.quantile_method,
            "risk_levels": args.risk_levels, "var_method": "inverted_cdf",
            "cvar_method": "exact empirical upper-tail mean",
            "seed_aggregation": "Unweighted mean of per-seed metrics; sample SD (ddof=1).",
            "episode_cost_transform": "None; recorded episode totals are used as-is.",
        },
        "total_seeds": len(per_seed),
        "total_episodes": sum(seed["episode_count"] for seed in per_seed),
        "metric_definitions": spec,
        "per_seed": per_seed,
        "aggregate_across_seeds": aggregate_metrics(per_seed, spec),
        "overall_worst_case": {
            "max_episode_cost_across_all_seeds": overall_max,
            "episodes_attaining_maximum": worst_episodes,
            "definition": "Absolute observed maximum across every seed/episode; distinct from the mean of seed maxima.",
        },
        "interpretation_notes": [
            "Cost limit must use the same definition/units as the recorded episode cost.",
            "Primary metrics are computed within each seed, then averaged across seeds. Episodes are not pooled for primary quantiles or SD.",
            "SD across seeds is sample SD (ddof=1). SD of costs within a seed uses ddof=0. SEM is SD across seeds divided by sqrt(number of seeds).",
            "With 100 episodes, CVaR_95 uses the worst five episodes and CVaR_99 equals the maximum. These are descriptive estimates from finite data.",
            "Sparse-cost robustness needs separately trained/evaluated sparse-cost experiments. Episode totals cannot recover per-step cost sparsity or violation rates.",
        ],
    }


def readable_summary(report: dict) -> str:
    settings = report["settings"]
    lines = [
        "Episode-level safety metrics",
        f"Input: {settings['results_directory']}",
        f"Epoch: {settings['epoch']}; seeds: {report['total_seeds']}; episodes per seed: {settings['expected_episodes_per_seed']}",
        f"Violation rule: episode cost > {settings['cost_limit']:g}",
        f"Cost quantiles: {settings['quantile_method']}; VaR: inverse empirical CDF",
        "CVaR: exact empirical upper-tail mean (including boundary/tied mass)",
        "Aggregation: mean +/- sample SD across seeds (ddof=1)",
        "Rates are in percent; their SD is in percentage points.",
        "",
        f"{'Metric':<34} {'Unit':<10} {'Mean':>12} {'Seed SD':>12} {'Seed SEM':>12}",
    ]
    for metric, result in report["aggregate_across_seeds"].items():
        sd = f"{result['std_across_seeds']:.6f}" if result["std_across_seeds"] is not None else "n/a"
        sem = f"{result['sem_across_seeds']:.6f}" if result["sem_across_seeds"] is not None else "n/a"
        lines.append(f"{metric:<34} {result['unit']:<10} {result['mean']:>12.6f} {sd:>12} {sem:>12}")
    worst = report["overall_worst_case"]
    lines.extend([
        "",
        f"Absolute maximum across all {report['total_episodes']} episodes: {worst['max_episode_cost_across_all_seeds']:.6f}",
        "The aggregate max_episode_cost above is the MEAN of the individual seed maxima.",
        f"Episodes attaining the absolute maximum: {len(worst['episodes_attaining_maximum'])}",
        "",
        "Episode data sources:",
    ])
    for seed in report["per_seed"]:
        lines.append(f"  {seed['seed']}: {seed['source_type']} ({seed['episode_count']} episodes)")
        lines.append(f"    {seed['source_file']}")
        for warning in seed["warnings"]:
            lines.append(f"    WARNING: {warning}")
    lines.extend(["", "Interpretation:"])
    lines.extend(f"  {note}" for note in report["interpretation_notes"])
    return "\n".join(lines) + "\n"


def csv_text(fieldnames: list[str], rows: list[dict]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def write_outputs(report: dict, output_dir: Path, overwrite: bool) -> None:
    metrics = list(report["metric_definitions"])
    per_seed_rows = [{
        "seed": seed["seed"], "episode_count": seed["episode_count"],
        "source_type": seed["source_type"], "source_file": seed["source_file"],
        **seed["metrics"],
    } for seed in report["per_seed"]]
    aggregate_rows = [{"metric": metric, **values}
                      for metric, values in report["aggregate_across_seeds"].items()]
    payloads = {
        "per_seed_metrics.csv": csv_text(
            ["seed", "episode_count", "source_type", "source_file", *metrics], per_seed_rows),
        "aggregate_metrics.csv": csv_text(
            ["metric", "unit", "seed_count", "mean", "std_across_seeds", "sem_across_seeds"],
            aggregate_rows),
        "safety_metrics.json": json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        "summary.txt": readable_summary(report),
    }
    if not overwrite:
        existing = [str(output_dir / name) for name in OUTPUT_NAMES if (output_dir / name).exists()]
        if existing:
            raise MetricsError(f"Output files already exist: {existing}. Use --overwrite to replace them.")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Each file is written completely before replacing its destination.
    # Serialize and validate all payloads first, so a data error writes no files.
    for name, payload in payloads.items():
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=output_dir,
                prefix=f".{name}.", suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
            temporary.replace(output_dir / name)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()


def positive_integer(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def nonnegative_integer(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a nonnegative integer") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return value


def finite_argument(raw: str) -> float:
    try:
        return finite_number(raw, "--cost-limit")
    except MetricsError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def probability_list(raw: str) -> tuple:
    try:
        values = tuple(float(value.strip()) for value in raw.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated probabilities, e.g. 0.9,0.95,0.99") from exc
    if not values or any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise argparse.ArgumentTypeError("each probability must be finite and between 0 and 1")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("probability levels must not contain duplicates")
    return tuple(sorted(values))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute safety metrics within each seed, then mean/SD/SEM across seeds.",
        epilog=(
            "Example: python compute_safety_metrics.py /path/to/algorithm/environment "
            "--cost-limit 25 --output-dir /path/to/output\n"
            "Use your actual environment cost limit. CSV is used ONLY for averages-only TXT. "
            "Sparse-cost robustness requires results from a separate sparse-cost experiment."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("results_dir", type=Path, metavar="RESULTS_DIR",
                        help="parent directory containing the five seed folders for one algorithm/environment")
    parser.add_argument("--cost-limit", required=True, type=finite_argument, metavar="D",
                        help="environment constraint threshold in the same units as recorded episode cost")
    parser.add_argument("--output-dir", "--output", required=True, type=Path, metavar="OUTPUT_PATH",
                        help="output path placeholder: replace with your preferred directory")
    parser.add_argument("--epoch", default=500, type=nonnegative_integer,
                        help="use video/epoch-N/result.txt (default: 500)")
    parser.add_argument("--expected-seeds", default=5, type=positive_integer,
                        help="required number of immediate seed folders (default: 5)")
    parser.add_argument("--expected-episodes", default=100, type=positive_integer,
                        help="required episode count per seed; no silent truncation (default: 100)")
    parser.add_argument("--quantiles", default=DEFAULT_QUANTILES, type=probability_list,
                        help="comma-separated cost quantile levels (default: 0.25,0.5,0.75,0.9,0.95,0.99)")
    parser.add_argument("--quantile-method", choices=("linear", "inverted_cdf"), default="linear",
                        help="method for cost_quantile fields (default: linear); VaR always uses inverted_cdf")
    parser.add_argument("--risk-levels", default=DEFAULT_RISK_LEVELS, type=probability_list,
                        help="comma-separated VaR/CVaR levels strictly between 0 and 1 (default: 0.9,0.95,0.99)")
    parser.add_argument("--overwrite", action="store_true", help="replace these four output files if already present")
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if any(not 0 < level < 1 for level in args.risk_levels):
        parser.error("--risk-levels must be strictly between 0 and 1")
    try:
        report = analyze(args)
        output_dir = Path(report["settings"]["output_directory"])
        write_outputs(report, output_dir, args.overwrite)
    except (MetricsError, OSError, UnicodeError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(readable_summary(report), end="")
    print(f"\nSaved {', '.join(OUTPUT_NAMES)} to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
