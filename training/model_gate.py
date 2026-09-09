"""Compare supervised baseline/candidate reports before preparing an approved model."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import shutil
from pathlib import Path

PROTOCOL = "cast-shadow-rgb-v1"
SHA256 = re.compile(r"^[a-f0-9]{64}$")


def digest(path: str | Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def number(report: dict, path: str) -> float:
    value = report
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"Required evaluation metric is missing: {path}")
        value = value[key]
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"Evaluation metric must be finite: {path}")
    return float(value)


def compare_reports(baseline: dict, candidate: dict, *, max_clean_degradation: float = 0.0,
                    min_shadow_improvement: float = 0.01, min_critical_pixels: int = 100) -> dict:
    reasons = []
    policy = {"max_clean_degradation": max_clean_degradation, "min_shadow_improvement": min_shadow_improvement,
              "min_critical_pixels": min_critical_pixels,
              "units": "IoU/F1 fractions for semantic; metres for height MAE/RMSE",
              "consistency": "Diagnostic only; never sufficient for approval"}
    try:
        if (not all(math.isfinite(value) and value >= 0 for value in (max_clean_degradation, min_shadow_improvement))
                or min_shadow_improvement <= 0 or min_critical_pixels < 1):
            raise ValueError("Gate tolerances must be finite/nonnegative; shadow improvement must be positive")
        for report in (baseline, candidate):
            if report.get("version") != 1 or report.get("task") not in ("height", "semantic"):
                raise ValueError("Unsupported supervised evaluation report")
            if not SHA256.fullmatch(report.get("model_sha256", "")) or not SHA256.fullmatch(report.get("dataset_fingerprint", "")):
                raise ValueError("Reports must bind model and dataset content with SHA-256")
            if report.get("split") != "test":
                raise ValueError("Promotion requires a held-out test report, not training/validation selection metrics")
            if report.get("protocol", {}).get("id") != PROTOCOL:
                raise ValueError("Unreviewed shadow evaluation protocol")
            if report["protocol"].get("severities") != ["mild", "medium", "strong"]:
                raise ValueError("All three fixed shadow severities must be evaluated")
            if number(report, "coverage.tiles") < 1 or number(report, "coverage.valid_pixels") < 1:
                raise ValueError("No supervised test coverage")
        for key in ("task", "dataset_fingerprint", "split", "protocol", "coverage"):
            if baseline[key] != candidate[key]:
                raise ValueError(f"Baseline and candidate use different {key}")
        if baseline.get("evaluation") != candidate.get("evaluation"):
            raise ValueError("Baseline and candidate use different inference/evaluation settings")
        if baseline["model_sha256"] == candidate["model_sha256"]:
            raise ValueError("Candidate and baseline are the same checkpoint")

        def lower(path, allowance=0.0, gain=0.0):
            old, new = number(baseline, path), number(candidate, path)
            if old < 0 or new < 0:
                raise ValueError(f"Negative error metric: {path}")
            if new > old + allowance - gain + 1e-12:
                reasons.append(f"{path}: candidate {new:.6g}, baseline {old:.6g}; required improvement {gain}, allowance {allowance}")

        def higher(path, allowance=0.0, gain=0.0):
            old, new = number(baseline, path), number(candidate, path)
            if not 0 <= old <= 1 or not 0 <= new <= 1:
                raise ValueError(f"Semantic score is outside [0,1]: {path}")
            if new < old - allowance + gain - 1e-12:
                reasons.append(f"{path}: candidate {new:.6g}, baseline {old:.6g}; required improvement {gain}, allowance {allowance}")

        if candidate["task"] == "height":
            if baseline.get("units") != "m" or candidate.get("units") != "m":
                raise ValueError("Height promotion requires explicit metre-valued supervised errors")
            for metric in ("mae", "rmse"):
                lower(f"metrics.clean.{metric}", allowance=max_clean_degradation)
                lower(f"metrics.untouched_region.{metric}", allowance=max_clean_degradation)
                lower(f"metrics.shadow.{metric}")
                lower(f"metrics.shadow_region.{metric}", gain=min_shadow_improvement if metric == "mae" else 0)
            for severity in ("mild", "medium", "strong"):
                lower(f"by_severity.{severity}.shadow_region.mae")
            number(candidate, "metrics.consistency.mae")
        else:
            if candidate["protocol"].get("taxonomy") != "openearthmap9-to-gamus7-v1":
                raise ValueError("Semantic reports must use verified GAMUS labels, not inferred masks")
            if (candidate["protocol"].get("confidence_threshold") != 0.65
                    or candidate["protocol"].get("inference") != "RGB255-Lanczos4-longest1024-centerpad"):
                raise ValueError("Semantic reports do not match the deployed preprocessing/confidence contract")
            higher("metrics.clean.miou", allowance=max_clean_degradation)
            higher("metrics.shadow.miou")
            higher("metrics.shadow_region.miou", gain=min_shadow_improvement)
            higher("metrics.untouched_region.miou", allowance=max_clean_degradation)
            for name in ("building", "road"):
                for report in (baseline, candidate):
                    if number(report, f"metrics.clean.classes.{name}.target_pixels") < min_critical_pixels:
                        raise ValueError(f"Insufficient annotated {name} coverage")
                    if number(report, f"metrics.shadow_region.classes.{name}.target_pixels") < min_critical_pixels:
                        raise ValueError(f"Insufficient shadowed annotated {name} coverage")
                for metric in ("iou", "boundary_f1"):
                    higher(f"metrics.clean.classes.{name}.{metric}", allowance=max_clean_degradation)
                    higher(f"metrics.shadow_region.classes.{name}.{metric}", gain=min_shadow_improvement if metric == "iou" else 0)
                for severity in ("mild", "medium", "strong"):
                    higher(f"by_severity.{severity}.shadow_region.classes.{name}.iou")
            number(candidate, "metrics.consistency.class_flip_rate")
    except (ValueError, TypeError, KeyError) as error:
        reasons.append(str(error))
    return {
        "version": 1, "approved": not reasons, "task": candidate.get("task"),
        "model_sha256": candidate.get("model_sha256"), "dataset_fingerprint": candidate.get("dataset_fingerprint"),
        "protocol": candidate.get("protocol"), "split": candidate.get("split"), "coverage": candidate.get("coverage"),
        "units": candidate.get("units"),
        "policy": policy, "reasons": reasons,
        "limitations": "Passing these supervised/synthetic-shadow checks is not proof of universal shadow robustness or surveyed accuracy.",
    }


def load_report(path: Path) -> dict:
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Evaluation report is unexpectedly large")
    def invalid(value):
        raise ValueError(f"Non-finite JSON value: {value}")
    report = json.loads(path.read_text(), parse_constant=invalid)
    if not isinstance(report, dict):
        raise ValueError("Evaluation report must be an object")
    return report


def prepare_semantic_bundle(weights: Path, output: Path, baseline_config: Path, approval: dict):
    if not approval["approved"] or approval["task"] != "semantic" or digest(weights) != approval["model_sha256"]:
        raise ValueError("Cannot prepare a bundle without matching approved semantic weights")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Bundle output must be empty; installed checkpoints are never overwritten")
    from safetensors.torch import load_file
    from backend.services.semantic_unet import OpenEarthMapUNet, MODEL_REVISION
    model = OpenEarthMapUNet()
    model.load_state_dict(load_file(str(weights)), strict=True)
    config = copy.deepcopy(load_report(baseline_config))
    if config["model"].get("architecture") != "OpenEarthMapUNet":
        raise ValueError("Only the reviewed U-Net architecture is supported")
    config["model"] = {
        **config["model"], "id": "depthwizard/gamus-shadow-unet", "revision": approval["model_sha256"],
        "parent_id": "odil111/unet-fine-tuned-on-openearthmap", "parent_revision": MODEL_REVISION,
        "license": "Derived from MIT-declared OpenEarthMap weights; trained with GAMUS CLS (dataset CC-BY-4.0)",
    }
    config["weights_file"] = "model.safetensors"
    config["weights_sha256"] = approval["model_sha256"]
    config["confidence_threshold"] = approval["protocol"]["confidence_threshold"]
    config["approval"] = approval
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(weights, output / "model.safetensors")
    (output / "semantic_config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
    (output / "approval.json").write_text(json.dumps(approval, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate evaluation report")
    parser.add_argument("--weights", type=Path, required=True, help="Actual candidate checkpoint, content-bound to the report")
    parser.add_argument("--out", type=Path, required=True, help="Approval/rejection JSON")
    parser.add_argument("--max-clean-degradation", type=float, default=0.0)
    parser.add_argument("--min-shadow-improvement", type=float, default=0.01)
    parser.add_argument("--min-critical-pixels", type=int, default=100)
    parser.add_argument("--semantic-bundle", type=Path, help="Optional NEW bundle directory; does not activate it")
    parser.add_argument("--baseline-config", type=Path, default=Path("checkpoints/semantic/semantic_config.json"))
    args = parser.parse_args()
    baseline, candidate = load_report(args.baseline), load_report(args.candidate)
    result = compare_reports(baseline, candidate, max_clean_degradation=args.max_clean_degradation,
                             min_shadow_improvement=args.min_shadow_improvement, min_critical_pixels=args.min_critical_pixels)
    if digest(args.weights) != candidate.get("model_sha256"):
        result["approved"] = False
        result["reasons"].append("Candidate checkpoint bytes do not match the evaluation report")
    result["baseline_report_sha256"] = digest(args.baseline)
    result["candidate_report_sha256"] = digest(args.candidate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["approved"]:
        print(json.dumps(result, indent=2))
        raise SystemExit(1)
    if args.semantic_bundle:
        prepare_semantic_bundle(args.weights, args.semantic_bundle, args.baseline_config, result)
    print(f"Evaluation gate passed; approval written to {args.out}. No running model or scene assets were changed.")


if __name__ == "__main__":
    main()
