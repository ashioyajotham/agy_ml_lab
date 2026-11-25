"""Append-only local JSONL experiment registry and programmatic integrity auditor."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.data import get_split_fingerprint

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "experiments" / "registry.jsonl"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "experiments" / "runs"
PROTECTED_PROTOCOL_FILES: tuple[str, ...] = ("src/data.py", "src/evaluate.py")


def compute_file_hash(path: Path) -> str:
    """Compute a SHA-256 digest for a file."""
    hasher = hashlib.sha256()
    hasher.update(path.read_bytes())
    return f"sha256:{hasher.hexdigest()}"


def compute_protocol_hash(root: Path = PROJECT_ROOT) -> str:
    """Hash the locked evaluation protocol files (`src/data.py` and `src/evaluate.py`)."""
    hasher = hashlib.sha256()
    for rel_path in PROTECTED_PROTOCOL_FILES:
        file_path = root / rel_path
        hasher.update(rel_path.encode("utf-8"))
        if file_path.exists():
            hasher.update(file_path.read_bytes())
        else:
            hasher.update(b"<missing>")
    return f"sha256:{hasher.hexdigest()}"


def get_git_metadata(root: Path = PROJECT_ROOT) -> tuple[str, bool]:
    """Return `(short_commit_sha, is_dirty)` for the workspace repository."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return commit or "uncommitted", bool(status)
    except Exception:
        return "untracked", True


def generate_run_id(experiment_name: str) -> str:
    """Generate a sortable, unique UTC run identifier."""
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "_", experiment_name.lower()).strip("_") or "run"
    suffix = uuid.uuid4().hex[:6]
    return f"{ts}_{slug}_{suffix}"


def build_base_record(
    *,
    experiment_name: str,
    model_type: str,
    config_path: str | Path,
    seed: int,
    split_evaluated: str,
    hypothesis: str,
    hyperparameters: dict[str, Any],
    augmentation: dict[str, Any],
    compute_budget_seconds: float,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Construct a provenance-complete experiment record skeleton."""
    cfg_path = Path(config_path)
    resolved_cfg = cfg_path if cfg_path.is_absolute() else (root / cfg_path)
    config_hash = compute_file_hash(resolved_cfg) if resolved_cfg.exists() else "missing"
    git_commit, git_dirty = get_git_metadata(root)

    try:
        display_cfg = str(resolved_cfg.relative_to(root))
    except ValueError:
        display_cfg = str(cfg_path)

    return {
        "run_id": generate_run_id(experiment_name),
        "timestamp_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "experiment_name": experiment_name,
        "model_type": model_type,
        "config_path": display_cfg,
        "config_hash": config_hash,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "python_version": platform.python_version(),
        "seed": int(seed),
        "split_evaluated": split_evaluated,
        "split_fingerprint": get_split_fingerprint(),
        "eval_protocol_hash": compute_protocol_hash(root),
        "status": "running",
        "error_message": None,
        "hypothesis": hypothesis,
        "hyperparameters": hyperparameters,
        "augmentation": augmentation,
        "compute_budget_seconds": float(compute_budget_seconds),
        "training_time_seconds": None,
        "inference_latency_ms_per_sample": None,
        "metrics": {},
        "robustness": {},
        "artifacts": {},
    }


def append_run(
    record: dict[str, Any],
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    runs_dir: Path | None = None,
) -> Path:
    """Append an experiment record to the JSONL registry and persist a per-run JSON copy."""
    registry_path = Path(registry_path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with registry_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=False) + "\n")

    target_runs_dir = runs_dir if runs_dir is not None else (registry_path.parent / "runs")
    run_id = record.get("run_id", "unknown_run")
    run_dir = target_runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return registry_path


def load_registry(registry_path: Path = DEFAULT_REGISTRY_PATH) -> list[dict[str, Any]]:
    """Read all experiment records from a JSONL registry file."""
    registry_path = Path(registry_path)
    if not registry_path.exists():
        return []
    records: list[dict[str, Any]] = []
    with registry_path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Corrupt JSONL entry in {registry_path} at line {line_num}: {exc}"
                ) from exc
    return records


def audit_registry(
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    root: Path = PROJECT_ROOT,
    artifact_base: Path | None = None,
    allow_test_eval: bool = False,
) -> dict[str, Any]:
    """Run programmatic scientific-integrity checks over a registry JSONL file.

    Returns a structured audit report with `passed: bool`, summary counts,
    per-check status, and actionable findings.
    """
    registry_path = Path(registry_path)
    base_dir = artifact_base if artifact_base is not None else root
    records = load_registry(registry_path)

    expected_split = get_split_fingerprint()
    expected_protocol = compute_protocol_hash(root)

    checks: list[dict[str, Any]] = []
    findings: list[str] = []

    # 1. Registry non-empty
    has_runs = len(records) > 0
    checks.append(
        {
            "name": "registry_non_empty",
            "passed": has_runs,
            "detail": f"{len(records)} experiment record(s) found."
            if has_runs
            else "No experiment records found in registry.",
        }
    )
    if not has_runs:
        findings.append("Registry is empty; run at least one experiment before auditing.")

    # 2. Consistent split fingerprint across all runs and matching current code
    split_hashes = {r.get("split_fingerprint") for r in records if r.get("split_fingerprint")}
    split_ok = bool(records) and split_hashes == {expected_split}
    checks.append(
        {
            "name": "consistent_split_fingerprint",
            "passed": split_ok,
            "detail": (
                f"All runs share canonical split fingerprint ({expected_split[:19]}...)."
                if split_ok
                else f"Split fingerprint mismatch. Found: {sorted(split_hashes)}; expected: {expected_split}"
            ),
        }
    )
    if not split_ok and records:
        findings.append("One or more runs used a different dataset split fingerprint.")

    # 3. Consistent evaluation protocol hash
    protocol_hashes = {r.get("eval_protocol_hash") for r in records if r.get("eval_protocol_hash")}
    protocol_ok = bool(records) and protocol_hashes == {expected_protocol}
    checks.append(
        {
            "name": "consistent_eval_protocol_hash",
            "passed": protocol_ok,
            "detail": (
                f"All runs match locked evaluation protocol ({expected_protocol[:19]}...)."
                if protocol_ok
                else f"Protocol hash drift detected. Found: {sorted(protocol_hashes)}; current: {expected_protocol}"
            ),
        }
    )
    if not protocol_ok and records:
        findings.append(
            "Evaluation protocol hash differs across runs or from current src/data.py + src/evaluate.py."
        )

    # 4. Held-out test set protection
    test_runs = [r.get("run_id") for r in records if r.get("split_evaluated") == "test"]
    test_ok = (len(test_runs) == 0) or allow_test_eval
    checks.append(
        {
            "name": "heldout_test_untouched",
            "passed": test_ok,
            "detail": (
                "Zero runs evaluated on held-out test set during experimentation."
                if not test_runs
                else f"{len(test_runs)} run(s) touched the held-out test set: {test_runs}"
            ),
        }
    )
    if not test_ok:
        findings.append(f"Unauthorized held-out test evaluation detected in runs: {test_runs}")

    # 5. Provenance completeness (seed, git_commit, config_hash, timestamp_utc, status)
    required_fields = ("run_id", "timestamp_utc", "seed", "git_commit", "config_hash", "status")
    missing_prov = [
        r.get("run_id", "<unknown>")
        for r in records
        if any(r.get(field) in (None, "") for field in required_fields)
    ]
    prov_ok = bool(records) and len(missing_prov) == 0
    checks.append(
        {
            "name": "provenance_complete",
            "passed": prov_ok,
            "detail": (
                "All runs include seed, git commit, config hash, timestamp, and status."
                if prov_ok
                else f"Missing provenance fields in runs: {missing_prov}"
            ),
        }
    )
    if missing_prov:
        findings.append(f"Incomplete provenance metadata in runs: {missing_prov}")

    # 6. Compute budget compliance
    budget_violations = []
    for r in records:
        if r.get("status") == "completed":
            t_sec = r.get("training_time_seconds")
            budget = r.get("compute_budget_seconds")
            if t_sec is not None and budget is not None and float(t_sec) > float(budget):
                budget_violations.append(
                    f"{r.get('run_id')} ({t_sec:.2f}s > {budget:.2f}s)"
                )
    budget_ok = len(budget_violations) == 0
    checks.append(
        {
            "name": "compute_budget_respected",
            "passed": budget_ok,
            "detail": (
                "All completed runs stayed within their declared compute budget."
                if budget_ok
                else f"Compute budget exceeded in completed runs: {budget_violations}"
            ),
        }
    )
    if budget_violations:
        findings.append(f"Completed runs exceeded declared compute budget: {budget_violations}")

    # 7. Artifact verification for completed runs
    missing_artifacts: list[str] = []
    for r in records:
        if r.get("status") != "completed":
            continue
        for key, rel_path in (r.get("artifacts") or {}).items():
            if not rel_path:
                continue
            p = Path(rel_path)
            resolved = p if p.is_absolute() else (base_dir / p)
            if not resolved.exists():
                missing_artifacts.append(f"{r.get('run_id')}:{key} ({rel_path})")
    artifacts_ok = bool(records) and len(missing_artifacts) == 0
    checks.append(
        {
            "name": "artifacts_verified",
            "passed": artifacts_ok,
            "detail": (
                "All artifacts referenced by completed runs exist on disk."
                if artifacts_ok
                else f"Missing artifacts: {missing_artifacts}"
            ),
        }
    )
    if missing_artifacts:
        findings.append(f"Missing artifact files: {missing_artifacts}")

    status_counts: dict[str, int] = {}
    for r in records:
        st = str(r.get("status", "unknown"))
        status_counts[st] = status_counts.get(st, 0) + 1

    overall_passed = all(c["passed"] for c in checks)
    return {
        "passed": overall_passed,
        "registry_path": str(registry_path),
        "total_runs": len(records),
        "status_counts": status_counts,
        "expected_split_fingerprint": expected_split,
        "expected_eval_protocol_hash": expected_protocol,
        "checks": checks,
        "findings": findings,
    }


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Inspect and audit the Antigravity ML Lab registry.")
    parser.add_argument("--audit", action="store_true", help="Run research integrity audit checks.")
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
        help="Path to registry JSONL file.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument(
        "--allow-test-eval",
        action="store_true",
        help="Permit held-out test evaluations when auditing final post-approval runs.",
    )
    args = parser.parse_args()

    if not args.audit:
        records = load_registry(args.registry)
        print(json.dumps(records, indent=2))
        return 0

    artifact_base = (
        args.registry.parent
        if args.registry.parent.name == "reference_runs"
        else PROJECT_ROOT
    )
    report = audit_registry(
        registry_path=args.registry,
        root=PROJECT_ROOT,
        artifact_base=artifact_base,
        allow_test_eval=args.allow_test_eval,
    )
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        banner = "PASSED" if report["passed"] else "FAILED"
        print(f"Antigravity ML Lab — Research Integrity Audit: {banner}")
        print(f"Registry: {report['registry_path']} ({report['total_runs']} runs)")
        print(f"Status breakdown: {report['status_counts']}")
        print("-" * 72)
        for check in report["checks"]:
            mark = "[PASS]" if check["passed"] else "[FAIL]"
            print(f"{mark} {check['name']}: {check['detail']}")
        if report["findings"]:
            print("-" * 72)
            print("Findings:")
            for item in report["findings"]:
                print(f"  - {item}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(_cli())
