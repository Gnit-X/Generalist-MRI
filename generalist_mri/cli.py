"""Run the MRI solver on local cases using the Docker worker."""
import argparse
import json
import os
from pathlib import Path

from nibabel.filebasedimages import ImageFileError

from .common import sha256, write_json
from .config import Limits, normalize_task
from .controller import MRIAgent
from .env import load_controller_env
from .forkflow import read_fork
from .imaging import load_header, load_volume
from .lifecycle import atomic_copy

ROOT = Path(__file__).resolve().parent
TASKS = ("brats-ped", "oasis1")
FORK_ARMS = ("Direct", "Static", "Judge")


def _read(path):
    def unique(pairs):
        values = {}
        for key, value in pairs:
            if key in values:
                raise ValueError(f"Duplicate JSON key {key!r} in {path.name}")
            values[key] = value
        return values

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def _inputs(record, parent, names, *, check_voxels=False):
    if not isinstance(record, dict) or set(record) != set(names):
        raise ValueError(f"Expected a JSON object with exactly these modalities: {', '.join(names)}")
    inputs = {}
    for name in names:
        value = record[name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Expected a nonempty path string for {name}")
        path = (parent / value).resolve(strict=True)
        if not path.is_file() or not path.name.endswith(".nii.gz"):
            raise ValueError(f"{name} must point to a regular .nii.gz file")
        try:
            if check_voxels:
                load_volume(path)
            else:
                load_header(path)
        except (OSError, EOFError, ValueError, ImageFileError) as exc:
            raise ValueError(f"Invalid NIfTI for {name}: {exc}") from exc
        inputs[name] = {"path": str(path)}
    return inputs


def _phase_limits(task, arm, override):
    if override is not None:
        return Limits(**override)
    if arm is None:
        return Limits(**task["limits"])
    limits = _read(ROOT / "configs/harness.json")
    calls, seconds = {"Original": (32, 1200), "Seed": (24, 900)}.get(arm, (8, 300))
    limits.update(max_api_requests=calls, max_iterations=calls, max_tool_calls=calls,
                  max_wall_seconds=seconds)
    return Limits(**limits)


def _solve_case(run, case_output, output_name, arm, parent, *, automatic):
    output = case_output / output_name
    if not automatic:
        return run(arm, parent, output)

    seed = run("Seed", None, case_output / "initial" / output_name)
    if seed["status"] != "completed":
        if seed.get("output"):
            atomic_copy(seed["output"], output)
            seed["output"] = str(output)
        return seed

    judge = run("Judge", Path(seed["run_dir"]), output)
    usage = [seed["token_usage"], judge["token_usage"]]
    total = sum(usage) if all(value is not None for value in usage) else None
    incomplete = seed["token_usage_is_lower_bound"] or judge["token_usage_is_lower_bound"]
    return {
        **judge,
        "api_requests": seed["api_requests"] + judge["api_requests"],
        "token_usage": total,
        "token_usage_is_lower_bound": incomplete,
        "cumulative_token_usage": total,
        "cumulative_token_usage_is_lower_bound": incomplete,
        "seed_run_dir": seed["run_dir"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inputs", type=Path, help="JSON mapping modality names to local paths")
    group.add_argument("--manifest", type=Path, help="JSON with a cases list of relative input mapping files")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory on a local Linux filesystem")
    parser.add_argument("--data-root", type=Path, help="Base directory for relative NIfTI paths")
    parser.add_argument("--model", help="Responses API model ID. Defaults to OPENAI_MODEL")
    parser.add_argument("--limits", type=Path, help="JSON override for worker and API limits")
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument("--no-harness", action="store_true", help="Run the independent generalist solver")
    strategy.add_argument("--arm", choices=("Original", "Seed", *FORK_ARMS), help=argparse.SUPPRESS)
    parser.add_argument("--parent-run", type=Path, help="Sealed Seed run used by a continuation")
    parser.add_argument("--allow-external-data", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    direct = args.arm == "Direct"
    automatic = args.arm is None and not args.no_harness

    if args.arm and args.manifest:
        parser.error("Use --inputs for one adaptive case at a time")
    if args.arm in FORK_ARMS:
        if not args.parent_run:
            parser.error("Direct, Static and Judge require --parent-run")
    elif args.parent_run:
        parser.error("Use --parent-run with Direct, Static or Judge")
    if not (args.prepare_only or direct or args.allow_external_data):
        parser.error("Pass --allow-external-data to submit authorized inputs to the model provider")

    try:
        task = _read(ROOT / "configs" / f"{args.task}.json")
        override = _read(args.limits) if args.limits else None
        if args.limits and not isinstance(override, dict):
            raise ValueError("--limits must contain a JSON object")
        arms = ("Seed", "Judge") if automatic else (args.arm,)
        limits = {arm: _phase_limits(task, arm, override) for arm in arms}
        if args.parent_run:
            args.parent_run = args.parent_run.resolve(strict=True)
            if not args.parent_run.is_dir():
                raise ValueError("--parent-run must be a sealed Seed run directory")
        if args.inputs:
            cases = [args.inputs.resolve(strict=True)]
        else:
            manifest = args.manifest.resolve(strict=True)
            record = _read(manifest)
            cases = record.get("cases") if isinstance(record, dict) else None
            if not isinstance(cases, list) or not cases or not all(
                isinstance(item, str) and item.strip() for item in cases
            ):
                raise ValueError("Expected a nonempty cases list of input mapping paths")
            cases = [(manifest.parent / path).resolve(strict=True) for path in cases]
        if args.data_root and not args.data_root.is_dir():
            raise ValueError("--data-root must be an existing directory")
        inputs = [_inputs(_read(path), args.data_root or path.parent, task["input_names"],
                          check_voxels=args.prepare_only) for path in cases]
        prompt = (ROOT / task["prompt"]).read_text(encoding="utf-8")
        contract = task["contract"].copy()
        if task["kind"] == "classification":
            contract["inputs"] = {key: {"file": key.lower() + ".nii.gz", "modality": key}
                                  for key in task["input_names"]}
        contract = normalize_task(contract)
        destination = args.output_dir.resolve()
        if destination.exists() or args.output_dir.is_symlink():
            raise ValueError("--output-dir already exists")
        parent = next(path for path in destination.parents if path.exists())
        if not parent.is_dir():
            raise ValueError("--output-dir must be under an existing directory")
        if args.prepare_only and args.parent_run:
            checkpoint, _, _, _, _ = read_fork(args.parent_run)
            if checkpoint["inputs"] != {name: sha256(item["path"]) for name, item in inputs[0].items()}:
                raise ValueError("Input files do not match the sealed Seed run")
    except (OSError, EOFError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))

    if args.prepare_only:
        print(json.dumps({"task": args.task, "cases": len(cases), "arm": "Judge" if automatic else args.arm,
                          "backend": "offline" if direct else "docker"}))
        return 0

    env_status = None
    model = None
    if not direct:
        env_status = load_controller_env(os.environ.get("GENERALIST_MRI_ENV_FILE", Path.cwd() / ".env"))
        model = args.model or os.environ.get("OPENAI_MODEL")
        if not model:
            parser.error("Set OPENAI_MODEL or supply --model")

    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    results = []
    for index, volumes in enumerate(inputs, 1):
        case_output = destination / f"case-{index:03d}"
        case_output.mkdir()

        def run(arm, parent, output):
            agent = MRIAgent(
                model, reasoning_effort=task["reasoning_effort"],
                reasoning_summary=task["reasoning_summary"], limits=limits[arm],
                runs_dir=case_output / "runs", env_file_status=env_status,
            )
            if arm and arm != "Original":
                agent.fork_mode = arm
                agent.fork_parent = parent
            return agent.solve(volumes, prompt, task["reference"], output,
                               task=contract, allow_external_data=args.allow_external_data)

        name = "prediction.json" if task["kind"] == "classification" else "seg.nii.gz"
        result = _solve_case(run, case_output, name, args.arm, args.parent_run, automatic=automatic)
        result["case_id"] = case_output.name
        results.append(result)
        write_json(destination / "progress.json", {"runs": results})
    complete = all(r["status"] == "completed" for r in results)
    write_json(destination / "batch_seal.json", {"closed": True, "all_completed": complete, "runs": results})
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
