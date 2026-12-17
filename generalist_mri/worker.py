"""Container-only dispatch. This module is not an isolation boundary by itself."""
import json
import os
from pathlib import Path
import subprocess
import sys
from . import imaging


def dispatch(name, args, inputs, workspace, task):
    def resolve(value):
        if value in inputs:
            return inputs[value]
        p = Path(value)
        if not p.is_absolute():
            p = Path(workspace) / p
        return str(p)
    args = dict(args)
    if name == "execute_python":
        code_path = Path(workspace) / args["code_path"]
        result = subprocess.run([sys.executable, "-u", str(code_path)], cwd=workspace,
                                env=os.environ.copy(), check=False)
        return {"exit_code": result.returncode}
    if name == "inspect_volume":
        names = args.pop("images", list(inputs))
        return imaging.inspect_volume({n: resolve(n) for n in names}, **args)
    if name in ("render_slices", "render_overlay"):
        names = args.pop("images")
        args["output_path"] = resolve(args.pop("output"))
        if name == "render_overlay":
            args["mask_path"] = resolve(args.pop("mask"))
            args.update(labels=task["labels"], background_label=task["background_label"])
        return getattr(imaging, name)({n: resolve(n) for n in names}, **args)
    if name == "inspect_mask":
        return imaging.inspect_mask(resolve(args["mask"]), task["labels"], task.get("regions"))
    if name == "validate_mask":
        return imaging.validate_mask(resolve(args["mask"]), inputs[task["reference"]], task["labels"], task["dtype"])
    raise ValueError(f"Unknown worker tool {name}")


def main():
    request = json.load(sys.stdin)
    task = json.loads(Path("/inputs/task.json").read_text())
    inputs = {k: "/inputs/"+v["file"] for k,v in task["inputs"].items()}
    try:
        result = dispatch(request["name"], request["args"], inputs, "/workspace", task)
        reply = {"ok": True, "result": result}
    except Exception as exc:
        reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    # A unique reply file separates generated-code stdout from structured tool output.
    Path("/workspace", request["reply"]).write_text(json.dumps(reply, allow_nan=False))


if __name__ == "__main__":
    main()
