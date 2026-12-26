"""Compare an installed FastLLM HY-NOMAS C ABI with the standalone CLI, before MP4 encoding."""
import argparse
import ctypes as c
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

PROMPT = ("First-person view inside a spacious wooden cabin, a table and chairs in the center, "
          "large windows overlooking a green forest, warm daylight, realistic details.")
ACTIONS = ["stay", "forward", "backward", "left", "right", "look_left", "look_right", "look_up", "look_down"]
PATH = ["stay", "forward", "look_right", "stay", "forward", "look_left", "right", "backward"]


def reference(args):
    lib = c.CDLL(str(args.library.resolve()))
    ptr, text, number = c.c_void_p, c.c_char_p, c.c_int

    def bind(name, result, *types):
        func = getattr(lib, "fastllm_nomas_" + name)
        func.argtypes, func.restype = types, result
        return func

    error = bind("error", text)
    load = bind("pipeline_create", ptr, text, text, number)
    residency = bind("pipeline_weight_residency", number, ptr, number)
    create = bind("world_create", ptr, ptr, text, number, number, c.c_uint64, number)
    step = bind("world_step_prompt", number, ptr, ptr, text, number, ptr, c.c_size_t, ptr, ptr)
    drop = bind("world_destroy", None, ptr, ptr)
    close = bind("pipeline_destroy", None, ptr)
    model = load(str(args.model).encode(), str(args.model / "text_encoder").encode(), 0)
    if not model:
        raise RuntimeError(error())
    state = None
    records = []
    buf = c.create_string_buffer(384 * 224 * 3 * 20)
    try:
        if residency(model, -1) < 0:
            raise RuntimeError(error())
        for action in PATH:
            start = time.monotonic()
            if not state:
                state = create(model, PROMPT.encode(), 384, 224, 42, 8)
                if not state:
                    raise RuntimeError(error())
            if step(model, state, PROMPT.encode(), ACTIONS.index(action), buf, len(buf), None, None):
                raise RuntimeError(error())
            ms = (time.monotonic() - start) * 1000
            records.append((ms, hashlib.sha256(buf.raw).hexdigest()))
            print("FastLLM", action, round(ms, 2), flush=True)
    finally:
        if state:
            drop(model, state)
        close(model)
    return records


def compare(args):
    original = reference(args)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        command = [args.cli, "--model", args.model, "--prompt", PROMPT, "--seed", "42", "--raw",
                   "--actions", ",".join(PATH[1:]), "--output", Path(tmp) / "rgb"]
        logs = subprocess.check_output(command, text=True)
        for index, line in enumerate(logs.splitlines()):
            item = json.loads(line)
            digest = hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()
            ms, expected = original[index]
            rows.append(dict(action=item["action"], fastllm_ms=ms, fastnomas_ms=item["inference_ms"],
                             rgb_sha256=digest, identical=digest == expected))
            print("FastNomas", item["action"], round(item["inference_ms"], 2), digest == expected)
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    if [r["action"] for r in rows] != PATH or not all(r["identical"] for r in rows):
        raise SystemExit("RGB comparison failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("library", "cli", "model", "report"):
        parser.add_argument("--" + flag, required=True, type=Path)
    compare(parser.parse_args())
