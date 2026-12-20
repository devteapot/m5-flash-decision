#!/usr/bin/env python3
"""
modal_run.py — Build and run the CUDA training stack on a Modal GPU.

Usage:
    python3 modal_run.py                      # build + train on GPU
    python3 modal_run.py --build-only         # just verify the build
    python3 modal_run.py --gpu H100           # use a specific GPU
    python3 modal_run.py --time-budget 600    # custom time budget
    python3 modal_run.py --infer              # run inference instead of training
    python3 modal_run.py --keep               # save checkpoint.bin locally

How it works: generates a small self-contained Modal app in a temp file.
The app's local entrypoint reads the repo files from disk, gzip+pickles them,
and ships them to a remote GPU function, which writes them to /root/work and
runs the requested shell command (cmake build, training, or inference) with
live-streamed output.

Requires: modal CLI authenticated (modal token set).
"""

import argparse
import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# Files sent to the remote machine (relative to repo root).
SEND_FILES = [
    "CMakeLists.txt",
    "prepare.py",
    "src/common.h",
    "src/model.h",
    "src/model.cu",
    "src/model_cpu.cpp",
    "src/train.cpp",
    "src/infer.cpp",
]

APP_TEMPLATE = r'''
import os
import subprocess
import sys

import modal

app = modal.App("m5-flash-decision")

cuda_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential", "cmake")
)

REPO_ROOT = __REPO_ROOT__
COMMAND = __COMMAND__
WANT_CHECKPOINT = __WANT_CHECKPOINT__


@app.function(image=cuda_image, gpu=__GPU__, timeout=3600, cpu=8.0, memory=32768)
def run_experiment(command: str, files_blob: bytes, want_checkpoint: bool) -> int:
    import base64
    import gzip
    import pickle

    files = pickle.loads(gzip.decompress(files_blob))
    workdir = "/root/work"
    os.makedirs(workdir, exist_ok=True)
    for path, content in files.items():
        full = os.path.join(workdir, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(content)

    print(f"[modal] workdir: {workdir}", flush=True)
    print(f"[modal] command: {command}", flush=True)
    subprocess.run(["nvidia-smi"], check=False)

    # Inherit stdout/stderr so output streams live back to the local terminal.
    result = subprocess.run(["bash", "-c", command], cwd=workdir)
    print(f"[modal] remote exit code: {result.returncode}", flush=True)

    if want_checkpoint:
        ckpt = os.path.join(workdir, "checkpoint.bin")
        if os.path.exists(ckpt):
            with open(ckpt, "rb") as f:
                data = f.read()
            print("CHECKPOINT_B64_START", flush=True)
            b64 = base64.b64encode(data).decode()
        for i in range(0, len(b64), 100):
            print(b64[i:i+100], flush=True)
            print("CHECKPOINT_B64_END", flush=True)

    return result.returncode


@app.local_entrypoint()
def main():
    import gzip
    import pickle

    files = {}
    for rel in __SEND_FILES__:
        full = os.path.join(REPO_ROOT, rel)
        if os.path.exists(full):
            with open(full, "rb") as f:
                files[rel] = f.read()
    data_dir = os.path.join(REPO_ROOT, "data")
    if os.path.isdir(data_dir):
        for fname in sorted(os.listdir(data_dir)):
            with open(os.path.join(data_dir, fname), "rb") as f:
                files[f"data/{fname}"] = f.read()

    print(f"[modal] shipping {len(files)} files "
          f"({sum(len(v) for v in files.values()) / 1e6:.1f} MB raw)", flush=True)
    blob = gzip.compress(pickle.dumps(files))
    code = run_experiment.remote(COMMAND, blob, WANT_CHECKPOINT)
    print(f"REMOTE_EXIT_CODE={code}", flush=True)
    if isinstance(code, int) and code != 0:
        sys.exit(code)
'''


def build_command(args) -> str:
    build = ("cmake -B build -S . -DCMAKE_BUILD_TYPE=Release "
             "&& cmake --build build -j8")
    if args.build_only:
        return build
    if args.infer:
        return (build + " && "
                f"./build/infer --data data --checkpoint checkpoint.bin "
                f"--d-model {args.d_model} --n-heads {args.n_heads} "
                f"--n-layers {args.n_layers} --d-ff {args.d_ff} "
                f"--seq-len {args.seq_len}")
    train = (f"./build/train --data data --time-budget {args.time_budget} "
             f"--batch-size {args.batch_size} --seq-len {args.seq_len} "
             f"--d-model {args.d_model} --n-heads {args.n_heads} "
             f"--n-layers {args.n_layers} --d-ff {args.d_ff} "
             f"--lr {args.lr} --seed {args.seed} --eval-every {args.eval_every} "
                        + (f"--max-steps {args.max_steps} " if args.max_steps > 0 else "")
                        + args.train_args + " "
             f"--output checkpoint.bin")
    return build + " && " + train


def main():
    parser = argparse.ArgumentParser(description="Run m5-flash-decision on Modal GPU")
    parser.add_argument("--gpu", default="T4", help="GPU type (T4, L4, A100, H100)")
    parser.add_argument("--build-only", action="store_true", help="Only build, don't train")
    parser.add_argument("--infer", action="store_true", help="Run inference instead of training")
    parser.add_argument("--time-budget", type=float, default=300.0, help="Training time budget (seconds)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--train-args", default="")
    parser.add_argument("--eval-every", type=int, default=50, help="Print train metrics every N steps")
    parser.add_argument("--keep", action="store_true", help="Keep checkpoint locally")
    args = parser.parse_args()

    command = build_command(args)

    app_source = (APP_TEMPLATE
                  .replace("__REPO_ROOT__", repr(REPO_ROOT))
                  .replace("__COMMAND__", repr(command))
                  .replace("__GPU__", repr(args.gpu))
                  .replace("__WANT_CHECKPOINT__", repr(bool(args.keep)))
                  .replace("__SEND_FILES__", repr(SEND_FILES)))

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(app_source)
        app_file = f.name

    try:
        print(f"GPU: {args.gpu}")
        print(f"command: {command}")
        print("running on Modal (first run builds the CUDA image, may take a few minutes)...")

        # Tee modal's output: stream live to our stdout while capturing a copy.
        proc = subprocess.Popen(
            ["modal", "run", app_file],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        captured = []
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            captured.append(line)
        proc.wait()
        output = "".join(captured)

        if args.keep and "CHECKPOINT_B64_START" in output:
            import base64
            lines = output.split("\n")
            start = lines.index("CHECKPOINT_B64_START")
            end = lines.index("CHECKPOINT_B64_END")
            b64_data = "".join(l.strip() for l in lines[start + 1:end])
            ckpt_path = os.path.join(REPO_ROOT, "checkpoint.bin")
            with open(ckpt_path, "wb") as f:
                f.write(base64.b64decode(b64_data))
            print(f"saved checkpoint to {ckpt_path}")

        sys.exit(proc.returncode)
    finally:
        os.unlink(app_file)


if __name__ == "__main__":
    main()
