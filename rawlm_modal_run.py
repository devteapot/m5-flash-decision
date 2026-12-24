#!/usr/bin/env python3
"""Run Raw-LM CUDA probes or real-pack training on Modal."""

import os
import subprocess
import sys
import tempfile

import rawlm_colab_run as common

APP_TEMPLATE = r'''
import os
import subprocess
import sys

import modal

app = modal.App(__APP_NAME__)
cuda_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential", "cmake")
)

@app.function(image=cuda_image, gpu=__GPU__, timeout=__TIMEOUT__, cpu=4.0, memory=16384)
def run_experiment(command: str, files_blob: bytes) -> int:
    import gzip
    import pickle

    files = pickle.loads(gzip.decompress(files_blob))
    workdir = "/root/work"
    os.makedirs(workdir, exist_ok=True)
    for path, content in files.items():
        full = os.path.join(workdir, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as handle:
            handle.write(content)
    print(f"[modal] workdir: {workdir}", flush=True)
    print(f"[modal] command: {command}", flush=True)
    subprocess.run(["nvidia-smi"], check=False)
    result = subprocess.run(["bash", "-c", command], cwd=workdir)
    print(f"[modal] remote exit code: {result.returncode}", flush=True)
    return result.returncode

@app.local_entrypoint()
def main():
    import gzip
    import pickle

    files = {}
    for rel in __SEND_FILES__:
        full = os.path.join(__REPO_ROOT__, rel)
        with open(full, "rb") as handle:
            files[rel] = handle.read()
    print(f"[modal] shipping {len(files)} Raw-LM source files", flush=True)
    blob = gzip.compress(pickle.dumps(files))
    code = run_experiment.remote(__COMMAND__, blob)
    print(f"REMOTE_EXIT_CODE={code}", flush=True)
    if isinstance(code, int) and code != 0:
        sys.exit(code)
'''


def render_app_source(args, command, app_name):
    budget = args.time_budget if args.time_budget is not None else 600.0
    timeout = max(900, min(9000, int(budget + 300)))
    return (APP_TEMPLATE
            .replace("__APP_NAME__", repr(app_name))
            .replace("__GPU__", repr(args.gpu))
            .replace("__TIMEOUT__", repr(timeout))
            .replace("__COMMAND__", repr(command))
            .replace("__REPO_ROOT__", repr(common.base.REPO_ROOT))
            .replace("__SEND_FILES__", repr(common.SOURCE_FILES)))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--self-test-only" not in argv and "--shape-probe-only" not in argv:
        from rawlm_modal_volume import main as real_main
        return real_main(argv)
    parser = common.build_parser()
    args = parser.parse_args(argv)
    if not (args.self_test_only or args.shape_probe_only):
        parser.error("the Modal Raw-LM delegate supports only no-pack probe modes")
    if args.self_test_only and args.shape_probe_only:
        parser.error("--self-test-only and --shape-probe-only are mutually exclusive")
    if args.rawlm_pack or args.rawlm_vocab or args.init_from or args.checkpoint_out:
        parser.error("the no-pack Modal probe takes no data or checkpoint paths")
    if args.time_budget is not None and args.time_budget <= 0:
        parser.error("--time-budget must be positive")

    import uuid
    prefix = "m5-rawlm-shape-probe-" if args.shape_probe_only else "m5-rawlm-selftest-"
    app_name = prefix + uuid.uuid4().hex[:8]
    command = common.build_run_command(args)
    app_source = render_app_source(args, command, app_name)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as handle:
        handle.write(app_source)
        app_file = handle.name
    try:
        print(f"GPU: {args.gpu}")
        print(f"command: {command}")
        print("running no-pack Raw-LM self-test on Modal; no volume is mounted")
        proc = subprocess.Popen(["modal", "run", app_file],
                                cwd=common.base.REPO_ROOT,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        return proc.wait()
    finally:
        os.unlink(app_file)


if __name__ == "__main__":
    sys.exit(main())
