# Raw-LM Stage-1 trainer

This directory contains a separate CUDA/C++17 trainer for `MODEL_INTERFACE_RAWLM_V1`. It does not link into the decision model and does not read OpenDecisions data.

The model uses FP32 token embeddings, causal RoPE attention, pre-RMSNorm, SwiGLU, and a linear vocabulary head. Labels shift only within each pack row. Padding and each row's final position do not contribute to the loss. The default real shape is V=16374, D=128, H=4, L=4, F=512, T=1024, seed=44, with 5,241,472 parameters.

## Host tests

Run the host tests without CUDA:

```bash
cmake -S rawlm -B /tmp/rawlm-cpu-build -DRAWLM_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/rawlm-cpu-build -j2
ctest --test-dir /tmp/rawlm-cpu-build --output-on-failure
```

`RAWLM_CPU_ONLY` builds tests only. It never builds a training fallback.

## Colab self-test

Submit a tiny GPU check through the shared pool. The check compares CUDA logits, loss, and every tiny-model parameter gradient with the independent host oracle.

```bash
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree /home/carlid/dev/m5-rig/wt/pod-oov-stage1-real \
  --desc "pod-oov: rawlm CUDA self-test" --provider colab --gpu T4 \
  --time-budget 600 --extra "--rawlm --self-test-only"
```

## Real pack run

The following command starts from scratch and runs one full-shape optimizer step over the accepted PMC pack. Increase `--max-steps` and `--time-budget` for a longer run. The runner uploads the pack to the Colab VM; `--rawlm-skip-test` omits only the unused test split from that upload.

```bash
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree /home/carlid/dev/m5-rig/wt/pod-oov-stage1-real \
  --desc "pod-oov: Stage-1 Raw-LM real PMC T4" --provider colab --gpu T4 \
  --time-budget 1800 --extra "--rawlm --self-test --validate-pack --rawlm-skip-test --rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 --rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json --max-steps 1 --max-rows 2 --val-rows 1 --eval-batches 1 --checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-real/step1.bin"
```

The pack files are little-endian uint16 tokens, uint64 token-index offsets, int32 lengths, and uint8 flags. The loader mmaps the files and checks row offsets, lengths, special IDs, and article boundaries when `--validate-pack` is present. `--allow-truncate` is explicit and is not needed for the accepted T=1024 rows.

The trainer writes `checkpoint.bin` remotely. `--checkpoint-out` downloads it before the session stops. `--init-from` loads that format for a later warm start. OpenDecisions evaluation remains a separate eval-only path through the unmodified `score.py`.

## Default-off early stopping

`--early-stop-patience N` enables validation-monitored stopping only when `N` is positive. Early stopping requires `--unique-checkpoints`, a positive `--max-steps`, a positive `--eval-every` that divides `--max-steps` exactly, and a patience no greater than the scheduled eval count. A continuation also requires `--init-global-step` and its known positive `--init-best-val-nll`. The default `N=0` preserves the existing training and final-eval behavior.

The init NLL is the initial best for a continuation. Only a strictly lower eval NLL replaces the best checkpoint and resets patience. A tie or a higher NLL increments the consecutive non-improving count. The trainer stops after the triggering eval, before another batch or optimizer update. It stops at `--max-steps` when patience does not trigger first.

The best and final checkpoints have separate paths. If no eval beats the init, `checkpoint-best.bin` remains byte-identical to the init and retains its producing-run header step. Otherwise, the best header step is the improving new-run local step. The final header step is the actual stop step. Global markers use `init_global_step + new_local_step`; an init-origin best uses the init global step directly. Only `checkpoint-best.bin` is eligible as a future init.
