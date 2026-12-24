# pod-oov Stage-1 Raw-LM scale65536 Colab plan (predeclared)

Status: PREDECLARED R2 REPLACEMENT BEFORE GPU SUBMIT. This plan authorizes exactly one chunked Colab replacement; it is not a quality, lift, warm-start, or promotion claim.

## Authority and holds

- Lead direction: `logs/lead-direction-20261224T0715Z-three-tracks.md`, SHA-256 `27e8f56b0bab5afb5f86b23aeb3b5376819f42c586a592aec707e6a6d8db133d`, pod-oov section.
- Replacement directive (lead, 08:08:27Z): no identical retry; use <=48 MiB chunks, remote concat with SHA/size verification and cleanup, small uploads, both output streams, and boundary/failure tests; new HEAD+preflight before one Colab replacement, no Modal long-run.
- Prior attempt: `a675fb24` reached READY then failed two uploads before build/train/checkpoints. Pool log SHA-256 `6b904944934f8f6c7fd29a37f298c2a2a35e1d4a4962ec49d8850316e381be8c`; failure report `logs/pod-oov-stage1-rawlm-scale65536-a675fb24-failure.json` SHA-256 `9a0807ca3f6ef3380e1c83bcba44a9cbacc5c25f85bf81c8477e3bbf857269b6`. Its artifact directory remains absent.
- Base: `rig/main` `a194eedecd3c43331dd74578b8726c859d47ab9e`; reviewed Raw-LM integration commit `a5922c541bf07f322f228a75b506ae1a35a37557`. The final implementation HEAD and this plan's SHA are bound in the launch preflight report and pool done record.
- Worktree: `/home/carlid/dev/m5-rig/wt/pod-oov-stage1-65536-a194eed-20261224`, branch `rig/pod-oov-stage1-65536-20261224`.
- No C-8000, OD training, A_fp32, Modal long-run failover, 131072-step top-up, git push, external release, or promotion. OpenDecisions remains eval-only and is not read by this trainer.

## Run identity and exact configuration

- Run tag: `s65536-20261224T0715Z-a194eed-r2`.
- Provider/lane: pool `colab`, worker `colab-1`, T4, FP32 (the Raw-LM CUDA implementation is float/FP32), session `pool-<job-id>` assigned by the pool.
- From scratch, seed 44, LR 0.0003; no `--init-from`.
- V=16374, D=128, H=4, L=4, F=512, T=1024, batch=1, 5,241,472 parameters.
- Steps=65536; max train rows=65536, sequential row order with no shuffle and no wrap (pack has 363145 train rows); val rows=2048.
- Eval every 4096 with 2048 batches/rows; log every 512; periodic save every 4096; trainer cap 3600 s. Explicit local exec timeout is 5400 s (also the pool's `time_budget + 1800`); timeout returns a clean failure.
- Upload: 32 MiB chunks (below the 48 MiB cap), one attempt per chunk, full stdout/stderr capture on failure, per-chunk size/SHA markers, and a small separately SHA-verified assembler upload. Remote concat requires exact assembled size/SHA before atomic output installation and part cleanup; any mismatch stops before extraction/build.
- Expected `data` marker: `train_rows=65536 val_rows=2048 train_tokens=63643821`.
- Independently computed expected coverage: 63,578,285 train predicted positions and 1,955,207 val predicted positions.
- Job-unique local artifact directory (must be absent before launch): `/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-65536-20261224T0715Z-a194eed-r2`.

## Accepted inputs

- Pack: `/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223`; meta SHA-256 `e4ec9733b42d7fbdd6da86db1db48374e3d1bf904bc3e027766083ae92014cd5`.
- Vocab: `/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json`; SHA-256 `fb4e0399e85d833d01b53d5d59fb107fedb8e49a6b1b33704929082e6557c565`.
- Full pack preflight: `logs/pod-oov-stage1-rawlm-scale65536-pack-preflight-20261224.json`, SHA-256 `ceb63475e0cb639a1d420c9f760a37db5d7c19d70d9d8f7346fb696ab2af1692`, mode 0600.
- Verified: 12/12 binary file hashes and sizes, regular files/no symlinks, 0700 directories and 0600 files, 453909 rows, 77812 articles, 423906117 valid tokens, and 423750493 payload tokens.
- Provenance: accepted manifest SHA-256 `66087d7781971b40fb83c67af292d02937898983aca13d8590d275277789d366`, 77812/77812 rows `CC0`; exclusion SHA-256 `8bcf057d335f31bbc9aaa1d8806202134d0f26fc0cf2e1ee8abf7223bc8acd6e`.
- OD-disjointness: screen SHA-256 `13dda8d646b537c9a005adbc75ab83b1eeeccbf94233049cb25859e275fde3fa`; complete six-channel screen with zero matches and a detected known-overlap control. Census final result SHA-256 `c7a18a656306eac05a57a4e90d7b126c6f56cbb08fdcc5dcecffc51fb53820ff` matches the pack result.

## Exact submission

```bash
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree /home/carlid/dev/m5-rig/wt/pod-oov-stage1-65536-a194eed-20261224 \
  --desc "pod-oov: Stage1 Raw-LM PMC scale65536 seed44 Colab-1 T4 FP32 s65536-20261224T0715Z-a194eed-r2" \
  --provider colab --gpu T4 --time-budget 3600 \
  --extra "--rawlm --exec-timeout 5400 --upload-chunk-mib 32 --run-profile scale65536 --run-tag s65536-20261224T0715Z-a194eed-r2 --rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 --rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json --checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-65536-20261224T0715Z-a194eed-r2/checkpoint.bin --self-test --measure-vram --validate-pack --rawlm-skip-test --batch-size 1 --seq-len 1024 --d-model 128 --n-heads 4 --n-layers 4 --d-ff 512 --lr 0.0003 --seed 44 --max-steps 65536 --max-rows 65536 --val-rows 2048 --eval-every 4096 --eval-batches 2048 --log-every 512 --save-every 4096 --unique-checkpoints --vram-cap-mb 14000"
```

The rendered 763-byte remote command has preflight SHA-256 `3e1f2ddb051e02948959358602bae931fe42ae0faec76d48149543358a63b7ed`; final preflight must recompute the same value from the submitted HEAD.

## Fail-closed gates

1. **Before submit:** clean actual HEAD; queue/claimed checked for duplicates; Colab remaining CU within the 2500-CU cap, Modal `billed==$0.00`, Vibe below 60%; accepted input hashes/modes; regular files and no symlinks; job-unique artifact parent absent; local CPU/C++ and Python tests PASS.
2. **Infrastructure:** genuine Colab READY and remote exit 0 are required. Strict collection requires the exact per-chunk/upload markers plus `RAWLM_CHUNKED_UPLOAD_PASS`, `REMOTE_TARBALL_ASSEMBLY_PASS`, `REMOTE_TARBALL_PART_CLEANUP_PASS`, and `REMOTE_ASSEMBLER_CLEANUP_PASS`; missing evidence stops the run. Before building, the remote runner verifies the actual T4, the exact extracted input file set, and every extracted input SHA-256 against the tarball's pinned manifest; remote CTest must also PASS. Reference-log identity/completeness is verified before session creation, and local exec timeout returns a clean failure. A pre-READY HTTP 503/tier failure STOPs this long Colab run: no retry loop and no Modal long-run substitution. Any actual hash/data/OD/init/budget/cap violation STOPs and preserves evidence.
3. **Run log:** from-scratch seed 44; exact rows/tokens; exactly 65536 steps; exact train/val predicted positions; log steps `1,512,...,65536`; eval steps `4096,...,65536`; strictly increasing post-optimizer elapsed times; finite train/val NLL; positive VRAM samples and `0 < peak_vram_mb <= 14000`.
4. **Checkpoints:** exact set of 18 files: 16 periodic (`checkpoint-step00004096.bin` through `checkpoint-step00065536.bin`), `checkpoint-best.bin`, and last `checkpoint.bin`. Remote manifest requires exact names, 20,965,968 bytes each, and SHA-256 markers. Local parent is created 0700 with `exist_ok=False`; downloads use a temporary file plus atomic hard link, never overwrite, and require remote/local SHA equality, 0600 mode, `M5RAWLM1` v1 header, exact architecture/special IDs/seed/step/parameter count/payload size. Best markers must identify the minimum printed eval NLL and a matching eval step. Identical bytes are allowed when best and last coincide; paths remain job-unique.
5. **Repeat evidence:** compare shared steps `1,512,...` against pinned logs `32bf9032` (16k, SHA-256 `0e4fc2a2e82eb3fc9ea1946fb59f52c578b536bdd6cdf401efa628a836f869f0`), `173c86bf` (32k, SHA-256 `140d5e84cffecd0a81e92547652f05e87ad1c0ea66e90e123e4077ea0af52e2a`), and `37f46601` (matched 16k diagnostic, SHA-256 `db08d74817dff50fb9a8c417ed77faccca238eb1faca45a4e54de49c5043ff11`). Shared predicted positions must match exactly or the run fails after artifact preservation. Every NLL delta and max/mean summary is printed with 17-digit formatting. Numeric deltas are descriptive: no bit-identity or cross-runtime performance claim and no new post-hoc tolerance.
6. **Legacy drift gate preserved:** `173c86bf` remote coverage passed but its local legacy reference gate failed at step 9728 (`abs_dnll=0.003967458 > 0.002`). That result remains FAIL and is not reclassified. The old scale32768 gate and tolerance are unchanged; this new profile does not reuse it as a post-hoc pass/fail reclassification.
7. **Trend visibility:** every periodic eval NLL and every uptick is printed. The prior late eval uptick and atomicAdd/nondeterministic-reduction drift remain visible for offline diagnosis; no uptick is hidden and no old gate is loosened.

## After the run

Yield for the pool push. Collect aggregate train/val NLL, positions/tokens, eval trend, elapsed time, VRAM, all checkpoint hashes/modes/steps, and exact repeat deltas into a mode-0600 report; private artifacts remain 0700/0600. Diagnose drift and the late uptick offline while the GPU run proceeds. A further 131072-step run remains held unless the strict 65536-step collection, eval trend, drift evidence, remaining CU, and checkpoint guards support it under the lead direction. Any later OD evaluation is eval-only, uses the latest inference fixes, and requires aggregate reports for independent lead rescore before any claim.
