#!/usr/bin/env python3
"""WS-B2 build-r3: exact (row_sha256,len) cross-split row check with the lead
ruling's all-UNK exception (WSB2-R3-RULING.md, "Incumbent all-UNK ruling").

Performs a FULL INDEPENDENT REPLAY of the pack row generation: re-encodes all
77,812 pinned sources with the pinned arm tokenizer (reusing the producer's
own _init_worker/_encode_one for exact replication), reconstructs every row
exactly as ShardWriter/cmd_build do, and verifies the actual row-links files
match the reconstruction field-by-field. Then:

- lists EVERY all-UNK row (every valid token == [UNK]) per split;
- computes the exact (row_sha256,len) train/val key intersection;
- classifies each colliding key: all-UNK rows are EXCEPTED (listed with
  owning srcs); any collision involving a row with a non-UNK valid token is a
  HARD STOP. NL1 gets no exception: any collision is a hard stop.
- denial checks: every row src_sha256 in the manifest set, not in the
  quarantine list, group/split consistent with the pinned assignment;
- build-a/build-b determinism (row-links SHA equality + replay equality).

Usage:
  python3 tools/nl1_build_rowcheck_r3.py <out.json> <assign> <assign-sha> \
      <arm> <vocab> <vocab-sha> <module path> <module sha> [<module2 path> <module2 sha>] \
      <dir-a> <dir-b> [jobs]
"""
import array
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402
import nl1_stage1_lm_pack as P  # noqa: E402  (producer: exact replication)

MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
MANIFEST_SHA = "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"
QUARANTINE_LIST = ("/home/carlid/dev/m5-external-data/scout-cycle02-20261223"
                   "/pmc-cc0-5g-survivor-reaudit-20261223/manifest/"
                   "quarantine-exclusion-sha256.txt")
QUARANTINE_LIST_SHA = "8bcf057d335f31bbc9aaa1d8806202134d0f26fc0cf2e1ee8abf7223bc8acd6e"
RULING_R3 = ("/home/carlid/dev/m5-rig/private/lead-nl1-data-review-v1"
             "/WSB2-R3-RULING.md")
RULING_R3_SHA = "24ff1d079e2a5ddeac8ad403965b9f0593ed66d8fbec6054ca836c40f14a3cd7"
ALL_UNK_LIST_CAP = 500


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    argv = sys.argv[1:]
    if len(argv) < 10:
        print("usage: rowcheck_r3 <out.json> <assign> <assign-sha> <arm> <vocab> "
              "<vocab-sha> <mod path> <mod sha> [<mod2 path> <mod2 sha>] <dir-a> <dir-b> [jobs]")
        return 2
    out_path, assign_path, assign_sha, arm = argv[0], argv[1], argv[2], argv[3]
    vocab_path, vocab_sha = argv[4], argv[5]
    # parse from the end: optional trailing jobs int, then dir-b, dir-a; the
    # remaining leading args are module path/sha pairs
    rest = argv[6:]
    jobs = 12
    if rest and rest[-1].isdigit():
        jobs = int(rest[-1]); rest = rest[:-1]
    dir_b, dir_a = rest[-1], rest[-2]
    mod_args = rest[:-2]
    if len(mod_args) % 2 != 0 or not mod_args:
        print("FATAL bad module args")
        return 2
    modules = [(mod_args[k], mod_args[k + 1]) for k in range(0, len(mod_args), 2)]

    if arm not in P.ARM_PINS:
        print(f"FATAL unknown arm {arm}")
        return 2
    pins = P.ARM_PINS[arm]
    if vocab_sha != pins["vocab_sha256"]:
        print("FATAL vocab pin mismatch vs ARM_PINS")
        return 2
    if sys.byteorder != "little":
        print("FATAL unsupported byteorder")
        return 2
    for path, want in ((MANIFEST, MANIFEST_SHA), (QUARANTINE_LIST, QUARANTINE_LIST_SHA),
                       (assign_path, assign_sha), (vocab_path, vocab_sha),
                       (RULING_R3, RULING_R3_SHA)):
        got = C.sha256_file(path)
        if got != want:
            print(f"FATAL pin mismatch {path}: {got} != {want}")
            return 2
    for mp, ms in modules:
        got = C.sha256_file(mp)
        if got != ms:
            print(f"FATAL module pin mismatch {mp}: {got} != {ms}")
            return 2

    records = P.load_manifest(MANIFEST, MANIFEST_SHA)
    for i, rec in enumerate(records):
        rec["_ordinal"] = i
    n = len(records)
    assignment = P.load_split_assignment(assign_path, assign_sha, records)
    quarantine = {l.strip() for l in open(QUARANTINE_LIST, encoding="utf-8") if l.strip()}
    src_set = {r["sha256"] for r in records}

    # ---- full independent replay of row generation ---------------------------
    role_image = pins["role_image_sha256"]
    unk_id_pin = pins["unk_id"]
    expected = {"train": [], "val": []}
    encode_errors = []
    unk_token_id = None
    with Pool(processes=jobs, initializer=P._init_worker,
              initargs=(arm, vocab_path, vocab_sha, modules, role_image, unk_id_pin)) as pool:
        # unk token id from the vocab actually loaded in workers; read here too
        vocab_json = json.loads(open(vocab_path, encoding="utf-8").read())
        unk_token_id = vocab_json.get("[UNK]", -1)
        for ordinal, ids, unk, code in pool.imap(P._encode_one, records, chunksize=8):
            if code:
                encode_errors.append({"ordinal": ordinal, "code": code})
                continue
            group, split = assignment[ordinal]
            start = 0
            while start < len(ids):
                chunk = ids[start:start + P.T_SEQ]
                row_sha = P.sha256_bytes(array.array("H", chunk).tobytes())
                all_unk = (unk_token_id >= 0
                           and all(t == unk_token_id for t in chunk))
                expected[split].append({
                    "src": ordinal, "tok_start": start, "tok_end": start + len(chunk),
                    "len": len(chunk), "row_sha256": row_sha, "all_unk": all_unk,
                    "group": group,
                })
                start += len(chunk)

    report = {
        "schema": "nl1-build-rowcheck-r3-v1",
        "ruling": "WSB2-R3-RULING.md all-UNK exception",
        "arm": arm,
        "unk_token_id": unk_token_id,
        "unk_id_pin": unk_id_pin,
        "assignment": {"path": assign_path, "sha256": assign_sha},
        "manifest_sha256": MANIFEST_SHA,
        "quarantine_list_sha256": QUARANTINE_LIST_SHA,
        "ruling_sha256": RULING_R3_SHA,
        "vocab_sha256": vocab_sha,
        "tokenizer_modules": [{"path": p, "sha256": s} for p, s in modules],
        "producer_sha256": C.sha256_file(os.path.abspath(__file__)),
        "pack_producer_sha256": C.sha256_file(os.path.abspath(P.__file__)),
        "generated_utc": C.now_utc(),
        "replay": {"encode_errors": encode_errors[:20],
                   "encode_error_count": len(encode_errors),
                   "expected_rows": {s: len(expected[s]) for s in ("train", "val")}},
        "builds": {},
    }
    all_ok = not encode_errors

    # all-UNK rows listing (from the replay)
    all_unk_rows = {s: [r for r in expected[s] if r["all_unk"]] for s in ("train", "val")}
    report["all_unk_rows"] = {
        s: {"count": len(all_unk_rows[s]),
            "rows": [{k: r[k] for k in ("src", "tok_start", "len", "row_sha256")}
                     for r in all_unk_rows[s][:ALL_UNK_LIST_CAP]],
            "truncated": len(all_unk_rows[s]) > ALL_UNK_LIST_CAP}
        for s in ("train", "val")}

    # per-build-dir verification against actual row-links
    link_shas = {}
    for d in (dir_a, dir_b):
        name = os.path.basename(os.path.dirname(d)) + "/" + os.path.basename(d)
        entry = {"dir": d}
        rep_path = os.path.join(d, "report.json")
        if not os.path.exists(rep_path):
            entry["error"] = "missing report.json"
            all_ok = False
            report["builds"][name] = entry
            continue
        rep = json.loads(open(rep_path).read())
        entry["counts"] = rep.get("counts")
        ok = True
        actual = {}
        for split in ("train", "val"):
            p = os.path.join(d, f"row-links-{split}.jsonl")
            if not os.path.exists(p):
                entry[f"missing_row_links_{split}"] = True
                ok = False
                continue
            actual_sha = C.sha256_file(p)
            want_sha = (rep.get("row_links_sha256") or {}).get(split)
            if actual_sha != want_sha:
                entry[f"row_links_sha_mismatch_{split}"] = {"got": actual_sha, "want": want_sha}
                ok = False
            link_shas.setdefault(name, {})[split] = actual_sha
            lines = load_jsonl(p)
            actual[split] = lines
            exp = expected[split]
            if len(lines) != len(exp):
                entry[f"row_count_mismatch_{split}"] = {"actual": len(lines), "expected": len(exp)}
                ok = False
            mismatches = []
            bad_src = bad_quar = bad_group = bad_split = 0
            for idx, (act, exp_row) in enumerate(zip(lines, exp)):
                if (act.get("src") != exp_row["src"]
                        or act.get("tok_start") != exp_row["tok_start"]
                        or act.get("len") != exp_row["len"]
                        or act.get("row_sha256") != exp_row["row_sha256"]):
                    if len(mismatches) < 10:
                        mismatches.append({"row_index": idx, "actual": {k: act.get(k) for k in
                                                             ("src", "tok_start", "len", "row_sha256")},
                                           "expected": {k: exp_row[k] for k in
                                                        ("src", "tok_start", "len", "row_sha256")}})
                    ok = False
                if act.get("src_sha256") not in src_set:
                    bad_src += 1
                if act.get("src_sha256") in quarantine:
                    bad_quar += 1
                a = assignment[act["src"]] if 0 <= act.get("src", -1) < n else None
                if a is None or a[0] != act.get("group"):
                    bad_group += 1
                if a is None or a[1] != split:
                    bad_split += 1
            if mismatches:
                entry[f"replay_mismatches_{split}"] = mismatches
            entry[f"bad_src_{split}"] = bad_src
            entry[f"quarantine_hits_{split}"] = bad_quar
            entry[f"bad_group_{split}"] = bad_group
            entry[f"bad_split_{split}"] = bad_split
            if bad_src or bad_quar or bad_group or bad_split:
                ok = False
        # disjointness with all-UNK exception
        if "train" in actual and "val" in actual:
            keys = {}
            for split in ("train", "val"):
                s = {}
                for act, exp_row in zip(actual[split], expected[split]):
                    s[(act["row_sha256"], act["len"])] = exp_row["all_unk"]
                keys[split] = s
            inter = set(keys["train"]) & set(keys["val"])
            excepted, hard = [], []
            for k in sorted(inter):
                all_unk = keys["train"][k] and keys["val"][k]
                owners = {
                    "train": [r["src"] for r, e in zip(actual["train"], expected["train"])
                              if (r["row_sha256"], r["len"]) == k],
                    "val": [r["src"] for r, e in zip(actual["val"], expected["val"])
                            if (r["row_sha256"], r["len"]) == k],
                }
                rec = {"row_sha256": k[0], "len": k[1], "all_unk": bool(all_unk),
                       "owners": owners}
                (excepted if all_unk else hard).append(rec)
            entry["cross_split_key_intersection"] = len(inter)
            entry["excepted_all_unk_collisions"] = excepted
            entry["hard_stop_non_unk_collisions"] = hard
            if arm == "nl1":
                # NL1: zero collisions, no exception
                if inter:
                    entry["nl1_zero_collision_violation"] = True
                    ok = False
            else:
                if hard:
                    ok = False
        entry["pass"] = bool(ok)
        all_ok = all_ok and ok
        report["builds"][name] = entry

    # determinism a vs b
    names = sorted(link_shas)
    det = {}
    if len(names) == 2:
        same = all(link_shas[names[0]].get(s) == link_shas[names[1]].get(s)
                   for s in ("train", "val"))
        det = {"row_links_identical": bool(same),
               "a": link_shas[names[0]], "b": link_shas[names[1]]}
        if not same:
            all_ok = False
    report["determinism"] = det

    hard_total = sum(len(e.get("hard_stop_non_unk_collisions", []))
                     for e in report["builds"].values())
    nl1_viol = any(e.get("nl1_zero_collision_violation") for e in report["builds"].values())
    if nl1_viol:
        report["verdict"] = "STOP__NL1_ZERO_COLLISION_VIOLATION"
    elif hard_total:
        report["verdict"] = "STOP__NON_UNK_COLLISION"
    elif not all_ok:
        report["verdict"] = "ISSUES__REPLAY_OR_DENIAL"
    else:
        report["verdict"] = "PASS__R3_ROWCHECK__ALL_UNK_EXCEPTION_ONLY"
    report["all_pass"] = bool(all_ok and not hard_total and not nl1_viol)
    report["hard_stop_non_unk_collision_count"] = hard_total

    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({
        "verdict": report["verdict"],
        "arm": arm,
        "all_unk_rows": {s: report["all_unk_rows"][s]["count"] for s in ("train", "val")},
        "builds": {k: {"pass": v.get("pass"),
                       "intersection": v.get("cross_split_key_intersection"),
                       "excepted": len(v.get("excepted_all_unk_collisions", [])),
                       "hard_stop": len(v.get("hard_stop_non_unk_collisions", []))}
                   for k, v in report["builds"].items()},
        "determinism": report["determinism"].get("row_links_identical"),
        "report_sha256": C.sha256_file(out_path),
    }, indent=1))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
