#!/usr/bin/env python3
"""tools/nl1_stage2_containment_impact.py — WS-B2 PHASE 1 (seat
pod-nl1-containment): full-corpus containment-aware criterion-impact
analysis. Stages: fingerprint, candidates, verify, analyze, controls.

Implements exactly the predeclared plan
`private/pod-nl1-containment-evidence/00-ANALYSIS-PLAN.md` (SHA-pinned via
--plan-sha256, fail-closed). CPU/host only: no GPU, no pool submit, no
tokenizers, no packs, no OD access, no quarantined artifacts. The WS-B
split-assignment file is read only as the SHA-pinned REFERENCE baseline for
impact deltas (never as an input to any new grouping).

Determinism: all seeds derived from sha256 of fixed format strings; outputs
sorted; float metrics are exact Python double divisions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict
from itertools import combinations
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nl1_stage2_containment_common import (  # noqa: E402
    AnalysisError, BANDINGS, C_PERMS, C_SEED_FMT, EXPECTED, G1_BUCKET_CAP,
    G1_PAIR_CAP, G2_BUCKET_CAP, G2_EVENT_CAP, G2_VOTE_MIN, G3_BUCKET_CAP,
    G3_CHUNK, G3_EVENT_CAP, GRAM_W, GRID_TC, GRID_TJ, GRID_TS, H31_MASK,
    MH_PERMS, MH_TABLES, NEG_COUNT, NEG_SEED_FMT, P_PRIME, POS_SEED_FMT,
    POSCTRL_MIN_WORDS, POSCTRL_REPLACEMENT, PROVEN_PAIRS, ROLL_BASE,
    SCHEMA, SHINGLE_W, SPAN_COV_MAX, SPAN_J_MAX, STOP_COMP_CAP,
    STOP_EXCL_LOSS_FRAC, STOP_MOVED_FRAC, STOP_VAL_LOSS_FRAC, TRAIN_BUCKET_MAX,
    VAL_MAX, VAL_MIN, MASK64, Scratch, UnionFind, brute_longest_span,
    brute_top_blocks, cperm_coeffs, doc_text, fresh_dir, gram_hashes64,
    intersect_count, load_manifest, log_line, longest_span, mh_coeffs,
    minhash_signatures, nfc_normalize, pack_pair, pack_pair_int, pair_j_cov,
    pow_base, prefix_hashes, sha256_bytes, sha256_file, shingle_ids64,
    word_ids_of, words_of, write_exclusive,
)


# ---------------------------------------------------------------------------
# Stage fingerprint
# ---------------------------------------------------------------------------

_F = {}


def _init_fingerprint(coeffs_bytes: bytes, ccoeffs_bytes: bytes):
    _F["coeffs"] = np.frombuffer(coeffs_bytes, dtype=np.uint64).reshape(MH_TABLES, MH_PERMS, 2)
    _F["ccoeffs"] = np.frombuffer(ccoeffs_bytes, dtype=np.uint64).reshape(1, C_PERMS, 2)
    _F["cache"] = {}


def _fingerprint_one(rec: dict) -> dict:
    text = doc_text(rec)
    nfc = nfc_normalize(text)
    nfc_sha = sha256_bytes(nfc.encode("utf-8"))
    words = words_of(nfc)
    wids = word_ids_of(words, _F["cache"])
    P = prefix_hashes(wids)
    ids64 = shingle_ids64(words)
    h31 = (ids64 & np.uint64(H31_MASK)).astype(np.uint64)
    sigs = minhash_signatures(h31, _F["coeffs"])
    csigs = minhash_signatures(h31, _F["ccoeffs"])[0]
    grams = gram_hashes64(P)
    return {
        "ordinal": rec["_ordinal"], "nfc_sha": nfc_sha,
        "n_words": int(wids.size), "n_shingles": int(ids64.size),
        "n_grams": int(grams.size), "wids": wids, "P": P, "ids64": ids64,
        "grams": grams, "sigs": sigs, "csigs": csigs,
    }


def cmd_fingerprint(args) -> int:
    t0 = time.time()
    os.umask(0o077)
    records = load_manifest(args.manifest, args.manifest_sha256)
    n = len(records)
    for i, rec in enumerate(records):
        rec["_ordinal"] = i
    fresh_dir(args.scratch)
    log_path = os.path.join(args.evidence, f"06-run-log.{args.tag}.jsonl")
    if os.path.lexists(log_path):
        raise AnalysisError("OUTPUT_EXISTS", log_path)
    write_exclusive(log_path, b"")
    coeffs = mh_coeffs()
    ccoeffs = cperm_coeffs()
    log_line(log_path, {"stage": "fingerprint", "event": "start", "docs": n,
                        "jobs": args.jobs,
                        "code_sha256": sha256_file(os.path.abspath(__file__)),
                        "common_sha256": sha256_file(os.path.join(
                            os.path.dirname(os.path.abspath(__file__)),
                            "nl1_stage2_containment_common.py")),
                        "plan_sha256": args.plan_sha256,
                        "manifest_sha256": args.manifest_sha256})
    words_f = open(os.path.join(args.scratch, "words.u64"), "xb")
    prefix_f = open(os.path.join(args.scratch, "prefix.u64"), "xb")
    shingles_f = open(os.path.join(args.scratch, "shingles.u64"), "xb")
    grams_f = open(os.path.join(args.scratch, "grams64.u64"), "xb")
    words_off = [0]
    sh_off = [0]
    g_off = [0]
    meta = {"n": n, "docs": []}
    sigs_all = np.zeros((n, MH_TABLES, MH_PERMS), dtype=np.uint32)
    csigs_all = np.zeros((n, C_PERMS), dtype=np.uint32)
    try:
        with Pool(processes=args.jobs, initializer=_init_fingerprint,
                  initargs=(coeffs.tobytes(), ccoeffs.tobytes())) as pool:
            done = 0
            for fp in pool.imap(_fingerprint_one, records, chunksize=4):
                o = fp["ordinal"]
                if o != done:
                    raise AnalysisError("FINGERPRINT_ORDER", f"{o} != {done}")
                words_f.write(fp["wids"].tobytes())
                prefix_f.write(fp["P"].tobytes())
                shingles_f.write(fp["ids64"].tobytes())
                grams_f.write(fp["grams"].tobytes())
                words_off.append(words_off[-1] + fp["wids"].size)
                sh_off.append(sh_off[-1] + fp["ids64"].size)
                g_off.append(g_off[-1] + fp["grams"].size)
                sigs_all[o] = fp["sigs"]
                csigs_all[o] = fp["csigs"]
                meta["docs"].append({"ordinal": o, "nfc_sha": fp["nfc_sha"],
                                     "n_words": fp["n_words"],
                                     "n_shingles": fp["n_shingles"],
                                     "n_grams": fp["n_grams"]})
                done += 1
                if done % 10000 == 0:
                    log_line(log_path, {"stage": "fingerprint", "event": "progress",
                                        "done": done,
                                        "elapsed_s": round(time.time() - t0, 1)})
        if done != n:
            raise AnalysisError("FINGERPRINT_INCOMPLETE", f"{done} != {n}")
    finally:
        for f in (words_f, prefix_f, shingles_f, grams_f):
            f.close()
    with open(os.path.join(args.scratch, "sigs.u32"), "xb") as fh:
        fh.write(sigs_all.tobytes())
    with open(os.path.join(args.scratch, "csigs.u32"), "xb") as fh:
        fh.write(csigs_all.tobytes())
    for name, arr in (("words.off", np.array(words_off, dtype=np.int64)),
                      ("shingles.off", np.array(sh_off, dtype=np.int64)),
                      ("grams64.off", np.array(g_off, dtype=np.int64))):
        with open(os.path.join(args.scratch, name), "xb") as fh:
            fh.write(arr.tobytes())
    nw = np.array([d["n_words"] for d in meta["docs"]], dtype=np.int64)
    ns = np.array([d["n_shingles"] for d in meta["docs"]], dtype=np.int64)
    ng = np.array([d["n_grams"] for d in meta["docs"]], dtype=np.int64)
    meta["stats"] = {
        "docs": n,
        "total_words": int(nw.sum()), "total_shingles": int(ns.sum()),
        "total_grams64": int(ng.sum()),
        "words_min": int(nw.min()), "words_p50": int(np.percentile(nw, 50)),
        "words_p99": int(np.percentile(nw, 99)), "words_max": int(nw.max()),
        "shingles_min": int(ns.min()), "shingles_max": int(ns.max()),
        "docs_lt_5_words": int((nw < SHINGLE_W).sum()),
        "docs_lt_64_words": int((nw < GRAM_W).sum()),
        "docs_zero_shingles": int((ns == 0).sum()),
        "distinct_nfc_sha": len({d["nfc_sha"] for d in meta["docs"]}),
        "distinct_raw_sha": len({r["sha256"] for r in records}),
    }
    write_exclusive(os.path.join(args.scratch, "meta.json"),
                    json.dumps(meta, sort_keys=True).encode("utf-8"))
    for name in os.listdir(args.scratch):
        os.chmod(os.path.join(args.scratch, name), 0o600)
    log_line(log_path, {"stage": "fingerprint", "event": "done",
                        "elapsed_s": round(time.time() - t0, 1),
                        "stats": meta["stats"],
                        "scratch_sha256": {f: sha256_file(os.path.join(args.scratch, f))
                                           for f in sorted(os.listdir(args.scratch))}})
    print(json.dumps({"stage": "fingerprint", "done": n, "stats": meta["stats"],
                      "elapsed_s": round(time.time() - t0, 1)}))
    return 0


# ---------------------------------------------------------------------------
# Stage candidates
# ---------------------------------------------------------------------------

def gen_g1(sc: Scratch, log_path: str, tag: str) -> tuple[np.ndarray, dict]:
    """MinHash LSH with both predeclared bandings."""
    t0 = time.time()
    n = sc.n
    sigs = sc.sigs_matrix()
    n_shingles = np.array([d["n_shingles"] for d in sc.meta["docs"]], dtype=np.int64)
    valid = n_shingles > 0
    valid_idx = np.nonzero(valid)[0]
    pair_set: set[int] = set()
    stats = {"band_indexes": [], "skipped_buckets": 0, "max_bucket": 0}
    for t in range(MH_TABLES):
        for rows, bands in BANDINGS:
            for k in range(bands):
                sub = np.ascontiguousarray(sigs[valid_idx, t, k * rows:(k + 1) * rows])
                key = sub.view(np.dtype((np.void, rows * 4))).ravel()
                uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
                order = np.argsort(inv, kind="stable")
                sinv = inv[order]
                starts = np.nonzero(np.concatenate(([True], sinv[1:] != sinv[:-1])))[0]
                sizes = np.diff(np.concatenate((starts, [sinv.size])))
                bi = {"table": t, "rows": rows, "band": k,
                      "groups": int(len(starts)),
                      "max_bucket": int(sizes.max()) if sizes.size else 0,
                      "skipped_over_cap": 0}
                stats["max_bucket"] = max(stats["max_bucket"], bi["max_bucket"])
                for gi in range(len(starts)):
                    s = int(sizes[gi])
                    if s < 2:
                        continue
                    if s > G1_BUCKET_CAP:
                        bi["skipped_over_cap"] += 1
                        stats["skipped_buckets"] += 1
                        continue
                    members = valid_idx[order[starts[gi]:starts[gi] + s]]
                    for a, b in combinations(members.tolist(), 2):
                        pair_set.add(pack_pair_int(a, b))
                        if len(pair_set) > G1_PAIR_CAP:
                            raise AnalysisError("G1_PAIR_CAP", str(len(pair_set)))
                stats["band_indexes"].append(bi)
    if pair_set:
        packed = np.unique(np.array(sorted(pair_set), dtype=np.uint64))
    else:
        packed = np.zeros(0, dtype=np.uint64)
    stats["candidates"] = int(packed.size)
    stats["elapsed_s"] = round(time.time() - t0, 1)
    log_line(log_path, {"stage": "candidates", "channel": "G1", "tag": tag, "stats": stats})
    return packed, stats


def gen_g2(sc: Scratch, log_path: str, tag: str):
    """Containment min-shingle membership votes."""
    t0 = time.time()
    n = sc.n
    ccoeffs = cperm_coeffs()
    sh_off = sc.sh_off
    counts = np.diff(sh_off)
    total = int(sh_off[-1])
    valid = counts > 0
    docs_all = np.repeat(np.arange(n, dtype=np.uint32), counts)
    all_keys: list[np.ndarray] = []
    stats = {"perms": [], "skipped_lookups": 0, "max_lookup_bucket": 0,
             "total_events": 0}
    CHUNK = 40_000_000
    csigs = sc.csigs_matrix()
    for i in range(C_PERMS):
        a, b = int(ccoeffs[i, 0]), int(ccoeffs[i, 1])
        key_chunks = []
        for s in range(0, total, CHUNK):
            e = min(s + CHUNK, total)
            h = np.asarray(sc.shingles[s:e]) & np.uint64(H31_MASK)
            vals = ((h * np.uint64(a) + np.uint64(b)) % np.uint64(P_PRIME)).astype(np.uint32)
            keys = (vals.astype(np.uint64) << np.uint64(32)) | docs_all[s:e].astype(np.uint64)
            key_chunks.append(keys)
        keys = np.concatenate(key_chunks) if len(key_chunks) > 1 else key_chunks[0]
        del key_chunks
        keys.sort()
        q = csigs[:, i].astype(np.uint64) << np.uint64(32)
        los = np.searchsorted(keys, q, side="left")
        his = np.searchsorted(keys, q | np.uint64(0xFFFFFFFF), side="right")
        bucket_sizes = his - los
        stats["max_lookup_bucket"] = max(stats["max_lookup_bucket"], int(bucket_sizes.max()))
        perm_events = 0
        skipped = 0
        pa_list = []
        pb_list = []
        for d in range(n):
            if not valid[d]:
                continue
            bs = int(bucket_sizes[d])
            if bs == 0:
                continue
            if bs > G2_BUCKET_CAP:
                skipped += 1
                continue
            bucket = (keys[los[d]:his[d]] & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            bucket = bucket[bucket != np.uint32(d)]
            if bucket.size == 0:
                continue
            pa_list.append(np.full(bucket.size, d, dtype=np.uint32))
            pb_list.append(bucket)
            perm_events += int(bucket.size)
        stats["skipped_lookups"] += skipped
        stats["total_events"] += perm_events
        if stats["total_events"] > G2_EVENT_CAP:
            raise AnalysisError("G2_EVENT_CAP", str(stats["total_events"]))
        stats["perms"].append({"perm": i, "events": perm_events, "skipped": skipped})
        if pa_list:
            pa = np.concatenate(pa_list)
            pb = np.concatenate(pb_list)
            all_keys.append((pa.astype(np.uint64) << np.uint64(32)) | pb.astype(np.uint64))
        del keys
    if not all_keys:
        empty = np.zeros(0, dtype=np.uint64)
        stats["candidates"] = 0
        stats["elapsed_s"] = round(time.time() - t0, 1)
        log_line(log_path, {"stage": "candidates", "channel": "G2", "tag": tag, "stats": stats})
        return empty, empty.astype(np.uint8), empty.astype(np.uint8), stats
    allk = np.concatenate(all_keys)
    del all_keys
    uniq, votes = np.unique(allk, return_counts=True)
    del allk
    sel = votes >= G2_VOTE_MIN
    selk = uniq[sel]
    selv = votes[sel]
    da = (selk >> np.uint64(32)).astype(np.uint32)
    db = (selk & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    packed = pack_pair(da, db)
    upacked = np.unique(packed)
    v_ab = np.zeros(upacked.size, dtype=np.uint8)
    v_ba = np.zeros(upacked.size, dtype=np.uint8)
    slot = np.searchsorted(upacked, packed)
    forward = da < db
    np.add.at(v_ab, slot[forward], selv[forward].astype(np.uint8))
    np.add.at(v_ba, slot[~forward], selv[~forward].astype(np.uint8))
    stats["candidates"] = int(upacked.size)
    stats["ordered_pairs_with_votes"] = int(uniq.size)
    stats["elapsed_s"] = round(time.time() - t0, 1)
    log_line(log_path, {"stage": "candidates", "channel": "G2", "tag": tag, "stats": stats})
    return upacked, v_ab, v_ba, stats


def gen_g3(sc: Scratch, log_path: str, tag: str) -> tuple[np.ndarray, dict]:
    """Shared distinct 64-gram candidates."""
    t0 = time.time()
    n = sc.n
    g_off = sc.g_off
    total = int(g_off[-1])
    counts = np.diff(g_off)
    stats = {"total_gram_entries": total, "skipped_buckets": 0,
             "max_bucket": 0, "bucket_hist": {}, "pair_events": 0}
    if total == 0:
        stats["candidates"] = 0
        stats["elapsed_s"] = round(time.time() - t0, 1)
        log_line(log_path, {"stage": "candidates", "channel": "G3", "tag": tag, "stats": stats})
        return np.zeros(0, dtype=np.uint64), stats
    hashes = np.asarray(sc.grams)
    order = np.argsort(hashes, kind="stable")
    sh = hashes[order]
    docs_all = np.repeat(np.arange(n, dtype=np.uint32), counts)
    sd = docs_all[order]
    del hashes, order, docs_all
    new_bucket = np.empty(total, dtype=bool)
    new_bucket[0] = True
    new_bucket[1:] = sh[1:] != sh[:-1]
    starts = np.nonzero(new_bucket)[0]
    sizes = np.diff(np.concatenate((starts, [total])))
    del new_bucket
    stats["max_bucket"] = int(sizes.max())
    hist = {"1": 0, "2": 0, "3-5": 0, "6-10": 0, "11-100": 0,
            "101-1000": 0, "1001-4096": 0, ">4096": 0}
    for s in sizes.tolist():
        if s == 1:
            hist["1"] += 1
        elif s == 2:
            hist["2"] += 1
        elif s <= 5:
            hist["3-5"] += 1
        elif s <= 10:
            hist["6-10"] += 1
        elif s <= 100:
            hist["11-100"] += 1
        elif s <= 1000:
            hist["101-1000"] += 1
        elif s <= G3_BUCKET_CAP:
            hist["1001-4096"] += 1
        else:
            hist[">4096"] += 1
    stats["bucket_hist"] = hist
    stats["skipped_buckets"] = hist[">4096"]
    pair_chunks = []
    emitted = 0
    for s in range(0, total, G3_CHUNK):
        e = min(s + G3_CHUNK, total)
        pos = np.arange(s, e, dtype=np.int64)
        bid = np.searchsorted(starts, pos, side="right") - 1
        start_of = starts[bid]
        rank = pos - start_of
        size = sizes[bid]
        keep = (size >= 2) & (size <= G3_BUCKET_CAP) & (rank >= 1)
        if not keep.any():
            continue
        rep = rank[keep]
        a_pos = pos[keep]
        start_keep = start_of[keep]
        total_rep = int(rep.sum())
        emitted += total_rep
        if emitted > G3_EVENT_CAP:
            raise AnalysisError("G3_EVENT_CAP", str(emitted))
        offs = np.cumsum(rep)
        b_pos = (np.repeat(start_keep, rep)
                 + (np.arange(total_rep, dtype=np.int64) - np.repeat(offs - rep, rep)))
        a_docs = np.repeat(sd[a_pos], rep)
        b_docs = sd[b_pos]
        pair_chunks.append(pack_pair(a_docs, b_docs))
        del pos, bid, start_of, rank, size, keep, rep, a_pos, start_keep, offs, b_pos, a_docs, b_docs
    stats["pair_events"] = emitted
    if pair_chunks:
        allp = np.concatenate(pair_chunks)
        del pair_chunks
        uniq = np.unique(allp)
    else:
        uniq = np.zeros(0, dtype=np.uint64)
    stats["candidates"] = int(uniq.size)
    stats["elapsed_s"] = round(time.time() - t0, 1)
    log_line(log_path, {"stage": "candidates", "channel": "G3", "tag": tag, "stats": stats})
    return uniq, stats


def cmd_candidates(args) -> int:
    t0 = time.time()
    os.umask(0o077)
    sc = Scratch(args.scratch)
    log_path = os.path.join(args.evidence, f"06-run-log.{args.tag}.jsonl")
    if not os.path.lexists(log_path):
        raise AnalysisError("LOG_MISSING", log_path)
    out_npz = os.path.join(args.evidence, f"04-candidates.{args.tag}.npz")
    if os.path.lexists(out_npz):
        raise AnalysisError("OUTPUT_EXISTS", out_npz)
    g1, g1_stats = gen_g1(sc, log_path, args.tag)
    g2, v_ab, v_ba, g2_stats = gen_g2(sc, log_path, args.tag)
    g3, g3_stats = gen_g3(sc, log_path, args.tag)
    allp = np.concatenate([g1, g2, g3])
    pairs = np.unique(allp)
    del allp

    def tag_of(channel_sorted: np.ndarray) -> np.ndarray:
        if channel_sorted.size == 0:
            return np.zeros(pairs.size, dtype=bool)
        idx = np.searchsorted(channel_sorted, pairs)
        idxc = np.minimum(idx, channel_sorted.size - 1)
        return (idx < channel_sorted.size) & (channel_sorted[idxc] == pairs)

    t1 = tag_of(g1)
    t2 = tag_of(g2)
    t3 = tag_of(g3)
    vab = np.zeros(pairs.size, dtype=np.uint8)
    vba = np.zeros(pairs.size, dtype=np.uint8)
    if g2.size:
        idx = np.searchsorted(g2, pairs)
        idxc = np.minimum(idx, g2.size - 1)
        hit = (idx < g2.size) & (g2[idxc] == pairs)
        vab[hit] = v_ab[idxc[hit]]
        vba[hit] = v_ba[idxc[hit]]
    stats = {
        "schema": SCHEMA, "tag": args.tag,
        "g1": g1_stats, "g2": g2_stats, "g3": g3_stats,
        "union_candidates": int(pairs.size),
        "tag_counts": {"g1": int(t1.sum()), "g2": int(t2.sum()), "g3": int(t3.sum())},
        "elapsed_s": round(time.time() - t0, 1),
    }
    tmp = out_npz + ".tmp.npz"
    np.savez(tmp, pairs=pairs, tag_g1=t1, tag_g2=t2, tag_g3=t3,
             votes_ab=vab, votes_ba=vba)
    os.replace(tmp, out_npz)
    os.chmod(out_npz, 0o600)
    write_exclusive(os.path.join(args.evidence, f"04-candidate-stats.{args.tag}.json"),
                    json.dumps(stats, indent=1, sort_keys=True).encode("utf-8"))
    log_line(log_path, {"stage": "candidates", "event": "done", "tag": args.tag,
                        "union_candidates": int(pairs.size),
                        "elapsed_s": round(time.time() - t0, 1)})
    print(json.dumps({"stage": "candidates", "union": int(pairs.size),
                      "g1": int(g1.size), "g2": int(g2.size), "g3": int(g3.size),
                      "elapsed_s": round(time.time() - t0, 1)}))
    return 0


# ---------------------------------------------------------------------------
# Stage verify
# ---------------------------------------------------------------------------

_V = {}


def _init_verify(scratch: str, pairs_path: str, tags_path: str):
    sc = Scratch(scratch)
    _V["sc"] = sc
    _V["pairs"] = np.load(pairs_path)
    tz = np.load(tags_path)
    _V["tags"] = {k: tz[k] for k in tz.files}
    _V["cache"] = OrderedDict()
    maxw = max(d["n_words"] for d in sc.meta["docs"])
    arr = [1]
    pb = 1
    for _ in range(maxw):
        pb = (pb * ROLL_BASE) & MASK64
        arr.append(pb)
    _V["powb_arr"] = arr
    _V["powb"] = lambda L: _V["powb_arr"][L]


def _doc_data(o: int):
    cache = _V["cache"]
    if o in cache:
        cache.move_to_end(o)
        return cache[o]
    sc = _V["sc"]
    data = (sc.shingles_of(o), sc.words_of(o), sc.prefix_of(o))
    cache[o] = data
    if len(cache) > 512:
        cache.popitem(last=False)
    return data


def _verify_chunk(rng: tuple[int, int]) -> list[dict]:
    s, e = rng
    pairs = _V["pairs"]
    tags = _V["tags"]
    powb = _V["powb"]
    out = []
    for pi in range(s, e):
        p = int(pairs[pi])
        a = p >> 32
        b = p & 0xFFFFFFFF
        sa, wa, Pa = _doc_data(a)
        sb, wb, Pb = _doc_data(b)
        na, nb = int(sa.size), int(sb.size)
        inter = intersect_count(sa, sb)
        j, cov_ab, cov_ba = pair_j_cov(na, nb, inter)
        maxcov = cov_ab if cov_ab >= cov_ba else cov_ba
        span = -1
        if j < SPAN_J_MAX and maxcov < SPAN_COV_MAX:
            span = longest_span(Pa, wa, Pb, wb, powb)
        out.append({
            "a": a, "b": b, "na": na, "nb": nb, "inter": inter,
            "j": j, "cov_ab": cov_ab, "cov_ba": cov_ba, "span": span,
            "g1": bool(tags["tag_g1"][pi]), "g2": bool(tags["tag_g2"][pi]),
            "g3": bool(tags["tag_g3"][pi]),
            "v_ab": int(tags["votes_ab"][pi]), "v_ba": int(tags["votes_ba"][pi]),
        })
    return out


def cmd_verify(args) -> int:
    t0 = time.time()
    os.umask(0o077)
    log_path = os.path.join(args.evidence, f"06-run-log.{args.tag}.jsonl")
    cand_npz = os.path.join(args.evidence, f"04-candidates.{args.tag}.npz")
    if not os.path.lexists(cand_npz):
        raise AnalysisError("CANDIDATES_MISSING", cand_npz)
    data = np.load(cand_npz)
    pairs = data["pairs"]
    np.save(os.path.join(args.scratch, "v_pairs.npy"), pairs)
    np.savez(os.path.join(args.scratch, "v_tags.npz"),
             **{k: data[k] for k in ("tag_g1", "tag_g2", "tag_g3", "votes_ab", "votes_ba")})
    out_jsonl = os.path.join(args.evidence, f"03-verified-pairs.{args.tag}.jsonl")
    out_npz = os.path.join(args.evidence, f"03-verified.{args.tag}.npz")
    for p in (out_jsonl, out_npz):
        if os.path.lexists(p):
            raise AnalysisError("OUTPUT_EXISTS", p)
    log_line(log_path, {"stage": "verify", "event": "start", "tag": args.tag,
                        "candidates": int(pairs.size), "jobs": args.jobs})
    n = pairs.size
    chunk = 4000
    ranges = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]
    fields = ("a", "b", "na", "nb", "inter", "span", "g1", "g2", "g3", "v_ab", "v_ba")
    cols: dict[str, list] = {k: [] for k in fields}
    cols["j"] = []
    cols["cov_ab"] = []
    cols["cov_ba"] = []
    span_computed = 0
    with open(out_jsonl, "xb") as fh, Pool(
            processes=args.jobs, initializer=_init_verify,
            initargs=(args.scratch,
                      os.path.join(args.scratch, "v_pairs.npy"),
                      os.path.join(args.scratch, "v_tags.npz"))) as pool:
        done = 0
        for chunk_recs in pool.imap(_verify_chunk, ranges):
            for r in chunk_recs:
                fh.write(json.dumps(r, sort_keys=True).encode("utf-8") + b"\n")
                for k in fields:
                    cols[k].append(r[k])
                cols["j"].append(r["j"])
                cols["cov_ab"].append(r["cov_ab"])
                cols["cov_ba"].append(r["cov_ba"])
                if r["span"] >= 0:
                    span_computed += 1
            done += len(chunk_recs)
            if done % 200000 < chunk:
                log_line(log_path, {"stage": "verify", "event": "progress",
                                    "done": done, "of": n,
                                    "elapsed_s": round(time.time() - t0, 1)})
    os.chmod(out_jsonl, 0o600)
    if done != n:
        raise AnalysisError("VERIFY_INCOMPLETE", f"{done} != {n}")
    arr = {k: np.array(cols[k]) for k in fields}
    arr["j"] = np.array(cols["j"], dtype=np.float64)
    arr["cov_ab"] = np.array(cols["cov_ab"], dtype=np.float64)
    arr["cov_ba"] = np.array(cols["cov_ba"], dtype=np.float64)
    tmp = out_npz + ".tmp.npz"
    np.savez(tmp, **arr)
    os.replace(tmp, out_npz)
    os.chmod(out_npz, 0o600)
    log_line(log_path, {"stage": "verify", "event": "done", "tag": args.tag,
                        "verified": n, "span_computed": span_computed,
                        "elapsed_s": round(time.time() - t0, 1),
                        "jsonl_sha256": sha256_file(out_jsonl)})
    print(json.dumps({"stage": "verify", "verified": n, "span_computed": span_computed,
                      "elapsed_s": round(time.time() - t0, 1)}))
    return 0


# ---------------------------------------------------------------------------
# Stage analyze
# ---------------------------------------------------------------------------

def load_baseline(path: str, expect_sha: str) -> tuple[list[str], list[int]]:
    actual = sha256_file(path)
    if actual != expect_sha:
        raise AnalysisError("BASELINE_SHA_MISMATCH", f"got {actual} want {expect_sha}")
    splits = []
    groups = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                splits.append(r["split"])
                groups.append(r["group"])
    return splits, groups


def size_bucket(s: int) -> str:
    if s == 1:
        return "1"
    if s == 2:
        return "2"
    if s <= 5:
        return "3-5"
    if s <= 10:
        return "6-10"
    if s <= 50:
        return "11-50"
    if s <= 200:
        return "51-200"
    if s <= 500:
        return "201-500"
    if s <= 1000:
        return "501-1000"
    return ">1000"


def cmd_analyze(args) -> int:
    t0 = time.time()
    os.umask(0o077)
    log_path = os.path.join(args.evidence, f"06-run-log.{args.tag}.jsonl")
    sc = Scratch(args.scratch)
    n = sc.n
    records = load_manifest(args.manifest, args.manifest_sha256)
    src_sha = [r["sha256"] for r in records]
    base_splits, base_groups = load_baseline(args.baseline, args.baseline_sha256)
    if len(base_splits) != n:
        raise AnalysisError("BASELINE_LEN", f"{len(base_splits)} != {n}")
    ver = np.load(os.path.join(args.evidence, f"03-verified.{args.tag}.npz"))
    a = ver["a"].astype(np.int64)
    b = ver["b"].astype(np.int64)
    j = ver["j"]
    cov_ab = ver["cov_ab"]
    cov_ba = ver["cov_ba"]
    span = ver["span"].astype(np.int64)
    maxcov = np.maximum(cov_ab, cov_ba)
    g1 = ver["g1"].astype(bool)
    g2 = ver["g2"].astype(bool)
    g3 = ver["g3"].astype(bool)
    m = a.size
    by_raw: dict[str, list[int]] = {}
    for i, s in enumerate(src_sha):
        by_raw.setdefault(s, []).append(i)
    nfc_shas = [d["nfc_sha"] for d in sc.meta["docs"]]
    by_nfc: dict[str, list[int]] = {}
    for i, s in enumerate(nfc_shas):
        by_nfc.setdefault(s, []).append(i)
    c1c2_edges = 0
    for buckets in (by_raw, by_nfc):
        for members in buckets.values():
            if len(members) > 1:
                c1c2_edges += len(members) - 1
    c1_groups = sum(1 for v in by_raw.values() if len(v) > 1)
    c2_groups = sum(1 for v in by_nfc.values() if len(v) > 1)
    packed_all = pack_pair(a.astype(np.uint32), b.astype(np.uint32))
    order = np.argsort(packed_all, kind="stable")
    sorted_packed = packed_all[order]
    pair_index = {}
    for pr in PROVEN_PAIRS:
        key = pack_pair_int(pr[0], pr[1])
        idx = int(np.searchsorted(sorted_packed, np.uint64(key)))
        if idx < m and int(sorted_packed[idx]) == key:
            pair_index[pr] = int(order[idx])
        else:
            pair_index[pr] = -1
    base_val = sum(1 for s in base_splits if s == "val")
    base_train = n - base_val
    a_list = a.tolist()
    b_list = b.tolist()
    cross = np.array([base_splits[x] != base_splits[y] for x, y in zip(a_list, b_list)])
    anchors = {
        "cross_split_verified_pairs": int(cross.sum()),
        "cross_j_in_075_080": int((cross & (j >= 0.75) & (j < 0.80)).sum()),
        "cross_j_ge_080": int((cross & (j >= 0.80)).sum()),
        "cross_maxcov_ge_090": int((cross & (maxcov >= 0.90)).sum()),
        "cross_maxcov_ge_075": int((cross & (maxcov >= 0.75)).sum()),
        "cross_max_j": float(j[cross].max()) if cross.any() else 0.0,
        "reviewer_reference": {
            "cross_j_in_075_080": 86, "cross_j_ge_080": 0,
            "cross_maxcov_ge_090": 300, "cross_maxcov_ge_075": 7942,
            "cross_max_j": 0.7985751295336787,
            "source": ("reviewer-nl1-data REVIEW.md section 6 / "
                       "19-maxj-band-analysis.txt / 24-containment-analysis.txt"),
        },
    }
    if cross.any():
        imax = int(np.argmax(np.where(cross, j, -1.0)))
        anchors["cross_max_j_pair"] = [int(a[imax]), int(b[imax])]
    combos = [(t_j, t_c, t_s) for t_j in GRID_TJ for t_c in GRID_TC for t_s in GRID_TS]
    results = []
    for (t_j, t_c, t_s) in combos:
        tc0 = time.time()
        edge = (j >= t_j) | (maxcov >= t_c) | ((span >= t_s) & (span >= 0))
        eidx = np.nonzero(edge)[0]
        uf = UnionFind(n)
        for buckets in (by_raw, by_nfc):
            for members in buckets.values():
                if len(members) > 1:
                    first = members[0]
                    for other in members[1:]:
                        uf.union(first, other)
        for x, y in zip(a[eidx].tolist(), b[eidx].tolist()):
            uf.union(x, y)
        roots = [uf.find(i) for i in range(n)]
        comp: dict[int, list[int]] = {}
        for i, r in enumerate(roots):
            comp.setdefault(r, []).append(i)
        groups = list(comp.values())
        n_comp = len(groups)
        multi = [g for g in groups if len(g) > 1]
        hist = {}
        for g in groups:
            bkt = size_bucket(len(g))
            hist[bkt] = hist.get(bkt, 0) + 1
        top = sorted(((len(g), g) for g in groups), key=lambda t: -t[0])[:5]
        top5 = [{"size": s, "members_head": g[:20],
                 "members_sha256": sha256_bytes("\n".join(str(x) for x in g).encode())}
                for s, g in top]
        split_of = [""] * n
        n_train = 0
        for g in groups:
            gkey = sha256_bytes("\n".join(sorted(src_sha[x] for x in g)).encode("utf-8"))
            bucket = int(gkey[:8], 16) % 100
            sp = "train" if bucket < TRAIN_BUCKET_MAX else "val"
            for x in g:
                split_of[x] = sp
            if sp == "train":
                n_train += len(g)
        n_val = n - n_train
        val_frac = n_val / n
        moved_t2v = sum(1 for i in range(n) if base_splits[i] == "train" and split_of[i] == "val")
        moved_v2t = sum(1 for i in range(n) if base_splits[i] == "val" and split_of[i] == "train")
        excl_loss = sum(len(g) - 1 for g in multi)
        largest = max((len(g) for g in groups), default=0)
        stops = {
            "giant_component_over_500": bool(largest > STOP_COMP_CAP),
            "val_loss_over_50pct_of_baseline_val": bool(moved_v2t > STOP_VAL_LOSS_FRAC * base_val),
            "total_moved_over_5pct_corpus": bool((moved_t2v + moved_v2t) > STOP_MOVED_FRAC * n),
            "exclusion_loss_over_2pct_corpus": bool(excl_loss > STOP_EXCL_LOSS_FRAC * n),
            "val_fraction_outside_band": bool(not (VAL_MIN <= val_frac <= VAL_MAX)),
        }
        req = {}
        for pr, pi in pair_index.items():
            name = f"{pr[0]}x{pr[1]}"
            if pi < 0:
                req[name] = {"in_verified_table": False, "edge": False}
            else:
                req[name] = {
                    "in_verified_table": True, "edge": bool(edge[pi]),
                    "j": float(j[pi]), "maxcov": float(maxcov[pi]),
                    "span": int(span[pi]),
                }
        results.append({
            "t_j": t_j, "t_c": t_c, "t_s": t_s,
            "edges": int(eidx.size),
            "edges_by_channel": {"g1": int((edge & g1).sum()),
                                 "g2": int((edge & g2).sum()),
                                 "g3": int((edge & g3).sum())},
            "c1c2_edges": c1c2_edges,
            "components": n_comp, "multi_doc_components": len(multi),
            "size_histogram": hist, "largest_component": largest,
            "top5_components": top5,
            "train_docs": n_train, "val_docs": n_val,
            "val_fraction": val_frac,
            "val_in_band": bool(VAL_MIN <= val_frac <= VAL_MAX),
            "moved_train_to_val": moved_t2v, "moved_val_to_train": moved_v2t,
            "net_val_delta": n_val - base_val,
            "exclusion_loss_keep_one_policy": excl_loss,
            "stop_flags": stops, "any_stop": any(stops.values()),
            "required_pairs": req,
            "elapsed_s": round(time.time() - tc0, 1),
        })
        log_line(log_path, {"stage": "analyze", "event": "combo", "tag": args.tag,
                            "t_j": t_j, "t_c": t_c, "t_s": t_s,
                            "edges": int(eidx.size), "components": n_comp,
                            "largest": largest, "val_fraction": round(val_frac, 5),
                            "any_stop": any(stops.values())})
    out = {
        "schema": SCHEMA, "tag": args.tag,
        "baseline": {
            "path": args.baseline, "sha256": args.baseline_sha256,
            "role": ("REFERENCE-ONLY current-state baseline for impact deltas; "
                     "NOT an input to any new grouping"),
            "train_docs": base_train, "val_docs": base_val,
            "val_fraction": base_val / n, "groups": len(set(base_groups)),
        },
        "c1_exact_raw_groups": c1_groups, "c2_exact_nfc_groups": c2_groups,
        "c1c2_edges": c1c2_edges, "verified_pairs": int(m),
        "anchors": anchors, "grid": results,
        "grid_params": {"t_j": list(GRID_TJ), "t_c": list(GRID_TC),
                        "t_s": list(GRID_TS), "g2_vote_min": G2_VOTE_MIN,
                        "c_perms": C_PERMS},
        "stop_rules": {
            "giant_component_cap": STOP_COMP_CAP,
            "val_loss_frac_of_baseline_val": STOP_VAL_LOSS_FRAC,
            "total_moved_frac_of_corpus": STOP_MOVED_FRAC,
            "exclusion_loss_frac_of_corpus": STOP_EXCL_LOSS_FRAC,
            "val_band": [VAL_MIN, VAL_MAX],
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = os.path.join(args.evidence, f"02-impact-grid.{args.tag}.json")
    write_exclusive(out_path, json.dumps(out, indent=1, sort_keys=True).encode("utf-8"))
    log_line(log_path, {"stage": "analyze", "event": "done", "tag": args.tag,
                        "combos": len(results), "elapsed_s": round(time.time() - t0, 1),
                        "output_sha256": sha256_file(out_path)})
    print(json.dumps({"stage": "analyze", "combos": len(results),
                      "anchors": anchors, "elapsed_s": round(time.time() - t0, 1)}))
    return 0


# ---------------------------------------------------------------------------
# Stage controls
# ---------------------------------------------------------------------------

def synth_doc_words(kind: str, k: int, sc: Scratch, records: list[dict]):
    """Deterministic synthetic control pair (word lists)."""
    n = sc.n

    def draw_seed(tag: str) -> int:
        kk = 0
        while True:
            digest = hashlib.sha256(
                POS_SEED_FMT.format(kind=tag, k=kk).encode()).digest()
            cand = int.from_bytes(digest[:4], "little") % n
            kk += 1
            if sc.meta["docs"][cand]["n_words"] >= POSCTRL_MIN_WORDS:
                return cand

    if kind == "sym":
        m = [20, 30, 43, 75, 150][k % 5]
        seed = draw_seed(f"sym{k}")
        words = words_of(nfc_normalize(doc_text(records[seed])))
        variant = list(words)
        for pos in range(m - 1, len(variant), m):
            variant[pos] = POSCTRL_REPLACEMENT
        return words, variant
    if kind == "cont":
        frac = [1.0, 0.95, 0.90, 0.85, 0.80][k % 5]
        seed = draw_seed(f"cont{k}")
        words = words_of(nfc_normalize(doc_text(records[seed])))
        block = words[500:2500]
        keep = int(len(block) * frac)
        carrier = list(block[:keep])
        fi = 0
        while len(carrier) < 12000:
            carrier.append(f"zzqfiller{fi}")
            fi += 1
        return block, carrier
    if kind == "span":
        S = [64, 100, 200, 300, 500][k % 5]
        shared = [f"zzqshared{i}" for i in range(S)]
        wa = ([f"zzqfa{i}" for i in range(1500)] + shared
              + [f"zzqfa2{i}" for i in range(1200)])
        wb = ([f"zzqfb{i}" for i in range(1200)] + shared
              + [f"zzqfb2{i}" for i in range(1500)])
        return wa, wb
    raise AnalysisError("BAD_KIND", kind)


def words_to_arrays(words: list[str]):
    cache: dict = {}
    wids = word_ids_of(words, cache)
    P = prefix_hashes(wids)
    ids64 = shingle_ids64(words)
    return wids, P, ids64


def gen_sim_g1(ids_a: np.ndarray, ids_b: np.ndarray, coeffs: np.ndarray) -> bool:
    ha = (ids_a & np.uint64(H31_MASK)).astype(np.uint64)
    hb = (ids_b & np.uint64(H31_MASK)).astype(np.uint64)
    sa = minhash_signatures(ha, coeffs)
    sb = minhash_signatures(hb, coeffs)
    for t in range(MH_TABLES):
        for rows, bands in BANDINGS:
            for k in range(bands):
                if np.array_equal(sa[t, k * rows:(k + 1) * rows],
                                  sb[t, k * rows:(k + 1) * rows]):
                    return True
    return False


def gen_sim_g2(ids_a: np.ndarray, ids_b: np.ndarray, ccoeffs: np.ndarray):
    """Simulate G2 votes for an in-memory pair: (votes_a2b, votes_b2a)."""
    ha = (ids_a & np.uint64(H31_MASK)).astype(np.uint64)
    hb = (ids_b & np.uint64(H31_MASK)).astype(np.uint64)

    def votes(h_src: np.ndarray, h_dst: np.ndarray) -> int:
        if h_src.size == 0 or h_dst.size == 0:
            return 0
        v = 0
        for i in range(C_PERMS):
            a, b = int(ccoeffs[i, 0]), int(ccoeffs[i, 1])
            vals_src = (h_src * np.uint64(a) + np.uint64(b)) % np.uint64(P_PRIME)
            m = int(vals_src.min())
            vals_dst = (h_dst * np.uint64(a) + np.uint64(b)) % np.uint64(P_PRIME)
            if m in set(vals_dst.tolist()):
                v += 1
        return v

    return votes(ha, hb), votes(hb, ha)


def gen_sim_g3(P_a: np.ndarray, P_b: np.ndarray) -> bool:
    ga = gram_hashes64(P_a)
    gb = gram_hashes64(P_b)
    if ga.size == 0 or gb.size == 0:
        return False
    return bool(np.isin(ga, gb).any())


def cmd_controls(args) -> int:
    t0 = time.time()
    os.umask(0o077)
    log_path = os.path.join(args.evidence, f"06-run-log.{args.tag}.jsonl")
    sc = Scratch(args.scratch)
    n = sc.n
    records = load_manifest(args.manifest, args.manifest_sha256)
    ver = np.load(os.path.join(args.evidence, f"03-verified.{args.tag}.npz"))
    a = ver["a"].astype(np.int64)
    b = ver["b"].astype(np.int64)
    j = ver["j"]
    cov_ab = ver["cov_ab"]
    cov_ba = ver["cov_ba"]
    span = ver["span"].astype(np.int64)
    maxcov = np.maximum(cov_ab, cov_ba)
    packed_all = pack_pair(a.astype(np.uint32), b.astype(np.uint32))
    order = np.argsort(packed_all, kind="stable")
    sorted_packed = packed_all[order]

    def find_pair(x: int, y: int) -> int:
        key = pack_pair_int(x, y)
        idx = int(np.searchsorted(sorted_packed, np.uint64(key)))
        if idx < a.size and int(sorted_packed[idx]) == key:
            return int(order[idx])
        return -1

    t_j, t_c, t_s = args.tj, args.tc, args.ts
    coeffs = mh_coeffs()
    ccoeffs = cperm_coeffs()
    powb_cache = {0: 1}

    def powb(L: int) -> int:
        if L not in powb_cache:
            powb_cache[L] = pow_base(L)
        return powb_cache[L]

    out: dict = {"schema": SCHEMA, "tag": args.tag,
                 "proposed_thresholds": {"t_j": t_j, "t_c": t_c, "t_s": t_s,
                                          "g2_vote_min": G2_VOTE_MIN}}
    proven = []
    all_proven_ok = True
    for pr in PROVEN_PAIRS:
        x, y = pr
        exp = EXPECTED[pr]
        pi = find_pair(x, y)
        rec = {"pair": [x, y], "in_verified_table": pi >= 0}
        if pi >= 0:
            sa, sb = sc.shingles_of(x), sc.shingles_of(y)
            wa, wb = sc.words_of(x), sc.words_of(y)
            Pa, Pb = sc.prefix_of(x), sc.prefix_of(y)
            inter = intersect_count(sa, sb)
            jj, _cxa, _cxb = pair_j_cov(int(sa.size), int(sb.size), inter)
            cov_of = {x: (inter / int(sa.size)) if sa.size else 0.0,
                      y: (inter / int(sb.size)) if sb.size else 0.0}
            blocks = brute_top_blocks(wa, wb, 5)
            span_exact = longest_span(Pa, wa, Pb, wb, powb)
            checks = {
                "j_equal": abs(jj - exp["j"]) < 1e-15,
                "inter_equal": inter == exp["inter"],
                "words_equal": (int(wa.size) == exp["words"][x]
                                and int(wb.size) == exp["words"][y]),
                "shingles_equal": (int(sa.size) == exp["shingles"][x]
                                   and int(sb.size) == exp["shingles"][y]),
                "cov_equal": all(abs(cov_of[o] - exp["cov_of"][o]) < 1e-15
                                 for o in (x, y)),
                "blocks_equal": tuple(blocks) == tuple(exp["blocks"]),
                "span_equals_longest_block": span_exact == exp["blocks"][0],
                "table_j_equal": abs(float(j[pi]) - exp["j"]) < 1e-15,
                "table_span_consistent": (int(span[pi]) == exp["blocks"][0]
                                          or int(span[pi]) == -1),
            }
            edge = bool((j[pi] >= t_j) or (maxcov[pi] >= t_c)
                        or (span[pi] >= t_s and span[pi] >= 0))
            cand = bool(ver["g1"][pi] or ver["g2"][pi] or ver["g3"][pi])
            rec.update({
                "measured": {"j": jj, "inter": inter, "cov_of": cov_of,
                             "blocks": blocks, "span": span_exact,
                             "words": {x: int(wa.size), y: int(wb.size)},
                             "shingles": {x: int(sa.size), y: int(sb.size)}},
                "table": {"j": float(j[pi]), "cov_ab": float(cov_ab[pi]),
                          "cov_ba": float(cov_ba[pi]), "span": int(span[pi]),
                          "g1": bool(ver["g1"][pi]), "g2": bool(ver["g2"][pi]),
                          "g3": bool(ver["g3"][pi]),
                          "v_ab": int(ver["v_ab"][pi]),
                          "v_ba": int(ver["v_ba"][pi])},
                "checks": checks, "candidate": cand,
                "edge_at_proposed": edge,
                "pass": bool(all(checks.values()) and cand and edge),
            })
            all_proven_ok = all_proven_ok and rec["pass"]
        else:
            rec["pass"] = False
            all_proven_ok = False
        proven.append(rec)
    out["proven_pairs"] = proven
    out["proven_pairs_all_pass"] = bool(all_proven_ok)

    synth = []
    for kind, count in (("sym", 10), ("cont", 10), ("span", 10)):
        for k in range(count):
            wa_words, wb_words = synth_doc_words(kind, k, sc, records)
            wa, Pa, ia = words_to_arrays(wa_words)
            wb, Pb, ib = words_to_arrays(wb_words)
            inter = intersect_count(ia, ib)
            jj, cxa, cxb = pair_j_cov(int(ia.size), int(ib.size), inter)
            mc = max(cxa, cxb)
            sp = brute_longest_span(wa, wb)
            g1c = gen_sim_g1(ia, ib, coeffs)
            vab, vba = gen_sim_g2(ia, ib, ccoeffs)
            g2c = (vab >= G2_VOTE_MIN) or (vba >= G2_VOTE_MIN)
            g3c = gen_sim_g3(Pa, Pb)
            cand = g1c or g2c or g3c
            above = {"t_j": bool(jj >= t_j), "t_c": bool(mc >= t_c),
                     "t_s": bool(sp >= t_s)}
            edge = above["t_j"] or above["t_c"] or above["t_s"]
            blocking_fail = bool((above["t_j"] or above["t_c"] or above["t_s"])
                                 and not (cand and edge))
            synth.append({
                "kind": kind, "k": k,
                "true": {"j": jj, "cov_ab": cxa, "cov_ba": cxb,
                         "maxcov": mc, "span": sp},
                "generated": {"g1": bool(g1c), "g2": bool(g2c),
                              "g3": bool(g3c), "votes_ab": vab,
                              "votes_ba": vba, "candidate": bool(cand)},
                "above_proposed": above, "edge_at_proposed": bool(edge),
                "blocking_fail": blocking_fail,
            })
    out["synthetic_positives"] = synth
    out["synthetic_blocking_failures"] = sum(1 for s in synth if s["blocking_fail"])
    recall = {}
    for thr_name, pred in (("t_j", lambda s: s["true"]["j"] >= t_j),
                           ("t_c", lambda s: s["true"]["maxcov"] >= t_c),
                           ("t_s", lambda s: s["true"]["span"] >= t_s)):
        subset = [s for s in synth if pred(s)]
        if not subset:
            recall[thr_name] = {"controls": 0}
            continue
        recall[thr_name] = {
            "controls": len(subset),
            "candidate_overall": sum(1 for s in subset if s["generated"]["candidate"]),
            "candidate_g1": sum(1 for s in subset if s["generated"]["g1"]),
            "candidate_g2": sum(1 for s in subset if s["generated"]["g2"]),
            "candidate_g3": sum(1 for s in subset if s["generated"]["g3"]),
            "edge_at_proposed": sum(1 for s in subset if s["edge_at_proposed"]),
        }
    out["measured_recall_at_proposed"] = recall

    negs = []
    k = 0
    while len(negs) < NEG_COUNT:
        digest = hashlib.sha256(NEG_SEED_FMT.format(k=k).encode()).digest()
        x = int.from_bytes(digest[:4], "little") % n
        y = int.from_bytes(digest[4:8], "little") % n
        k += 1
        if x == y:
            continue
        sa, sb = sc.shingles_of(x), sc.shingles_of(y)
        wa, wb = sc.words_of(x), sc.words_of(y)
        Pa, Pb = sc.prefix_of(x), sc.prefix_of(y)
        inter = intersect_count(sa, sb)
        jj, cxa, cxb = pair_j_cov(int(sa.size), int(sb.size), inter)
        mc = max(cxa, cxb)
        sp = longest_span(Pa, wa, Pb, wb, powb)
        if jj >= 0.5 or mc >= 0.5 or sp >= GRAM_W:
            continue
        pi = find_pair(x, y)
        edge = False
        if pi >= 0:
            edge = bool((j[pi] >= t_j) or (maxcov[pi] >= t_c)
                        or (span[pi] >= t_s and span[pi] >= 0))
        negs.append({"pair": [x, y], "k": k - 1, "j": jj, "maxcov": mc,
                     "span": sp, "in_verified_table": pi >= 0,
                     "edge_at_proposed": edge, "pass": bool(not edge)})
    out["negative_controls"] = negs
    out["negative_controls_all_pass"] = all(ng["pass"] for ng in negs)

    n0a = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet "
           "kilo lima mike november oscar papa quebec romeo sierra tango").split()
    n0b = ("xray yankee zulu wang vista union tango sierra romeo quebec "
           "pokemon alpha2 bravo2 charlie2 delta2 echo2 foxtrot2 golf2").split()
    wa, Pa, ia = words_to_arrays(n0a)
    wb, Pb, ib = words_to_arrays(n0b)
    inter = intersect_count(ia, ib)
    jj, cxa, cxb = pair_j_cov(int(ia.size), int(ib.size), inter)
    g1c = gen_sim_g1(ia, ib, coeffs)
    vab, vba = gen_sim_g2(ia, ib, ccoeffs)
    g3c = gen_sim_g3(Pa, Pb)
    out["n0_synthetic_disjoint"] = {
        "j": jj, "cov_ab": cxa, "cov_ba": cxb,
        "g1": bool(g1c), "g2": bool(vab >= G2_VOTE_MIN or vba >= G2_VOTE_MIN),
        "g3": bool(g3c),
        "pass": bool(jj == 0.0 and cxa == 0.0 and cxb == 0.0 and not g1c
                     and vab == 0 and vba == 0 and not g3c),
    }

    edge = (j >= t_j) | (maxcov >= t_c) | ((span >= t_s) & (span >= 0))
    eidx = np.nonzero(edge)[0]
    uf = UnionFind(n)
    by_raw: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        by_raw.setdefault(r["sha256"], []).append(i)
    nfc_shas = [d["nfc_sha"] for d in sc.meta["docs"]]
    by_nfc: dict[str, list[int]] = {}
    for i, s in enumerate(nfc_shas):
        by_nfc.setdefault(s, []).append(i)
    for buckets in (by_raw, by_nfc):
        for members in buckets.values():
            if len(members) > 1:
                for other in members[1:]:
                    uf.union(members[0], other)
    for x, y in zip(a[eidx].tolist(), b[eidx].tolist()):
        uf.union(x, y)
    comp_ok = True
    for pr in PROVEN_PAIRS:
        if pr[0] >= n or pr[1] >= n:
            comp_ok = False
            continue
        if uf.find(pr[0]) != uf.find(pr[1]):
            comp_ok = False
    for ng in negs:
        x, y = ng["pair"]
        if uf.find(x) == uf.find(y):
            ng["pass"] = False
            ng["same_component"] = True
            comp_ok = False
    out["negative_controls_all_pass"] = all(ng["pass"] for ng in negs)
    out["component_check_at_proposed"] = {
        "proven_pairs_same_component_and_negatives_separate": comp_ok,
        "edges": int(eidx.size),
    }
    out["all_blocking_pass"] = bool(
        out["proven_pairs_all_pass"]
        and out["synthetic_blocking_failures"] == 0
        and out["negative_controls_all_pass"]
        and out["n0_synthetic_disjoint"]["pass"]
        and comp_ok)
    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(args.evidence, f"05-controls.{args.tag}.json")
    write_exclusive(out_path, json.dumps(out, indent=1, sort_keys=True).encode("utf-8"))
    log_line(log_path, {"stage": "controls", "event": "done", "tag": args.tag,
                        "all_blocking_pass": out["all_blocking_pass"],
                        "elapsed_s": out["elapsed_s"],
                        "output_sha256": sha256_file(out_path)})
    print(json.dumps({"stage": "controls",
                      "all_blocking_pass": out["all_blocking_pass"],
                      "proven_all_pass": out["proven_pairs_all_pass"],
                      "synth_blocking_failures": out["synthetic_blocking_failures"],
                      "neg_all_pass": out["negative_controls_all_pass"],
                      "recall": recall, "elapsed_s": out["elapsed_s"]}))
    return 0 if out["all_blocking_pass"] else 2


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--manifest", required=True)
        p.add_argument("--manifest-sha256", required=True)
        p.add_argument("--plan", required=True)
        p.add_argument("--plan-sha256", required=True)
        p.add_argument("--evidence", required=True)
        p.add_argument("--scratch", required=True)
        p.add_argument("--tag", required=True)
        p.add_argument("--jobs", type=int, default=24)

    p = sub.add_parser("fingerprint")
    common(p)
    p.set_defaults(func=cmd_fingerprint)
    p = sub.add_parser("candidates")
    common(p)
    p.set_defaults(func=cmd_candidates)
    p = sub.add_parser("verify")
    common(p)
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("analyze")
    common(p)
    p.add_argument("--baseline", required=True)
    p.add_argument("--baseline-sha256", required=True)
    p.set_defaults(func=cmd_analyze)
    p = sub.add_parser("controls")
    common(p)
    p.add_argument("--tj", type=float, required=True)
    p.add_argument("--tc", type=float, required=True)
    p.add_argument("--ts", type=int, required=True)
    p.set_defaults(func=cmd_controls)

    args = parser.parse_args(argv)
    try:
        if sha256_file(args.plan) != args.plan_sha256:
            raise AnalysisError("PLAN_SHA_MISMATCH")
        return args.func(args)
    except AnalysisError as exc:
        print(json.dumps({"error": exc.code, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
