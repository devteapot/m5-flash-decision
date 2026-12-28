#!/usr/bin/env python3
"""WS-B2 build: independent fourth-path full-corpus scan (ruling item 3).

Label-free generation (no journal labels anywhere in generation or flagging):
  FP-1  MinHash LSH with independent r2 seeds
        (nl1-stage2-build-r2/lsh/table{t}/perm{i}), 2 tables x 128 perms,
        bandings 8x16 and 4x32, bucket cap 100k (skip+log), pair cap 20M.
  FP-2  shared distinct 150-word-gram index (exact recall for span>=150;
        structurally different from phase-1 G3's 64-gram index), bucket cap
        4096 (skip+log), pair cap 200M.
  FP-3  containment min-shingle membership votes with independent r2 seeds
        (nl1-stage2-build-r2/cperm{i}), 8 perms, votes >= 3, lookup bucket
        cap 5000 (skip+log), event cap 300M.

Candidates are filtered to cross-split pairs (NEW assignment) and
exact-verified (J, both directional coverages). Span>=150 is confirmed by
direct word-id comparison for FP-2 pairs (C._confirm_span); FP-2 has exact
recall for span>=150, so non-FP-2 pairs have span<150 (unless a bucket was
skipped, which fails the scan closed). Label-free leak flag:
J>=0.70 OR span>=150 OR maxcov>=0.75 (0.75 is the lowest coverage threshold
in the adopted policy, applied label-free to every pair).

Checks (all fail-closed):
  - any bucket skip in any channel -> INCOMPLETE
  - flagged cross-split pair that is an adopted-policy edge -> BLOCKING
    (grouping violation; labels used for this reporting classification only)
  - exact-metric disagreement with the sealed verified table -> BLOCKING
  - sealed span>=150 pair missing from FP-2 (two-way exact-recall check)
    -> BLOCKING
Flagged cross-split non-edges are emitted for content review (substantive
or mixed finding blocks pack acceptance per ruling stop semantics).

Outputs (build-r1/scan/, 0700/0600):
  fourthpath-flagged.jsonl, fourthpath-report.json
"""
import json
import os
import sys
import time
from itertools import combinations
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
BUILD = f"{EVID}/build-r1"
SCAN = f"{BUILD}/scan"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
MANIFEST_SHA = "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"
VERIFIED_NPZ = ("/home/carlid/dev/m5-rig/private/pod-nl1-containment-evidence"
                "/03-verified.r1.npz")
VERIFIED_NPZ_SHA = "384567e3ad0c89f0663d8c6ff16c492edabd4a5f5b72af09baed9209839f9ed9"
LABELS = f"{BUILD}/journal-labels.jsonl"
LABELS_SHA = "e7cd1575c599a59f1bce8909d15b9cdd061bea64681548f14d8c44cae510b139"
ASSIGN = f"{BUILD}/groups/split-assignment.jsonl"
ASSIGN_SHA = "0114933e1ccf92c3a536d781210961dbf30d70e95355b3f2d4bbb769686290c4"
RULING = ("/home/carlid/dev/m5-rig/private/lead-nl1-data-review-v1"
          "/WSB2-BUILD-RULING-20261228.md")
RULING_SHA = "1a0f1f904f959c2ee65a37064bbacd0518c45a299eb2cbf85b60eb2c8ab7515d"

T_J, T_S, T_C_SAME, T_C_CROSS = 0.70, 150, 0.85, 0.75
FLAG_J, FLAG_COV = 0.70, 0.75
FP1_SEED = "nl1-stage2-build-r2/lsh/table{t}/perm{i}"
FP3_SEED = "nl1-stage2-build-r2/cperm{i}"
SPAN_GRAM = 150
FP1_BUCKET_CAP = 100_000
FP1_PAIR_CAP = 20_000_000
FP2_BUCKET_CAP = 4_096
FP2_PAIR_CAP = 200_000_000
FP3_BUCKET_CAP = 5_000
FP3_EVENT_CAP = 300_000_000
FP3_VOTE_MIN = 3
JOBS = 24
CHUNK = 40_000_000
P_CACHE_MAX = 20_000

_F = {}


def _init(coeffs_bytes, ccoeffs_bytes):
    _F["coeffs"] = np.frombuffer(coeffs_bytes, dtype=np.uint64).reshape(2, 128, 2)
    _F["ccoeffs"] = np.frombuffer(ccoeffs_bytes, dtype=np.uint64).reshape(1, 8, 2)
    _F["cache"] = {}


def _fp_one(rec):
    text = C.doc_text(rec)
    nfc = C.nfc_normalize(text)
    words = C.words_of(nfc)
    wids = C.word_ids_of(words, _F["cache"])
    P = C.prefix_hashes(wids)
    ids64 = C.shingle_ids64(words)
    h31 = (ids64 & np.uint64(C.H31_MASK)).astype(np.uint64)
    sigs = C.minhash_signatures(h31, _F["coeffs"])
    csigs = C.minhash_signatures(h31, _F["ccoeffs"])[0]
    if wids.size >= SPAN_GRAM:
        g = C.window_hashes(P, SPAN_GRAM, C.pow_base(SPAN_GRAM))
        grams = np.unique(g)
    else:
        grams = np.zeros(0, dtype=np.uint64)
    # wids are NOT returned (recomputed lazily in the verify phase) to keep
    # main-process memory bounded during the index phases.
    return {"ordinal": rec["_ordinal"], "ids64": ids64,
            "grams": grams, "sigs": sigs, "csigs": csigs}


def write_0600(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)


def main():
    t0 = time.time()
    os.umask(0o077)
    for path, want in ((MANIFEST, MANIFEST_SHA), (VERIFIED_NPZ, VERIFIED_NPZ_SHA),
                       (LABELS, LABELS_SHA), (ASSIGN, ASSIGN_SHA),
                       (RULING, RULING_SHA)):
        got = C.sha256_file(path)
        if got != want:
            print(f"FATAL pin mismatch {path}: {got} want {want}")
            return 2

    records = [json.loads(l) for l in open(MANIFEST, encoding="utf-8") if l.strip()]
    n = len(records)
    for i, r in enumerate(records):
        r["_ordinal"] = i
    src_sha = [r["sha256"] for r in records]

    labels = {}
    for line in open(LABELS, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            labels[r["ordinal"]] = r["journal_key"]
    assign = [json.loads(l) for l in open(ASSIGN, encoding="utf-8") if l.strip()]
    split_arr = np.array([x["split"] for x in assign])
    group_of = [x["group"] for x in assign]
    lab = [labels.get(i) for i in range(n)]

    coeffs = np.zeros((2, 128, 2), dtype=np.uint64)
    for t in range(2):
        for i in range(128):
            a, b = C.perm_coeffs(FP1_SEED.format(t=t, i=i))
            coeffs[t, i, 0] = a
            coeffs[t, i, 1] = b
    ccoeffs = np.zeros((1, 8, 2), dtype=np.uint64)
    for i in range(8):
        a, b = C.perm_coeffs(FP3_SEED.format(i=i))
        ccoeffs[0, i, 0] = a
        ccoeffs[0, i, 1] = b

    # ---- fingerprint (parallel, ordered) -------------------------------------
    print("fingerprinting...", flush=True)
    sh_all = []
    gr_all = []
    s_off = [0]; g_off = [0]
    sigs_all = np.zeros((n, 2, 128), dtype=np.uint32)
    csigs_all = np.zeros((n, 8), dtype=np.uint32)
    pool = Pool(processes=JOBS, initializer=_init,
                initargs=(coeffs.tobytes(), ccoeffs.tobytes()))
    try:
        done = 0
        for fp in pool.imap(_fp_one, records, chunksize=4):
            o = fp["ordinal"]
            if o != done:
                print(f"FATAL fingerprint order {o} != {done}")
                pool.terminate()
                return 2
            sh_all.append(fp["ids64"])
            gr_all.append(fp["grams"])
            s_off.append(s_off[-1] + fp["ids64"].size)
            g_off.append(g_off[-1] + fp["grams"].size)
            sigs_all[o] = fp["sigs"]
            csigs_all[o] = fp["csigs"]
            done += 1
            if done % 20000 == 0:
                print(f"  fingerprinted {done}/{n} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        pool.terminate()
        pool.join()
        del pool
        import gc
        gc.collect()
    sh_all = np.concatenate(sh_all) if sh_all else np.zeros(0, np.uint64)
    gr_all = np.concatenate(gr_all) if gr_all else np.zeros(0, np.uint64)
    s_off = np.array(s_off, dtype=np.int64)
    g_off = np.array(g_off, dtype=np.int64)
    print(f"fingerprint done ({time.time()-t0:.0f}s): "
          f"shingles={sh_all.size} grams150={gr_all.size}", flush=True)

    def shingles_of(o):
        return sh_all[s_off[o]:s_off[o + 1]]

    # word ids are recomputed lazily (verify phase only) to bound memory
    _wid_cache = {}
    _wid_word_cache = {}

    def wids_of(o):
        v = _wid_cache.get(o)
        if v is None:
            if len(_wid_cache) >= P_CACHE_MAX:
                _wid_cache.clear()
            text = C.doc_text(records[o])
            nfc = C.nfc_normalize(text)
            words = C.words_of(nfc)
            v = C.word_ids_of(words, _wid_word_cache)
            _wid_cache[o] = v
        return v

    # ---- FP-1: r2 MinHash LSH ------------------------------------------------
    print("FP-1 r2 LSH...", flush=True)
    t1 = time.time()
    n_shingles = np.diff(s_off)
    valid_idx = np.nonzero(n_shingles > 0)[0]
    pair_set = set()
    fp1_stats = {"skipped_buckets": 0, "skipped_bucket_docs": [],
                 "max_bucket": 0, "band_indexes": 0}
    for t in range(2):
        for rows, bands in C.BANDINGS:
            for k in range(bands):
                sub = np.ascontiguousarray(sigs_all[valid_idx, t, k * rows:(k + 1) * rows])
                key = sub.view(np.dtype((np.void, rows * 4))).ravel()
                uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
                order = np.argsort(inv, kind="stable")
                sinv = inv[order]
                starts = np.nonzero(np.concatenate(([True], sinv[1:] != sinv[:-1])))[0]
                sizes = np.diff(np.concatenate((starts, [sinv.size])))
                fp1_stats["band_indexes"] += 1
                if sizes.size:
                    fp1_stats["max_bucket"] = max(fp1_stats["max_bucket"], int(sizes.max()))
                for gi in np.nonzero(sizes >= 2)[0].tolist():
                    s = int(sizes[gi])
                    if s > FP1_BUCKET_CAP:
                        fp1_stats["skipped_buckets"] += 1
                        if len(fp1_stats["skipped_bucket_docs"]) < 2000:
                            mem = valid_idx[order[starts[gi]:starts[gi] + s]]
                            fp1_stats["skipped_bucket_docs"].extend(
                                mem.tolist()[:2000 - len(fp1_stats["skipped_bucket_docs"])])
                        continue
                    members = valid_idx[order[starts[gi]:starts[gi] + s]]
                    for x, y in combinations(members.tolist(), 2):
                        pair_set.add(C.pack_pair_int(x, y))
                        if len(pair_set) > FP1_PAIR_CAP:
                            print("FATAL FP1_PAIR_CAP")
                            return 2
    fp1 = np.unique(np.array(sorted(pair_set), dtype=np.uint64)) if pair_set \
        else np.zeros(0, dtype=np.uint64)
    del pair_set
    fp1_stats["candidates"] = int(fp1.size)
    fp1_stats["elapsed_s"] = round(time.time() - t1, 1)
    print(f"FP-1 done: {fp1.size} candidates ({fp1_stats['elapsed_s']}s) "
          f"skips={fp1_stats['skipped_buckets']} max_bucket={fp1_stats['max_bucket']}",
          flush=True)

    # ---- FP-2: 150-gram exact span channel ------------------------------------
    # Lossless grouping: map each distinct FULL-64-bit gram hash to a dense id
    # (< 2^32 distinct grams), then pack (gram_id << 32) | doc. (Packing the
    # raw 64-bit gram with the doc id would truncate the gram to 32 bits.)
    print("FP-2 150-gram index...", flush=True)
    t2 = time.time()
    docs_all_g = np.repeat(np.arange(n, dtype=np.uint32), np.diff(g_off))
    uk, inv = np.unique(gr_all, return_inverse=True)
    distinct_grams = int(uk.size)
    del uk, gr_all
    if distinct_grams >= (1 << 32):
        print("FATAL distinct grams >= 2^32, lossless packing impossible")
        return 2
    # in-place packing to bound temporaries: inv(int64) -> uint32 -> uint64
    inv32 = inv.astype(np.uint32)
    del inv
    keys = inv32.astype(np.uint64)
    del inv32
    keys <<= np.uint64(32)
    keys |= docs_all_g          # in-place, safe cast uint32 -> uint64
    del docs_all_g
    keys.sort()
    gids = keys >> np.uint64(32)
    change = np.empty(gids.size, dtype=bool)
    change[0] = True
    change[1:] = gids[1:] != gids[:-1]
    starts = np.nonzero(change)[0]
    sizes = np.diff(np.concatenate((starts, [keys.size])))
    del gids, change
    fp2_stats = {"skipped_buckets": 0, "skipped_bucket_docs": [],
                 "max_bucket": int(sizes.max()) if sizes.size else 0,
                 "distinct_grams": distinct_grams,
                 "total_gram_entries": int(keys.size)}
    pair_set2 = set()
    for gi in np.nonzero(sizes >= 2)[0].tolist():
        s = int(sizes[gi])
        st = int(starts[gi])
        if s > FP2_BUCKET_CAP:
            fp2_stats["skipped_buckets"] += 1
            if len(fp2_stats["skipped_bucket_docs"]) < 2000:
                mem = np.unique((keys[st:st + s] & np.uint64(0xFFFFFFFF)).astype(np.uint32))
                fp2_stats["skipped_bucket_docs"].extend(
                    mem.tolist()[:2000 - len(fp2_stats["skipped_bucket_docs"])])
            continue
        members = (keys[st:st + s] & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        for x, y in combinations(members.tolist(), 2):
            pair_set2.add(C.pack_pair_int(int(x), int(y)))
            if len(pair_set2) > FP2_PAIR_CAP:
                print("FATAL FP2_PAIR_CAP")
                return 2
    fp2 = np.unique(np.array(sorted(pair_set2), dtype=np.uint64)) if pair_set2 \
        else np.zeros(0, dtype=np.uint64)
    del pair_set2, keys, starts, sizes
    fp2_stats["candidates"] = int(fp2.size)
    fp2_stats["elapsed_s"] = round(time.time() - t2, 1)
    print(f"FP-2 done: {fp2.size} candidates ({fp2_stats['elapsed_s']}s) "
          f"skips={fp2_stats['skipped_buckets']} max_bucket={fp2_stats['max_bucket']}",
          flush=True)

    # ---- FP-3: r2 containment votes -------------------------------------------
    print("FP-3 r2 containment votes...", flush=True)
    t3 = time.time()
    counts = np.diff(s_off)
    total = int(s_off[-1])
    valid = counts > 0
    docs_all = np.repeat(np.arange(n, dtype=np.uint32), counts)
    fp3_stats = {"skipped_lookups": 0, "skipped_lookup_docs": [],
                 "max_lookup_bucket": 0, "total_events": 0, "perms": []}
    all_keys = []
    for i in range(8):
        a = np.uint64(int(ccoeffs[0, i, 0]))
        b = np.uint64(int(ccoeffs[0, i, 1]))
        key_chunks = []
        for s in range(0, total, CHUNK):
            e = min(s + CHUNK, total)
            h = (sh_all[s:e] & np.uint64(C.H31_MASK)).astype(np.uint64)
            vals = ((h * a + b) % np.uint64(C.P_PRIME)).astype(np.uint32)
            kk = (vals.astype(np.uint64) << np.uint64(32)) | docs_all[s:e].astype(np.uint64)
            key_chunks.append(kk)
        keys3 = np.concatenate(key_chunks) if len(key_chunks) > 1 else key_chunks[0]
        del key_chunks
        keys3.sort()
        q = csigs_all[:, i].astype(np.uint64) << np.uint64(32)
        los = np.searchsorted(keys3, q, side="left")
        his = np.searchsorted(keys3, q | np.uint64(0xFFFFFFFF), side="right")
        bucket_sizes = his - los
        fp3_stats["max_lookup_bucket"] = max(fp3_stats["max_lookup_bucket"],
                                             int(bucket_sizes.max()))
        perm_events = 0
        skipped = 0
        pa_list = []; pb_list = []
        for d in range(n):
            if not valid[d]:
                continue
            bs = int(bucket_sizes[d])
            if bs == 0:
                continue
            if bs > FP3_BUCKET_CAP:
                skipped += 1
                if len(fp3_stats["skipped_lookup_docs"]) < 2000:
                    fp3_stats["skipped_lookup_docs"].append(d)
                continue
            bucket = (keys3[los[d]:his[d]] & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            bucket = np.unique(bucket[bucket != np.uint32(d)])
            if bucket.size == 0:
                continue
            pa_list.append(np.full(bucket.size, d, dtype=np.uint32))
            pb_list.append(bucket)
            perm_events += int(bucket.size)
        fp3_stats["skipped_lookups"] += skipped
        fp3_stats["total_events"] += perm_events
        if fp3_stats["total_events"] > FP3_EVENT_CAP:
            print("FATAL FP3_EVENT_CAP")
            return 2
        fp3_stats["perms"].append({"perm": i, "events": perm_events, "skipped": skipped})
        if pa_list:
            pa = np.concatenate(pa_list)
            pb = np.concatenate(pb_list)
            all_keys.append((pa.astype(np.uint64) << np.uint64(32)) | pb.astype(np.uint64))
        del keys3
        print(f"  FP-3 perm {i} done ({time.time()-t3:.0f}s)", flush=True)
    if all_keys:
        allk = np.concatenate(all_keys)
        del all_keys
        uniq, votes = np.unique(allk, return_counts=True)
        del allk
        sel = votes >= FP3_VOTE_MIN
        selk = uniq[sel]
        da = (selk >> np.uint64(32)).astype(np.uint32)
        db = (selk & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        fp3 = np.unique(C.pack_pair(da, db))
        fp3_stats["ordered_pairs_with_votes"] = int(uniq.size)
        del uniq, votes, selk, da, db
    else:
        fp3 = np.zeros(0, dtype=np.uint64)
    fp3_stats["candidates"] = int(fp3.size)
    fp3_stats["elapsed_s"] = round(time.time() - t3, 1)
    print(f"FP-3 done: {fp3.size} candidates ({fp3_stats['elapsed_s']}s) "
          f"skips={fp3_stats['skipped_lookups']} "
          f"max_lookup={fp3_stats['max_lookup_bucket']}", flush=True)

    # ---- sealed table ---------------------------------------------------------
    z = np.load(VERIFIED_NPZ)
    s_a = z["a"].astype(np.int64); s_b = z["b"].astype(np.int64)
    s_j = z["j"].astype(np.float64)
    s_cov_ab = z["cov_ab"].astype(np.float64)
    s_cov_ba = z["cov_ba"].astype(np.float64)
    s_span = z["span"].astype(np.int64)
    s_packed = C.pack_pair(s_a.astype(np.uint32), s_b.astype(np.uint32))
    s_order = np.argsort(s_packed, kind="stable")
    s_packed_sorted = s_packed[s_order]
    n_sealed = int(s_packed.size)

    # two-way span-channel exact-recall check: every sealed span>=150 pair
    # must appear in FP-2 candidates
    span_sel = np.nonzero(s_span >= SPAN_GRAM)[0]
    span_packed = s_packed[span_sel]
    pos = np.searchsorted(fp2, span_packed)
    posc = np.minimum(pos, max(fp2.size - 1, 0))
    hit = (pos < fp2.size) & (fp2[posc] == span_packed) if fp2.size else \
        np.zeros(span_packed.size, dtype=bool)
    span_misses = span_sel[~hit]
    span_miss_pairs = [[int(s_a[i]), int(s_b[i]), int(s_span[i])]
                       for i in span_misses[:200].tolist()]

    # ---- union, cross-split filter, exact verify, label-free flag --------------
    print("union + verify...", flush=True)
    t4 = time.time()
    cand = np.unique(np.concatenate([fp1, fp2, fp3]))
    da = (cand >> np.uint64(32)).astype(np.int64)
    db = (cand & np.uint64(0xFFFFFFFF)).astype(np.int64)
    cs_mask = split_arr[da] != split_arr[db]
    cs_cand = cand[cs_mask]
    cs_da = da[cs_mask]; cs_db = db[cs_mask]
    print(f"  union {cand.size} candidates, cross-split {cs_cand.size}", flush=True)

    def membership(sorted_arr, queries):
        if sorted_arr.size == 0:
            return np.zeros(queries.size, dtype=bool), np.zeros(queries.size, dtype=np.int64)
        p = np.searchsorted(sorted_arr, queries)
        pc = np.minimum(p, sorted_arr.size - 1)
        hit = (p < sorted_arr.size) & (sorted_arr[pc] == queries)
        return hit, p

    in_fp1, _ = membership(fp1, cs_cand)
    in_fp2, _ = membership(fp2, cs_cand)
    in_fp3, _ = membership(fp3, cs_cand)
    in_sealed, sealed_pos = membership(s_packed_sorted, cs_cand)

    # sealed cross-split flagged-pair recovery (info): sealed pairs that are
    # cross-split under the NEW assignment and meet the label-free flag
    s_maxcov = np.maximum(s_cov_ab, s_cov_ba)
    s_cs = split_arr[s_a] != split_arr[s_b]
    s_flag = s_cs & ((s_j >= FLAG_J) | (s_span >= SPAN_GRAM) | (s_maxcov >= FLAG_COV))
    s_flag_idx = np.nonzero(s_flag)[0]
    rec_hit, _ = membership(cand, s_packed[s_flag_idx])
    sealed_flag_misses = s_flag_idx[~rec_hit]
    sealed_flag_miss_pairs = [[int(s_a[i]), int(s_b[i]), float(s_j[i]),
                               float(s_maxcov[i]), int(s_span[i])]
                              for i in sealed_flag_misses[:200].tolist()]

    # lazy prefix-hash cache for span confirmation
    p_cache = {}

    def pf_of(o):
        v = p_cache.get(o)
        if v is None:
            if len(p_cache) >= P_CACHE_MAX:
                p_cache.clear()
            w = wids_of(o)
            P = C.prefix_hashes(w)
            Pf = np.empty(w.size + 1, dtype=np.uint64)
            Pf[0] = 0
            Pf[1:] = P
            v = (Pf, w)
            p_cache[o] = v
        return v

    flagged = []
    n_confirmed_span = 0
    n_collision = 0
    n_sealed_span_sentinel = 0
    metric_disagreements = []
    for i in range(cs_cand.size):
        x = int(cs_da[i]); y = int(cs_db[i])
        key = int(cs_cand[i])
        xa = shingles_of(x); xb = shingles_of(y)
        inter = C.intersect_count(xa, xb)
        jj, cov_ab, cov_ba = C.pair_j_cov(xa.size, xb.size, inter)
        mc = max(cov_ab, cov_ba)
        span_confirmed = False
        if in_fp2[i]:
            Pf_a, w_a = pf_of(x)
            Pf_b, w_b = pf_of(y)
            span_confirmed = bool(C._confirm_span(Pf_a, w_a, Pf_b, w_b,
                                                  C.pow_base, SPAN_GRAM))
            if span_confirmed:
                n_confirmed_span += 1
            else:
                n_collision += 1
        flag = (jj >= FLAG_J) or (mc >= FLAG_COV) or span_confirmed
        if not flag:
            continue
        # reporting-only classification with pinned labels (fail closed:
        # missing/null label -> cross-journal channel)
        same_j = (lab[x] is not None) and (lab[y] is not None) and (lab[x] == lab[y])
        t_c = T_C_SAME if same_j else T_C_CROSS
        adopted_edge = (jj >= T_J) or span_confirmed or (mc >= t_c)
        rec = {
            "a": x, "b": y, "a_sha256": src_sha[x], "b_sha256": src_sha[y],
            "j": jj, "cov_ab": cov_ab, "cov_ba": cov_ba, "maxcov": mc,
            "span_confirmed_ge150": span_confirmed,
            "same_journal": bool(same_j),
            "journal_key_a": lab[x], "journal_key_b": lab[y],
            "split_a": str(split_arr[x]), "split_b": str(split_arr[y]),
            "group_a": group_of[x], "group_b": group_of[y],
            "adopted_policy_edge": bool(adopted_edge),
            "in_sealed_verified_table": bool(in_sealed[i]),
            "channels": (["FP1"] if in_fp1[i] else []) +
                        (["FP2"] if in_fp2[i] else []) +
                        (["FP3"] if in_fp3[i] else []),
        }
        if in_sealed[i]:
            row = int(s_order[sealed_pos[i]])
            sa, sb = int(s_a[row]), int(s_b[row])
            if (sa, sb) == (x, y):
                sj, scab, scba, sspan = float(s_j[row]), float(s_cov_ab[row]), \
                    float(s_cov_ba[row]), int(s_span[row])
            else:
                sj, scab, scba, sspan = float(s_j[row]), float(s_cov_ba[row]), \
                    float(s_cov_ab[row]), int(s_span[row])
            rec["sealed"] = {"j": sj, "cov_ab": scab, "cov_ba": scba, "span": sspan}
            # sealed span == -1 is the phase-1 sentinel for pairs outside its
            # span-computation gate (J >= 0.80 or maxcov >= 0.95): span was
            # never computed there, so no span comparison is possible.
            span_agree = None
            if sspan >= 0:
                span_agree = ((sspan >= SPAN_GRAM) == span_confirmed)
            else:
                n_sealed_span_sentinel += 1
            if abs(sj - jj) > 1e-12 or abs(scab - cov_ab) > 1e-12 or \
                    abs(scba - cov_ba) > 1e-12 or span_agree is False:
                metric_disagreements.append({
                    "a": x, "b": y, "mine": [jj, cov_ab, cov_ba, span_confirmed],
                    "sealed": [sj, scab, scba, sspan]})
        flagged.append(rec)
    print(f"  flagged {len(flagged)} label-free leak candidates "
          f"({time.time()-t4:.0f}s)", flush=True)

    violations = [f for f in flagged if f["adopted_policy_edge"]]
    nonedge_flagged = [f for f in flagged if not f["adopted_policy_edge"]]
    missed = [f for f in flagged if not f["in_sealed_verified_table"]]

    total_skips = (fp1_stats["skipped_buckets"] + fp2_stats["skipped_buckets"]
                   + fp3_stats["skipped_lookups"])
    if total_skips > 0:
        verdict, rc = "INCOMPLETE__BUCKET_SKIP", 3
    elif violations:
        verdict, rc = "BLOCKING__CROSS_SPLIT_EDGE", 4
    elif metric_disagreements:
        verdict, rc = "BLOCKING__METRIC_DISAGREEMENT", 5
    elif span_misses.size > 0:
        verdict, rc = "BLOCKING__SPAN_CHANNEL_MISS", 6
    else:
        verdict, rc = "PASS__SCAN_COMPLETE", 0

    os.makedirs(SCAN, exist_ok=True)
    os.chmod(SCAN, 0o700)
    write_0600(f"{SCAN}/fourthpath-flagged.jsonl",
               "\n".join(json.dumps(f, sort_keys=True) for f in flagged) + "\n")
    report = {
        "schema": "nl1-build-fourthpath-scan-v1",
        "label_free_generation": True,
        "label_use": "pinned labels used only for reporting classification of "
                     "flagged pairs (edge vs non-edge); never in generation, "
                     "candidate filtering, or flagging",
        "contains_raw_text": False,
        "pins": {"manifest_sha256": MANIFEST_SHA, "verified_npz_sha256": VERIFIED_NPZ_SHA,
                 "labels_sha256": LABELS_SHA, "assignment_sha256": ASSIGN_SHA,
                 "ruling_sha256": RULING_SHA,
                 "producer_sha256": C.sha256_file(os.path.abspath(__file__))},
        "seeds": {"fp1": FP1_SEED, "fp3": FP3_SEED,
                  "fp2": f"distinct {SPAN_GRAM}-word-gram index"},
        "thresholds": {"flag_j": FLAG_J, "flag_maxcov": FLAG_COV,
                       "flag_span": SPAN_GRAM, "adopted_t_j": T_J,
                       "adopted_t_s": T_S, "adopted_t_c_same": T_C_SAME,
                       "adopted_t_c_cross": T_C_CROSS},
        "caps": {"fp1_bucket": FP1_BUCKET_CAP, "fp1_pair": FP1_PAIR_CAP,
                 "fp2_bucket": FP2_BUCKET_CAP, "fp2_pair": FP2_PAIR_CAP,
                 "fp3_bucket": FP3_BUCKET_CAP, "fp3_event": FP3_EVENT_CAP,
                 "fp3_vote_min": FP3_VOTE_MIN},
        "fingerprint": {"docs": n,
                        "total_shingles": int(sh_all.size),
                        "total_grams150": int(g_off[-1]),
                        "note": "word ids recomputed lazily in the verify phase "
                                "(not held in memory during index phases)"},
        "channels": {"FP1": fp1_stats, "FP2": fp2_stats, "FP3": fp3_stats},
        "sealed_table": {"pairs": n_sealed,
                         "span_ge150_pairs": int(span_sel.size),
                         "span_ge150_missing_from_fp2": int(span_misses.size),
                         "span_miss_pair_examples": span_miss_pairs,
                         "cross_split_flagged_pairs": int(s_flag_idx.size),
                         "cross_split_flagged_missing_from_union":
                             int(sealed_flag_misses.size),
                         "cross_split_flagged_miss_examples": sealed_flag_miss_pairs},
        "union_candidates": int(cand.size),
        "cross_split_candidates": int(cs_cand.size),
        "flagged_label_free": len(flagged),
        "flagged_cross_split_edges_VIOLATIONS": len(violations),
        "flagged_nonedge_for_review": len(nonedge_flagged),
        "flagged_not_in_sealed_table": len(missed),
        "span_confirmations": n_confirmed_span,
        "span_hash_collisions": n_collision,
        "metric_disagreements": metric_disagreements[:50],
        "metric_disagreement_count": len(metric_disagreements),
        "flagged_with_sealed_span_sentinel": n_sealed_span_sentinel,
        "violation_pairs": [{k: f[k] for k in
                             ("a", "b", "j", "maxcov", "span_confirmed_ge150",
                              "same_journal", "in_sealed_verified_table")}
                            for f in violations[:200]],
        "generation_miss_pairs": [{k: f[k] for k in
                                   ("a", "b", "j", "maxcov", "span_confirmed_ge150",
                                    "same_journal", "adopted_policy_edge")}
                                  for f in missed[:200]],
        "review_queue_note": "flagged cross-split non-edges go to content review; "
                             "substantive or mixed finding blocks pack acceptance",
        "scan_complete": bool(total_skips == 0),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 1),
        "generated_utc": C.now_utc(),
    }
    write_0600(f"{SCAN}/fourthpath-report.json",
               json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({
        "verdict": verdict, "rc": rc, "flagged": len(flagged),
        "violations": len(violations), "flagged_nonedge": len(nonedge_flagged),
        "generation_misses": len(missed),
        "span_misses": int(span_misses.size),
        "metric_disagreements": len(metric_disagreements),
        "skips": total_skips,
        "elapsed_s": report["elapsed_s"],
        "report_sha256": C.sha256_file(f"{SCAN}/fourthpath-report.json"),
        "flagged_sha256": C.sha256_file(f"{SCAN}/fourthpath-flagged.jsonl"),
    }, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
