#!/usr/bin/env python3
"""Code-derived buffer inventory from CudaModel::allocate_buffers (src/model.cu).

Computes exact byte counts for every allocation, separated into:
- Batch-dependent (scale with max_B_ / max_bt_)
- Batch-independent (shape-only, params, scratch)

Usage: python3 allocation_inventory.py <d> <H> <L> <ff> <V> <k_max> <B> <T> <lm_mode> <lm_head_tiled> <embed_bwd_csr>
"""
import sys

SSM_R = 32
DW_ROWS_PER_BLOCK = 8
kLmChunkPos = 32
kLmTiledChunkPos = 256

def inventory(d, H, L, ff, V, k_max, B, T, lm_mode=1, lm_head_tiled=1, embed_bwd_csr=1):
    bt = B * T
    scores_elems = B * H * T * T
    chunks = (bt + DW_ROWS_PER_BLOCK - 1) // DW_ROWS_PER_BLOCK
    lm_chunk = kLmTiledChunkPos if lm_head_tiled else kLmChunkPos

    # All sizes in floats (4 bytes each unless noted)
    bufs = []

    # --- Forward activations (reused per layer) ---
    bufs.append(("d_x_", bt * d, "batch"))
    bufs.append(("d_ln1_", bt * d, "batch"))
    bufs.append(("d_q_", bt * d, "batch"))
    bufs.append(("d_k_", bt * d, "batch"))
    bufs.append(("d_v_act_", bt * d, "batch"))
    bufs.append(("d_scores_", scores_elems, "batch"))
    bufs.append(("d_probs_", scores_elems, "batch"))
    bufs.append(("d_attn_out_", bt * d, "batch"))
    bufs.append(("d_proj_", bt * d, "batch"))
    bufs.append(("d_xmid_", bt * d, "batch"))
    bufs.append(("d_ln2_", bt * d, "batch"))
    bufs.append(("d_gate_pre_", bt * ff, "batch"))
    bufs.append(("d_gate_act_", bt * ff, "batch"))
    bufs.append(("d_up_out_", bt * ff, "batch"))
    bufs.append(("d_mlp_h_", bt * ff, "batch"))
    bufs.append(("d_mlp_out_", bt * d, "batch"))
    bufs.append(("d_lnfinal_", bt * d, "batch"))

    # --- Backward workspaces ---
    bufs.append(("d_g_lnfinal_", bt * d, "batch"))
    bufs.append(("d_g_x_", bt * d, "batch"))
    bufs.append(("d_g_mlp_h_", bt * ff, "batch"))
    bufs.append(("d_g_gate_act_", bt * ff, "batch"))
    bufs.append(("d_g_up_out_", bt * ff, "batch"))
    bufs.append(("d_g_gate_pre_", bt * ff, "batch"))
    bufs.append(("d_g_ln2_", bt * d, "batch"))
    bufs.append(("d_g_ln2_b_", bt * d, "batch"))
    bufs.append(("d_g_xmid_ln_", bt * d, "batch"))
    bufs.append(("d_g_xmid_", bt * d, "batch"))
    bufs.append(("d_g_attn_out_", bt * d, "batch"))
    bufs.append(("d_g_probs_", scores_elems, "batch"))
    bufs.append(("d_g_scores_", scores_elems, "batch"))
    bufs.append(("d_g_q_", bt * d, "batch"))
    bufs.append(("d_g_k_", bt * d, "batch"))
    bufs.append(("d_g_v_", bt * d, "batch"))
    bufs.append(("d_g_ln1_", bt * d, "batch"))
    bufs.append(("d_g_ln1_b_", bt * d, "batch"))
    bufs.append(("d_g_xin_ln_", bt * d, "batch"))
    bufs.append(("d_x_final_", bt * d, "batch"))
    bufs.append(("d_dw_partials_", chunks * d, "batch"))

    # --- SSM scratch ---
    bufs.append(("d_ssm_z_", bt * SSM_R, "batch"))
    bufs.append(("d_ssm_dpre_", bt * d, "batch"))
    bufs.append(("d_ssm_b_", bt * d, "batch"))
    bufs.append(("d_ssm_c_", bt * d, "batch"))
    bufs.append(("d_ssm_ddpre_", bt * d, "batch"))
    bufs.append(("d_ssm_db_", bt * d, "batch"))
    bufs.append(("d_ssm_dc_", bt * d, "batch"))
    bufs.append(("d_ssm_dz_", bt * SSM_R, "batch"))
    bufs.append(("d_ssm_dzb_", bt * SSM_R, "batch"))
    # d_ssm_h_[l] x L
    bufs.append(("d_ssm_h_[L]", L * bt * d, "batch"))
    bufs.append(("d_ssm_apart_", B * d, "batch"))
    bufs.append(("d_ssm_dpart_", B * d, "batch"))

    # --- Head/pool/inputs (small B-sized) ---
    bufs.append(("d_logits_", B * k_max, "batch"))
    bufs.append(("d_probs_head_", B * k_max, "batch"))
    bufs.append(("d_dlogits_", B * k_max, "batch"))
    bufs.append(("d_dmu_", B * k_max, "batch"))
    bufs.append(("d_draw_", B * k_max, "batch"))
    bufs.append(("d_ex_nll_", B, "batch"))
    bufs.append(("d_ex_brier_", B, "batch"))
    bufs.append(("d_targets_", B * k_max, "batch"))
    bufs.append(("d_decide_pos_", B, "batch(int32)"))
    bufs.append(("d_found_", B, "batch(int32)"))
    bufs.append(("d_tokens_", bt, "batch(uint16)"))
    bufs.append(("d_lens_", B, "batch(int32)"))
    bufs.append(("d_ks_", B, "batch(int32)"))
    bufs.append(("d_option_pool_", B * k_max * d, "batch"))
    bufs.append(("d_pool_info_", B * k_max * 3, "batch(int32)"))
    bufs.append(("d_pool_ok_", B, "batch(int32)"))

    # --- Per-layer saved activations (train mode) ---
    # 8 arrays of bt*d + 2 arrays of bt*ff, per layer
    bufs.append(("d_saved_xin_[L]", L * bt * d, "batch"))
    bufs.append(("d_saved_ln1_[L]", L * bt * d, "batch"))
    bufs.append(("d_saved_q_[L]", L * bt * d, "batch"))
    bufs.append(("d_saved_k_[L]", L * bt * d, "batch"))
    bufs.append(("d_saved_v_[L]", L * bt * d, "batch"))
    bufs.append(("d_saved_attn_out_[L]", L * bt * d, "batch"))
    bufs.append(("d_saved_xmid_[L]", L * bt * d, "batch"))
    bufs.append(("d_saved_ln2_[L]", L * bt * d, "batch"))
    bufs.append(("d_saved_gate_pre_[L]", L * bt * ff, "batch"))
    bufs.append(("d_saved_up_out_[L]", L * bt * ff, "batch"))

    # --- Muon / Newton-Schulz scratch (shape-only) ---
    max_rc = max(d * d, max(d * ff, ff * d))
    max_r = max(d, min(d, ff))
    bufs.append(("d_ns_w1_", max_rc, "shape"))
    bufs.append(("d_ns_w2_", max_rc, "shape"))
    bufs.append(("d_ns_t_", max_rc, "shape"))
    bufs.append(("d_ns_a_", max_r * max_r, "shape"))
    bufs.append(("d_ns_a2_", max_r * max_r, "shape"))
    bufs.append(("d_ns_b_", max_r * max_r, "shape"))
    bufs.append(("d_ns_norm_", 1, "shape"))

    # --- LM path buffers (lm_mode=1 only) ---
    if lm_mode == 1:
        bufs.append(("d_lm_positions_", bt, "batch(int32)"))
        bufs.append(("d_lm_lse_", bt, "batch"))
        bufs.append(("d_lm_ce_", bt, "batch"))
        bufs.append(("d_lm_rows_", lm_chunk * V, "shape"))
        bufs.append(("d_lm_out_", 1, "shape"))
        bufs.append(("d_lm_err_", 1, "shape(int32)"))
        if lm_head_tiled:
            bufs.append(("d_lm_gathered_", kLmTiledChunkPos * d, "shape"))
            bufs.append(("d_lm_dh_", kLmTiledChunkPos * d, "shape"))
        if embed_bwd_csr:
            bufs.append(("d_csr_offsets_", V + 1, "shape(int32)"))
            bufs.append(("d_csr_positions_", bt, "batch(int32)"))

    # --- Params/grads/optimizer (computed separately from param_init) ---
    # These are NOT in allocate_buffers; they're allocated in init().
    # 4 arrays x num_params floats = 16 * num_params bytes

    # Compute totals
    batch_floats = 0
    shape_floats = 0
    batch_bytes_extra = 0  # for int32/uint16 buffers
    shape_bytes_extra = 0

    for name, count, category in bufs:
        if "int32" in category:
            nbytes = count * 4
        elif "uint16" in category:
            nbytes = count * 2
        else:
            nbytes = count * 4
        if category.startswith("batch"):
            batch_floats += count if "int" not in category and "uint" not in category else 0
            batch_bytes_extra += nbytes if "int" in category or "uint" in category else 0
        else:
            shape_floats += count if "int" not in category and "uint" not in category else 0
            shape_bytes_extra += nbytes if "int" in category or "uint" in category else 0

    batch_bytes = batch_floats * 4 + batch_bytes_extra
    shape_bytes = shape_floats * 4 + shape_bytes_extra

    return {
        "buffers": bufs,
        "batch_bytes": batch_bytes,
        "shape_bytes": shape_bytes,
        "batch_mib": batch_bytes / (1024 * 1024),
        "shape_mib": shape_bytes / (1024 * 1024),
    }


def param_count(d, H, L, ff, V, k_max, lm_mode=1):
    """Compute num_params from param_init.h layout."""
    # tok_emb [V, d]
    total = V * d
    # Per layer
    full_attn_layers = sum(1 for l in range(L) if l % 3 == 2)
    scan_layers = L - full_attn_layers
    for l in range(L):
        total += d  # ln1
        if l % 3 == 2:  # full attention
            total += 3 * d * d  # q, k, v
        total += d * d  # out
        total += d  # ln2
        total += d * ff  # gate
        total += d * ff  # up
        total += ff * d  # down
        if l % 3 != 2:  # scan layer
            total += d  # A_l
            total += d  # D_l
    # Shared SSM params
    total += d * SSM_R  # W_down
    total += SSM_R * d  # U_D
    total += SSM_R * d  # U_B
    total += SSM_R * d  # U_C
    # Shared tail
    total += d  # ln_final
    total += d * k_max  # head
    total += d  # mu
    total += d  # tau
    # LM head tail
    if lm_mode == 1:
        total += d * V  # lm_head
    return total


if __name__ == "__main__":
    if len(sys.argv) >= 9:
        d, H, L, ff, V, k_max, B, T = map(int, sys.argv[1:9])
        lm_mode = int(sys.argv[9]) if len(sys.argv) > 9 else 1
        lm_head_tiled = int(sys.argv[10]) if len(sys.argv) > 10 else 1
        embed_bwd_csr = int(sys.argv[11]) if len(sys.argv) > 11 else 1
    else:
        # Default: d768/H12/L5/ff3072/V16645/k_max8/B16/T1024
        d, H, L, ff, V, k_max, B, T = 768, 12, 5, 3072, 16645, 8, 16, 1024
        lm_mode, lm_head_tiled, embed_bwd_csr = 1, 1, 1

    inv = inventory(d, H, L, ff, V, k_max, B, T, lm_mode, lm_head_tiled, embed_bwd_csr)
    P = param_count(d, H, L, ff, V, k_max, lm_mode)
    param_bytes = 16 * P  # 4 arrays x P floats x 4 bytes

    print(f"Shape: d={d} H={H} L={L} ff={ff} V={V} k_max={k_max} B={B} T={T}")
    print(f"  lm_mode={lm_mode} lm_head_tiled={lm_head_tiled} embed_bwd_csr={embed_bwd_csr}")
    print(f"  num_params={P:,}")
    print(f"  bt={B*T:,} scores_elems={B*H*T*T:,}")
    print()
    print(f"Batch-dependent buffers: {inv['batch_mib']:.2f} MiB")
    print(f"Shape-only buffers:      {inv['shape_mib']:.2f} MiB")
    print(f"Params+grads+optimizer:  {param_bytes / (1024*1024):.2f} MiB (16 x {P:,} bytes)")
    print(f"---")
    total_mib = inv['batch_mib'] + inv['shape_mib'] + param_bytes / (1024*1024)
    print(f"Code-derived total:      {total_mib:.2f} MiB")
    print(f"+ canary residual:       {total_mib + 114.6:.2f} MiB (114.6 MiB single-point)")
    print()
    print("Buffer detail:")
    for name, count, cat in inv["buffers"]:
        if "int32" in cat:
            mib = count * 4 / (1024*1024)
        elif "uint16" in cat:
            mib = count * 2 / (1024*1024)
        else:
            mib = count * 4 / (1024*1024)
        print(f"  {name:30s} {count:>12,} elements  {mib:8.2f} MiB  [{cat}]")