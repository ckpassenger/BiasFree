"""Self-contained long-context bundle builders and chunked/iterative helpers for Qwen4-35B-A3B."""

from __future__ import annotations

import collections
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

_SELF_DIR = Path(__file__).resolve().parent
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
for _p in (str(_SELF_DIR), str(_REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from biasfree.boundary_calibration import apply_rope_pos_tensor
from biasfree.quantization import hadamard_transform, quant_fp4_ue8m0, quant_int2_ue8m0
from build_hard_large_n_benchmarks import normalize_ans
from qwen4_local_engine import (
    DEVICE,
    Qwen4LocalEngine,
    compute_sequence_ngram_ids,
    gdn_chunk_with_state_and_surprise,
    unpack_affine_weight,
)

ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(Path(__file__).resolve().parents[2])))
EXP_ROOT = ROOT / "hybrid_9page_experiments"
if not EXP_ROOT.exists():
    EXP_ROOT = ROOT.parent / "hybrid_9page_experiments"
BENCH_DIR = EXP_ROOT / "public_benchmarks_cache"
THINK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def build_fda_5doc_bundles(tok, n_bundles: int = 3, P_ctx: int = 4608) -> list[dict]:
    if pq is None:
        raise RuntimeError("pyarrow is required to read cached parquet benchmarks.")
    tb_fda = pq.read_table(BENCH_DIR / "fda.parquet")
    t_sq = pq.read_table(BENCH_DIR / "squad.parquet")
    tail_pad = tok.encode(
        "\n\n[Clinical Archive Notes]\n" + "\n".join(str(t_sq["context"][r].as_py()) for r in range(320, 380)),
        add_special_tokens=False,
    )
    user_hdr = tok.encode("<|im_start|>user\nRead the 5 clinical FDA 510(k) filings carefully.\n\n", add_special_tokens=False)
    cap = P_ctx - len(user_hdr)

    by_fda: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    fda_txt: dict[str, str] = {}
    for r in range(tb_fda.num_rows):
        did = str(tb_fda["doc_id"][r].as_py())
        k = str(tb_fda["key"][r].as_py()).strip()
        v = str(tb_fda["value"][r].as_py()).strip()
        txt = str(tb_fda["text"][r].as_py())
        if not k or not v or len(v) > 45 or len(v) < 2 or v.lower() in ("none", "n/a", "null", "unknown"):
            continue
        if normalize_ans(v) and normalize_ans(v) in normalize_ans(txt):
            if all(k.lower() != ek.lower() for ek, _ in by_fda[did]):
                by_fda[did].append((k, v))
                fda_txt[did] = txt

    valid_docs = []
    for d, ql in by_fda.items():
        txt = fda_txt[d]
        sub_ids = tok.encode(f"[FDA Filing {d}]\n{txt[:2800]}\n\n", add_special_tokens=False)[:720]
        sub_dec = normalize_ans(tok.decode(sub_ids))
        in_ql = [(k, v) for k, v in ql if normalize_ans(v) in sub_dec]
        if len(in_ql) >= 2:
            valid_docs.append((d, sub_ids, in_ql[:2]))
        if len(valid_docs) >= n_bundles * 5 + 5:
            break

    bundles = []
    for bi in range(n_bundles):
        grp5 = valid_docs[bi * 5 : (bi + 1) * 5]
        body_ids = [tid for _, s_ids, _ in grp5 for tid in s_ids][: cap - 300]
        rem = cap - len(body_ids)
        ext = tail_pad if len(tail_pad) >= rem else tail_pad * 3
        p_ids = user_hdr + body_ids + ext[:rem]
        dec_int = normalize_ans(tok.decode(p_ids[:-260]))

        q_items = []
        for d_id, _, pairs in grp5:
            for k_str, v_str in pairs:
                if normalize_ans(v_str) in dec_int:
                    q_prompt = (
                        f"\nQuestion: In `FDA Filing {d_id}`, what is the exact value of `{k_str}`? "
                        f"Output ONLY the short value.{THINK_SUFFIX}"
                    )
                    q_items.append({
                        "_id": f"fda_{d_id}_{k_str}",
                        "question": f"In FDA Filing {d_id}, what is the exact value of {k_str}?",
                        "query_ids": tok.encode(q_prompt, add_special_tokens=False),
                        "answers": [v_str],
                        "distractors": [],
                        "strict_exact": False,
                        "max_new_tokens": 8,
                    })
        if len(q_items) == 10:
            bundles.append({"prefix_ids": p_ids, "queries": q_items})
    return bundles


def build_hotpot_hard_bundles(tok, n_bundles: int = 6, q_per_bundle: int = 10, P_ctx: int = 4608) -> list[dict]:
    if pq is None:
        raise RuntimeError("pyarrow is required to read cached parquet benchmarks.")
    thp = pq.read_table(BENCH_DIR / "hotpot.parquet")
    t_sq = pq.read_table(BENCH_DIR / "squad.parquet")
    tail_pad = tok.encode(
        "\n\n[Archival Reference]\n" + "\n".join(str(t_sq["context"][r].as_py()) for r in range(600, 660)),
        add_special_tokens=False,
    )
    user_hdr = tok.encode("<|im_start|>user\nRead the encyclopedic articles below carefully.\n\n", add_special_tokens=False)
    cap = P_ctx - len(user_hdr)

    valid_hp = []
    for r in range(thp.num_rows):
        if str(thp["level"][r].as_py()) != "hard":
            continue
        ans = str(thp["answer"][r].as_py()).strip()
        if not ans or ans.lower() in ("yes", "no") or len(ans) > 36 or len(ans.split()) > 5:
            continue
        q = str(thp["question"][r].as_py()).strip()
        sf_titles = set(str(t) for t in thp["supporting_facts"][r].as_py()["title"])
        ctx_dict = thp["context"][r].as_py()
        supp_arts, dist_arts = [], []
        for t_str, s_arr in zip(list(ctx_dict["title"]), list(ctx_dict["sentences"])):
            body = f"### {t_str}\n" + "".join(str(x) for x in s_arr) + "\n"
            if t_str in sf_titles:
                supp_arts.append(body)
            else:
                dist_arts.append(body)
        if len(supp_arts) >= 2 and normalize_ans(ans) in normalize_ans(" ".join(supp_arts)):
            valid_hp.append({"id": str(thp["id"][r].as_py()), "q": q, "ans": ans, "supp": supp_arts, "dist": dist_arts[:1]})
        if len(valid_hp) >= n_bundles * q_per_bundle + 25:
            break

    rng = np.random.default_rng(202612)
    bundles, bi = [], 0
    while len(bundles) < n_bundles and (bi + 1) * q_per_bundle <= len(valid_hp):
        grp = valid_hp[bi * q_per_bundle : (bi + 1) * q_per_bundle]
        bi += 1
        arts = [a for it in grp for a in (it["supp"] + it["dist"])]
        shuffled = "\n".join(arts[idx] for idx in rng.permutation(len(arts)))
        b_ids = tok.encode(shuffled, add_special_tokens=False)[: cap - 640]
        rem = cap - len(b_ids)
        ext = tail_pad if len(tail_pad) >= rem else tail_pad * 3
        p_ids = user_hdr + b_ids + ext[:rem]
        dec_int = normalize_ans(tok.decode(p_ids[:-320]))

        q_items = []
        for it in grp:
            if normalize_ans(it["ans"]) in dec_int:
                qp = f"\nQuestion: {it['q']} Output ONLY the exact short answer (no explanation).{THINK_SUFFIX}"
                q_items.append({
                    "_id": it["id"],
                    "question": it["q"],
                    "query_ids": tok.encode(qp, add_special_tokens=False),
                    "answers": [it["ans"]],
                    "distractors": [],
                    "strict_exact": False,
                    "max_new_tokens": 8,
                })
        if len(q_items) >= 8:
            bundles.append({"prefix_ids": p_ids, "queries": q_items[:q_per_bundle]})
    return bundles


@torch.inference_mode()
def prefill_long_prefix_chunked(engine: Qwen4LocalEngine, prefix_ids: list[int], q_chunk: int = 2048) -> list[dict]:
    P = len(prefix_ids)
    t_cpu = torch.tensor([prefix_ids], dtype=torch.long)
    x_emb = F.embedding(t_cpu, engine.embed_w).to(DEVICE, dtype=torch.bfloat16)
    ple_emb = engine.lookup_ple_embeddings(prefix_ids)
    cos_p, sin_p = engine.get_cos_sin(P, 0)
    hyper_x = x_emb.repeat(1, 1, 4)
    cache = []

    for li, ld in enumerate(engine.layers):
        ple_tail = None
        if ld["ple"] is not None:
            ple_out, ple_tail = engine.run_ple_layer1(hyper_x, ple_emb, ld["ple"], conv_tail=None)
            hyper_x = hyper_x + ple_out
        x_in, hyper_orig, inj_w = engine.apply_hc(hyper_x, ld["attn_hc"])

        if ld["type"] == "linear_attention":
            g = ld["gdn"]
            mq = F.linear(x_in, g["qkv"]).transpose(1, 2)
            conv_tail = mq[:, :, -3:].detach()
            mout = F.silu(F.conv1d(F.pad(mq, (3, 0)), g["conv"], groups=8192)[:, :, :P]).transpose(1, 2)
            qg, kg, vg = torch.split(mout, [2048, 2048, 4096], dim=-1)
            z = F.linear(x_in, g["z"]).view(1, P, 32, 128)
            beta = torch.sigmoid(F.linear(x_in, g["b"]).float())
            dec = -g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])
            co, s_p, _ = gdn_chunk_with_state_and_surprise(
                qg.view(1, P, 16, 128), kg.view(1, P, 16, 128), vg.view(1, P, 32, 128), g=dec, beta=beta, chunk_size=64
            )
            cf = co.float().reshape(-1, 128)
            cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x_in.dtype).float() * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, 128))
            attn_out = F.linear(cf.to(x_in.dtype).view(1, P, 4096), g["out"])
            cache.append({"type": "gdn", "S": s_p.detach(), "conv": conv_tail, "ple_tail": ple_tail})
        else:
            at = ld["attn"]
            qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(1, P, 16, 512), 2, dim=-1)
            qp = engine.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)
            kp = engine.rms_1plus(F.linear(x_in, at["k_proj"]).view(1, P, 2, 256), at["k_norm"]).transpose(1, 2)
            vp = F.linear(x_in, at["v_proj"]).view(1, P, 2, 256).transpose(1, 2)
            qr = engine.apply_p_rope(qp, cos_p[None, None, :, :], sin_p[None, None, :, :])
            kr = engine.apply_p_rope(kp, cos_p[None, None, :, :], sin_p[None, None, :, :])

            qb = qr.float().view(1, 2, 8, P, 256)
            ao_blocks = []
            for q0 in range(0, P, q_chunk):
                q1 = min(P, q0 + q_chunk)
                lg = torch.einsum("bhgqd,bhkd->bhgqk", qb[:, :, :, q0:q1, :], kr[:, :, :q1, :].float()) / 16.0
                q_idx = torch.arange(q0, q1, device=DEVICE)[:, None]
                k_idx = torch.arange(0, q1, device=DEVICE)[None, :]
                pr = F.softmax(lg.masked_fill(k_idx > q_idx, float("-inf")), dim=-1).to(vp.dtype)
                ao_blocks.append(torch.einsum("bhgqk,bhkd->bhgqd", pr, vp[:, :, :q1, :]))
            ao = torch.cat(ao_blocks, dim=3).reshape(1, 16, P, 256).transpose(1, 2).contiguous().view(1, P, 4096)
            attn_out = F.linear(ao * torch.sigmoid(gate.reshape(1, P, 4096)), at["o_proj"])
            cache.append({"type": "attn", "x_pref": x_in[0].detach(), "kr": kr.detach(), "vp": vp.detach(), "ple_tail": ple_tail})

        hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
        x_mlp_in, hyper_orig2, inj_w2 = engine.apply_hc(hyper_x, ld["mlp_hc"])
        mlp_out = engine.run_moe_mlp(x_mlp_in, ld)
        hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)
    return cache


def lookup_ple_last_batched(engine: Qwen4LocalEngine, hist_lists: list[list[int]]) -> torch.Tensor:
    ab = len(hist_lists)
    all_gids = []
    for h in hist_lists:
        g = compute_sequence_ngram_ids(h, engine.ple_spec)[-1]
        all_gids.extend(g.tolist())
    if len(engine.ple_rows) > 32000:
        engine.ple_rows.clear()
    misses = sorted(g for g in set(all_gids) if g not in engine.ple_rows)
    for g in misses:
        pid = g // engine.ple_rows_per_part
        rr = g % engine.ple_rows_per_part
        w_sl, s_sl, b_sl, (bits, gs) = engine.ple_slices[pid]
        engine.ple_rows[g] = unpack_affine_weight(w_sl[rr : rr + 1], s_sl[rr : rr + 1], b_sl[rr : rr + 1], bits, gs)[0].cpu()
    vecs = torch.stack([engine.ple_rows[g] for g in all_gids], dim=0).view(ab, 1, 2048)
    return vecs.to(DEVICE, dtype=torch.bfloat16)


@torch.inference_mode()
def generate_free_cot_arms(
    engine: Qwen4LocalEngine,
    tok,
    prefix_ids: list[int],
    base_cache: list[dict],
    query_ids: list[int],
    arms: list[tuple[str, str, str]],
    ours_qsa: dict,
    ungated_moe_sd: dict,
    gated_moe,
    token_budget: int,
    max_new_tokens: int = 256,
    stop_after_answer_line: bool = True,
) -> dict[str, dict]:
    from calibrate_and_verify_gated_moe import compute_qsa_topk_and_rho
    from eval_general_mmlu_humaneval import _run_moe_with_bias, gdn_chunk_from_init

    a_cnt = len(arms)
    p_len = len(prefix_ids)
    ng = p_len // 4
    g_bud = max(2, min(ng - 4, (token_budget - 16) // 4))
    l_q = len(query_ids)
    max_suf = l_q + max_new_tokens
    cos_p, sin_p = engine.get_cos_sin(p_len, 0)

    pref_k = []
    for _, md, qm in arms:
        d_l = {}
        if md != "dense_oracle" and ng > 4:
            for li in engine.qsa_layer_ids:
                xp = base_cache[li]["x_pref"]
                at = engine.layers[li]["attn"]
                if md == "official_qsa":
                    _, ik_p = torch.split(F.linear(xp[: ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
                    ik_n = engine.rms_1plus(ik_p.float().view(ng, 4, 128).mean(1).to(xp.dtype), at["ik_norm"])
                    ik_g = engine.apply_p_rope(ik_n, cos_p[: ng * 4 : 4], sin_p[: ng * 4 : 4]).float()
                    if qm == "fp4":
                        ik_g, _ = quant_fp4_ue8m0(hadamard_transform(ik_g), 32)
                    elif qm == "int2":
                        ik_g, _ = quant_fp4_ue8m0(hadamard_transform(ik_g), 32)
                    d_l[li] = ik_g
                else:
                    d_l[li] = ours_qsa[li].encode_prefix_keys(xp, qm)
        pref_k.append(d_l)

    live = []
    for lc in base_cache:
        if lc["type"] == "gdn":
            live.append({
                "type": "gdn",
                "S": lc["S"].expand(a_cnt, -1, -1, -1).clone(),
                "conv": lc["conv"].expand(a_cnt, -1, -1).clone(),
                "ple_tail": lc["ple_tail"].expand(a_cnt, -1, -1).clone() if lc["ple_tail"] is not None else None,
            })
        else:
            live.append({
                "type": "attn",
                "kr_pref": lc["kr"][0],
                "vp_pref": lc["vp"][0],
                "kr_suf": torch.zeros((a_cnt, 2, max_suf, 256), dtype=lc["kr"].dtype, device=DEVICE),
                "vp_suf": torch.zeros((a_cnt, 2, max_suf, 256), dtype=lc["vp"].dtype, device=DEVICE),
                "ple_tail": lc["ple_tail"].expand(a_cnt, -1, -1).clone() if lc["ple_tail"] is not None else None,
            })

    hist_lists = [list(prefix_ids[-2:]) + list(query_ids) for _ in range(a_cnt)]
    gen_ids: list[list[int]] = [[] for _ in range(a_cnt)]
    finished = [False] * a_cnt
    saw_end_think = [False] * a_cnt
    think_end_tid = tok.encode("</think>", add_special_tokens=False)[0]
    suf_len = 0
    nxt_list = [0] * a_cnt

    for step in range(max_new_tokens):
        if step == 0:
            cur_tok = torch.tensor([query_ids] * a_cnt, dtype=torch.long)
            pos_mat = torch.arange(p_len, p_len + l_q, device=DEVICE).unsqueeze(0).expand(a_cnt, -1)
            l_in = l_q
            ple_1 = engine.lookup_ple_embeddings(prefix_ids[-2:] + query_ids)[:, -l_q:, :]
            ple_emb = ple_1.expand(a_cnt, -1, -1).contiguous()
        else:
            cur_tok = torch.tensor([[nxt_list[a]] for a in range(a_cnt)], dtype=torch.long)
            pos_mat = torch.full((a_cnt, 1), p_len + suf_len, dtype=torch.long, device=DEVICE)
            l_in = 1
            for a in range(a_cnt):
                hist_lists[a].append(nxt_list[a])
                hist_lists[a] = hist_lists[a][-4:]
            ple_emb = lookup_ple_last_batched(engine, hist_lists)

        x_emb = F.embedding(cur_tok, engine.embed_w).to(DEVICE, dtype=torch.bfloat16)
        hyper_x = x_emb.repeat(1, 1, 4)

        for li, ld in enumerate(engine.layers):
            st = live[li]
            if ld["ple"] is not None:
                ple_out, st["ple_tail"] = engine.run_ple_layer1(hyper_x, ple_emb, ld["ple"], conv_tail=st["ple_tail"])
                hyper_x = hyper_x + ple_out

            x_in, hyper_orig, inj_w = engine.apply_hc(hyper_x, ld["attn_hc"])
            gamma_a = None
            if ld["type"] == "linear_attention":
                g = ld["gdn"]
                mq_all = F.linear(x_in, g["qkv"]).transpose(1, 2)
                z = F.linear(x_in, g["z"]).view(a_cnt, l_in, 32, 128)
                beta = torch.sigmoid(F.linear(x_in, g["b"]).float()).transpose(1, 2)
                dec = (-g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])).transpose(1, 2)
                s_mat, c_state = st["S"], st["conv"]
                if l_in == 1:
                    w_conv = g["conv"].squeeze(1)
                    win4 = torch.cat([c_state, mq_all], dim=-1)
                    c_out = F.silu((win4 * w_conv.unsqueeze(0)).sum(dim=-1))
                    st["conv"] = win4[:, :, -3:]
                    qg, kg, vg = torch.split(c_out, [2048, 2048, 4096], dim=-1)
                    qg = F.normalize(qg.view(a_cnt, 16, 128).repeat_interleave(2, 1).float(), dim=-1) / math.sqrt(128.0)
                    kg = F.normalize(kg.view(a_cnt, 16, 128).repeat_interleave(2, 1).float(), dim=-1)
                    vg = vg.view(a_cnt, 32, 128).float()
                    s_cand = s_mat * dec[:, :, 0].exp()[..., None, None]
                    dlt = (vg - (s_cand * kg.unsqueeze(-1)).sum(-2)) * beta[:, :, 0].unsqueeze(-1)
                    st["S"] = s_cand + kg.unsqueeze(-1) * dlt.unsqueeze(-2)
                    outs = (st["S"] * qg.unsqueeze(-1)).sum(-2).unsqueeze(2)
                else:
                    cat_q = torch.cat([c_state, mq_all], dim=-1)
                    mout = F.silu(F.conv1d(cat_q, g["conv"], groups=8192)).transpose(1, 2)
                    st["conv"] = mq_all[:, :, -3:].contiguous()
                    qg, kg, vg = torch.split(mout, [2048, 2048, 4096], dim=-1)
                    qg = F.normalize(qg.view(a_cnt, l_in, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float(), dim=-1) / math.sqrt(128.0)
                    kg = F.normalize(kg.view(a_cnt, l_in, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float(), dim=-1)
                    vg = vg.view(a_cnt, l_in, 32, 128).transpose(1, 2).float()
                    outs, st["S"] = gdn_chunk_from_init(qg, kg, vg, dec, beta, s_mat, valid_mask=None, chunk_size=32)
                cf = outs.transpose(1, 2).contiguous().reshape(-1, 128)
                cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x_in.dtype).float() * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, 128))
                attn_out = F.linear(cf.to(x_in.dtype).view(a_cnt, l_in, 4096), g["out"])
            else:
                at = ld["attn"]
                qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(a_cnt, l_in, 16, 512), 2, dim=-1)
                qp = engine.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)
                kp = engine.rms_1plus(F.linear(x_in, at["k_proj"]).view(a_cnt, l_in, 2, 256), at["k_norm"]).transpose(1, 2)
                vp = F.linear(x_in, at["v_proj"]).view(a_cnt, l_in, 2, 256).transpose(1, 2)
                qr = apply_rope_pos_tensor(qp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)
                kr = apply_rope_pos_tensor(kp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)

                new_suf_end = suf_len + l_in
                st["kr_suf"][:, :, suf_len:new_suf_end, :] = kr
                st["vp_suf"][:, :, suf_len:new_suf_end, :] = vp

                masks_a, rhos_a = [], []
                for a_i, (_, md, qm) in enumerate(arms):
                    rho_i = torch.zeros((1, l_in), dtype=torch.float32, device=DEVICE)
                    if md == "dense_oracle" or ng <= g_bud + 4:
                        m_i = torch.ones((1, l_in, p_len), dtype=torch.bool, device=DEVICE)
                    else:
                        m_i = torch.zeros((1, l_in, p_len), dtype=torch.bool, device=DEVICE)
                        m_i[:, :, :4] = True
                        m_i[:, :, max(0, p_len - 12) :] = True
                        if md in ("official_qsa", "router_only_gated"):
                            iq_p, _ = torch.split(F.linear(x_in[a_i : a_i + 1], at["iqk_proj"]), [512, 128], dim=-1)
                            qu = apply_rope_pos_tensor(engine.rms_1plus(iq_p.view(1, l_in, 4, 128), at["iq_norm"]), pos_mat[a_i : a_i + 1], engine.inv_freq).float()
                            if qm in ("fp4", "int2"):
                                qu = hadamard_transform(qu)
                            sc = F.relu(torch.einsum("blhd,gd->blhg", qu, pref_k[a_i][li]) / math.sqrt(128.0)).sum(-2)
                        else:
                            sc = ours_qsa[li].score_queries(x_in[a_i : a_i + 1], pos_mat[a_i : a_i + 1], pref_k[a_i][li], qm)
                        tg, rho_i = compute_qsa_topk_and_rho(sc[:, :, 1 : ng - 3], g_bud)
                        m_i.scatter_(2, (tg.unsqueeze(-1) * 4 + torch.arange(4, device=DEVICE)).reshape(1, l_in, -1), True)
                    masks_a.append(m_i)
                    rhos_a.append(rho_i)
                m_pref = torch.cat(masks_a, dim=0)
                rho_a = torch.cat(rhos_a, dim=0)

                qb = qr.float().view(a_cnt, 2, 8, l_in, 256)
                kr_s_cur = st["kr_suf"][:, :, :new_suf_end, :]
                vp_s_cur = st["vp_suf"][:, :, :new_suf_end, :]

                lg_pref = (torch.einsum("bhgqd,hkd->bhgqk", qb, st["kr_pref"].float()) / 16.0).masked_fill(~m_pref[:, None, None, :, :], float("-inf"))
                lg_suf = torch.einsum("bhgqd,bhkd->bhgqk", qb, kr_s_cur.float()) / 16.0
                if l_in > 1:
                    q_sidx = torch.arange(suf_len, new_suf_end, device=DEVICE)[:, None]
                    k_sidx = torch.arange(0, new_suf_end, device=DEVICE)[None, :]
                    lg_suf = lg_suf.masked_fill((k_sidx > q_sidx)[None, None, None, :, :], float("-inf"))

                pr_f = F.softmax(torch.cat([lg_pref, lg_suf], dim=-1), dim=-1)
                m_int = pr_f[..., 4 : max(4, p_len - 12)].sum(dim=-1).mean(dim=(1, 2))
                pr_bf = pr_f.to(vp.dtype)
                ao_raw = (torch.einsum("bhgqk,hkd->bhgqd", pr_bf[..., :p_len], st["vp_pref"]) + torch.einsum("bhgqk,bhkd->bhgqd", pr_bf[..., p_len:], vp_s_cur)).reshape(a_cnt, 16, l_in, 256)

                scales_a, gamma_list = [], []
                for a_i, (_, md, _) in enumerate(arms):
                    if md == "ours_ungated_joint":
                        g_i = torch.ones((1, l_in), device=DEVICE)
                        scales_a.append(1.0 + ungated_moe_sd["attn_scale_delta"][str(li)].view(1, 16, 1, 1).expand(1, -1, l_in, -1))
                    elif md in ("ours_gated_joint", "router_only_gated"):
                        g_i = gated_moe.compute_gate(li, m_int[a_i : a_i + 1], rho_a[a_i : a_i + 1])
                        scales_a.append(1.0 + g_i.view(1, 1, l_in, 1) * gated_moe.attn_scale_delta[str(li)].view(1, 16, 1, 1))
                    else:
                        g_i = torch.zeros((1, l_in), device=DEVICE)
                        scales_a.append(torch.ones((1, 16, l_in, 1), device=DEVICE))
                    gamma_list.append(g_i)
                gamma_a = torch.cat(gamma_list, dim=0)
                ao = (ao_raw * torch.cat(scales_a, dim=0).to(vp.dtype)).transpose(1, 2).contiguous().view(a_cnt, l_in, 4096)
                attn_out = F.linear(ao * torch.sigmoid(gate.reshape(a_cnt, l_in, 4096)), at["o_proj"])

            hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            x_mlp_in, hyper_orig2, inj_w2 = engine.apply_hc(hyper_x, ld["mlp_hc"])
            if li in engine.qsa_layer_ids and any(md in ("ours_ungated_joint", "ours_gated_joint", "router_only_gated") for _, md, _ in arms):
                rb = torch.zeros((a_cnt, l_in, 256), dtype=torch.float32, device=DEVICE)
                for a_i, (_, md, _) in enumerate(arms):
                    if md == "ours_ungated_joint":
                        rb[a_i] = ungated_moe_sd["delta_router_bias"][str(li)].view(1, 256)
                    elif md in ("ours_gated_joint", "router_only_gated"):
                        rb[a_i] = gamma_a[a_i].unsqueeze(-1) * gated_moe.delta_router_bias[str(li)].view(1, 256)
                mlp_out = _run_moe_with_bias(engine, x_mlp_in.reshape(a_cnt * l_in, 2048), ld, rb.reshape(a_cnt * l_in, 256)).view(a_cnt, l_in, 2048)
            else:
                mlp_out = engine.run_moe_mlp(x_mlp_in.reshape(1, a_cnt * l_in, 2048), ld).view(a_cnt, l_in, 2048)
            hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)

        suf_len += l_in
        last_h = engine.apply_hc(hyper_x[:, -1:, :], engine.final_hc)
        logits = F.linear(last_h, engine.lm_head_w)[:, 0, :]
        nxt_list = logits.argmax(dim=-1).tolist()

        for a in range(a_cnt):
            if not finished[a]:
                tid = nxt_list[a]
                if tid in (248044, 248046):
                    finished[a] = True
                else:
                    gen_ids[a].append(tid)
                    if tid == think_end_tid or "</think>" in tok.decode(gen_ids[a][-3:]):
                        saw_end_think[a] = True
                    elif saw_end_think[a] and stop_after_answer_line:
                        post_txt = tok.decode(gen_ids[a]).split("</think>")[-1].strip()
                        if post_txt and "\n" in tok.decode([tid]) and len(post_txt) >= 1:
                            finished[a] = True
        if all(finished):
            break

    del live
    if DEVICE.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()

    out = {}
    for a_i, (nm, _, _) in enumerate(arms):
        full_txt = tok.decode(gen_ids[a_i])
        if "</think>" in full_txt:
            _, ans_part = full_txt.split("</think>", 1)
            ans_clean = ans_part.strip().split("\n")[0].strip()
        else:
            ans_clean = full_txt.strip().split("\n")[-1].strip()
        out[nm] = {
            "n_gen_tokens": len(gen_ids[a_i]),
            "closed_think": "</think>" in full_txt,
            "final_answer": ans_clean,
            "full_trace": full_txt,
        }
    return out
