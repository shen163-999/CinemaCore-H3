# -*- coding: utf-8 -*-
"""Stage 1 Standalone Subprocess: Qwen3-VL-8B-FP8 Director Expansion + ClipProj v3.1 Conditioning.

Two-in-One ("一鱼两吃") isolated worker:
  1. Uses Qwen3-VL-8B-Instruct-FP8 to expand a user concept into a MiniMax-H3 structured audiovisual
     script (`integrated_multimodal_description`, `overall_soundscape`, `non_diegetic_music`) +
     tactical JSON sheet, strictly enforcing `<d>[Language] ...</d>` dialogue tags & `Speaker ID`.
  2. Extracts Tap-24 hidden states (raw tokenization, add_special_tokens=False, optional `<Picture i>:`
     multimodal vision splicing via Qwen3-VL vision tower) and projects them into MiniMax-H3's
     `[1, seq, 5120]` conditioning space via ClipProj v3.1 (Linear or -mlp, zero silent key drops).
  3. Saves conditioning cache `.pt` + JSON report and exits cleanly so 100% VRAM & RAM are reclaimed!

VRAM Safety:
  - `--vram-profile 12gb`: loads with max_memory budget <= 10.0 GiB (offloads spill if needed).
  - `--vram-profile 8gb`: enforces `torch.cuda.set_per_process_memory_fraction` at 7.2 GiB cap AND
    forces explicit layer-offload (`max_memory={0: "4.6GiB", "cpu": "11GiB"}`), NEVER calling full `.to("cuda")`!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

H3_ROOT = Path(__file__).resolve().parents[1]
if str(H3_ROOT) not in sys.path:
    sys.path.insert(0, str(H3_ROOT))

from runtime_h3.clipproj_loader import ClipProjProjector

DEFAULT_MODEL_DIR = H3_ROOT / "models" / "qwen3_vl_8b_fp8"
DEFAULT_H3_TOK_DIR = H3_ROOT / "models" / "h3_tokenizer" / "tokenizer"
DEFAULT_CLIPPROJ_LINEAR = H3_ROOT / "models" / "clipproj" / "mmh3-8b-ClipProj-v3.1.safetensors"
DEFAULT_CLIPPROJ_MLP = H3_ROOT / "models" / "clipproj" / "mmh3-8b-ClipProj-v3.1-mlp.safetensors"

DIRECTOR_SYSTEM_PROMPT = """You are a grounded 35mm documentary & naturalistic cinema director for MiniMax-H3.
Convert the user's brief into a valid JSON object with EXACTLY these keys:
{
  "shot_title": "short title",
  "domain": "documentary | portrait | action | general",
  "duration_s": 5,
  "speakers": [{"speaker_id": "SPK_01", "voice_profile": "natural understated voice, gender, age, accent"}],
  "integrated_multimodal_description": "Restrained, naturalistic English visual+micro-expression+camera+ambient sound timeline matching duration. Focus on subtle eye gaze shifts, natural blinking, quiet breathing, micro facial muscle changes, realistic unretouched skin, and understated physical motion. STRICTLY FORBIDDEN theatrical/melodramatic words: roars, clenched jaw, violently, dramatic slow-mo, exaggerated, screaming, furious, epic sparks. Wrap ANY spoken dialogue strictly inside <d>[Language] exact words</d> preceded by [SPK_01] if multiple speakers.",
  "overall_soundscape": "Natural 32kHz stereo spatial room tone, realistic environmental ambience, and subtle organic foley.",
  "non_diegetic_music": "None (pure diegetic realism) or subtle score only if explicitly requested."
}
Output ONLY valid JSON, no markdown code fences."""

# Verified by Phase E mathematical calibration (outputs/phaseE_fast_realism_5min/tap_layer_calibration.json):
#   hidden_states[24] (0-based block 23 output): xn_rms=1.0116, channel_std=0.9741, mlp_norm=300.87, cos(mlp,lin)=0.95742 (EXACT MATCH!)
#   hidden_states[25] (0-based block 24 output): xn_rms=1.2470, mlp_norm=1515.94 (5x blow-up!), cos(mlp,lin)=0.38474 (WRONG!)
TAP_LAYER_OFFSET = 0


def _nvml_vram_gib() -> float:
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(h)
        return round(info.used / (1024 ** 3), 3)
    except Exception:
        return round(torch.cuda.memory_reserved() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0


def _rss_gib() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3), 3)


def enforce_vram_profile(profile: str) -> Dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    total_gib = props.total_memory / (1024 ** 3)
    if profile == "8gb":
        cap_gib = 7.20
        frac = min(0.95, max(0.35, cap_gib / total_gib))
        torch.cuda.set_per_process_memory_fraction(frac, device=0)
        # Strict layer-offload ceiling: keep model GPU shard <= 4.4 GiB so KV + ClipProj + vision fit <= 6.8 GiB!
        max_mem = {0: "4400MiB", "cpu": "11GiB"}
        return {"profile": "8gb", "cap_gib": cap_gib, "fraction": round(frac, 4), "max_memory": max_mem, "layer_offload": True}
    else:
        max_mem = {0: "10500MiB", "cpu": "11GiB"}
        return {"profile": "12gb", "cap_gib": round(total_gib, 2), "fraction": None, "max_memory": max_mem, "layer_offload": False}


def load_qwen3vl_fp8(model_dir: Path, vram_cfg: Dict[str, Any]):
    t0 = time.perf_counter()
    # Always use accelerate device_map="auto" with strict max_memory so 8GB never does full .to("cuda")!
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_dir),
        dtype="auto",
        device_map="auto",
        max_memory=vram_cfg["max_memory"],
        low_cpu_mem_usage=True,
        offload_folder=str(H3_ROOT / "tmp" / "qwen3vl_offload"),
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(str(model_dir))
    # Official H3 tokenizer with <d> special token support for Stage-1 conditioning tokenization
    h3_tok = AutoTokenizer.from_pretrained(str(DEFAULT_H3_TOK_DIR if DEFAULT_H3_TOK_DIR.is_dir() else model_dir))
    dev_counts: Dict[str, int] = {}
    if hasattr(model, "hf_device_map") and isinstance(model.hf_device_map, dict):
        for v in model.hf_device_map.values():
            k = str(v)
            dev_counts[k] = dev_counts.get(k, 0) + 1
    return model, processor, h3_tok, {
        "load_s": round(time.perf_counter() - t0, 2),
        "device_map_summary": dev_counts,
        "vram_after_load_gib": _nvml_vram_gib(),
        "torch_alloc_gib": round(torch.cuda.memory_allocated() / (1024 ** 3), 3),
        "rss_gib": _rss_gib(),
    }


def _ensure_dialogue_and_speaker_compliance(plan: Dict[str, Any], raw_idea: str) -> Dict[str, Any]:
    desc = str(plan.get("integrated_multimodal_description") or "").strip()
    if not desc:
        desc = raw_idea.strip()
    speakers = plan.get("speakers")
    if not isinstance(speakers, list) or not speakers:
        speakers = [{"speaker_id": "SPK_01", "voice_profile": "Natural calm voice matching character appearance"}]
        plan["speakers"] = speakers
    # Auto-normalize EVERY <d>...</d> block (supporting multiline & Chinese/English) to strictly `<d>[Language] text</d>`
    _LANG_ALIASES = {
        "zh": "Chinese",
        "cn": "Chinese",
        "chinese": "Chinese",
        "mandarin": "Chinese",
        "中文": "Chinese",
        "普通话": "Chinese",
        "en": "English",
        "english": "English",
        "英文": "English",
        "英语": "English",
    }

    def _norm_dlg(m: re.Match) -> str:
        inner = m.group(1).strip()
        if not inner:
            return ""
        lm = re.match(r"^\[([^\]]+)\]\s*(.+)$", inner, flags=re.S)
        if lm:
            raw_lang = lm.group(1).strip()
            body = lm.group(2).strip()
            norm_lang = _LANG_ALIASES.get(raw_lang.lower(), raw_lang if re.match(r"^[A-Za-z]+$", raw_lang) else (
                "Chinese" if re.search(r"[\u4e00-\u9fff]", body) else "English"
            ))
            return f"<d>[{norm_lang}] {body}</d>"
        lang = "Chinese" if re.search(r"[\u4e00-\u9fff]", inner) else "English"
        return f"<d>[{lang}] {inner}</d>"

    desc = re.sub(r"<d>(.*?)</d>", _norm_dlg, desc, flags=re.S)
    open_cnt = len(re.findall(r"<d>", desc))
    close_cnt = len(re.findall(r"</d>", desc))
    if open_cnt == 0 and close_cnt == 0:
        plan["dialogue_tags_valid"] = True
    elif open_cnt != close_cnt:
        plan["dialogue_tags_valid"] = False
    else:
        blocks = re.findall(r"<d>(.*?)</d>", desc, flags=re.S)
        plan["dialogue_tags_valid"] = bool(blocks) and all(
            bool(re.match(r"^\[[A-Za-z]+\]\s+\S", b.strip(), flags=re.S)) for b in blocks
        )
    plan["integrated_multimodal_description"] = desc
    plan["overall_soundscape"] = str(plan.get("overall_soundscape") or "Natural 32kHz stereo room tone and crisp physical foley.")
    plan["non_diegetic_music"] = str(plan.get("non_diegetic_music") or "None.")
    return plan


def format_h3_prompt(plan: Dict[str, Any]) -> str:
    spk_lines = []
    for sp in plan.get("speakers") or []:
        if isinstance(sp, dict) and sp.get("speaker_id"):
            spk_lines.append(f"[{sp['speaker_id']}]: {sp.get('voice_profile', '')}")
    spk_block = ("\n".join(spk_lines) + "\n") if spk_lines else ""
    return (
        f"integrated_multimodal_description:\n{spk_block}{plan['integrated_multimodal_description']}\n\n"
        f"overall_soundscape:\n{plan['overall_soundscape']}\n\n"
        f"non_diegetic_music:\n{plan['non_diegetic_music']}"
    )


@torch.no_grad()
def expand_script_with_qwen3vl(
    model,
    processor,
    idea: str,
    duration_s: float = 5.0,
    ref_images: Optional[List[Path]] = None,
    max_new_tokens: int = 384,
) -> Tuple[Dict[str, Any], float]:
    t0 = time.perf_counter()
    user_content: List[Dict[str, Any]] = []
    pil_imgs: List[Image.Image] = []
    for p in (ref_images or []):
        if p.is_file():
            im = Image.open(p).convert("RGB")
            pil_imgs.append(im)
            user_content.append({"type": "image", "image": im})
    user_content.append({
        "type": "text",
        "text": f"Target duration: {duration_s:.1f}s. User brief:\n{idea}",
    })
    messages = [
        {"role": "system", "content": DIRECTOR_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=pil_imgs if pil_imgs else None, return_tensors="pt")
    first_dev = next(model.parameters()).device
    inputs = {k: v.to(first_dev) if torch.is_tensor(v) else v for k, v in inputs.items()}
    gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = gen_ids[:, inputs["input_ids"].shape[1]:]
    raw_out = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    # Robust JSON extraction
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_out, flags=re.I).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    try:
        plan = json.loads(m.group(0) if m else cleaned)
    except Exception:
        plan = {"shot_title": "h3_shot", "domain": "general", "duration_s": duration_s, "integrated_multimodal_description": raw_out}
    plan = _ensure_dialogue_and_speaker_compliance(plan, idea)
    del inputs, gen_ids, trimmed
    torch.cuda.empty_cache()
    return plan, round(time.perf_counter() - t0, 2)


@torch.no_grad()
def extract_tap_hidden_states(
    model,
    h3_tok,
    processor,
    prompt_text: str,
    tap_layer: int = 24,
    ref_images: Optional[List[Path]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Extract raw Tap-24 hidden states [1, S, 4096] + MiniMax token_tags [S] (0=vision, 1=text).

    Follows exact MiniMax-H3 / ClipProj raw tokenization: NO chat template, add_special_tokens=False!
    """
    first_dev = next(model.parameters()).device
    pil_imgs = [Image.open(p).convert("RGB") for p in (ref_images or []) if p.is_file()]

    if not pil_imgs:
        enc = h3_tok(prompt_text, add_special_tokens=False, return_tensors="pt")
        input_ids = enc["input_ids"].to(first_dev)
        attn_mask = enc["attention_mask"].to(first_dev)
        # Forward through base Qwen3VLModel (no lm_head!) capturing exact hidden_states[tap_layer]
        out = model.model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        # Calibrated tap_layer index: out.hidden_states[24] (TAP_LAYER_OFFSET=0) verified via ClipProj mean_in/std_in!
        eff_tap_idx = int(tap_layer) + int(TAP_LAYER_OFFSET)
        h = out.hidden_states[eff_tap_idx].detach().float().cpu()
        seq_len = int(h.shape[1])
        tags = torch.ones(seq_len, dtype=torch.long)
        token_ids = input_ids[0].detach().cpu().tolist()
        del out, input_ids, attn_mask
    else:
        # Splice <Picture i>: <|vision_start|><|image_pad|><|vision_end|> prefix matching MiniMax-H3
        prefix = "".join(f"<Picture {i+1}>: <|vision_start|><|image_pad|><|vision_end|>" for i in range(len(pil_imgs)))
        full_raw = prefix + prompt_text
        proc_in = processor(text=[full_raw], images=pil_imgs, add_special_tokens=False, return_tensors="pt")
        proc_in = {k: v.to(first_dev) if torch.is_tensor(v) else v for k, v in proc_in.items()}
        out = model.model(**proc_in, output_hidden_states=True, use_cache=False, return_dict=True)
        eff_tap_idx = int(tap_layer) + int(TAP_LAYER_OFFSET)
        h = out.hidden_states[eff_tap_idx].detach().float().cpu()
        ids_cpu = proc_in["input_ids"][0].detach().cpu()
        token_ids = ids_cpu.tolist()
        # Tag vision tokens (vision_start=151652, image_pad=151655, vision_end=151653) as 0, text as 1
        tags = torch.ones(len(token_ids), dtype=torch.long)
        for idx, tid in enumerate(token_ids):
            if tid in (151652, 151653, 151655):
                tags[idx] = 0
        del out, proc_in

    torch.cuda.empty_cache()
    return h, tags, token_ids


def main() -> int:
    ap = argparse.ArgumentParser(description="CinemaCore H3 Stage 1: Qwen3-VL-8B-FP8 + ClipProj v3.1 Worker")
    ap.add_argument("--idea", required=True, help="Brief prompt or pre-formatted H3 script")
    ap.add_argument("--out-pt", required=True, help="Output conditioning cache .pt path")
    ap.add_argument("--out-json", required=True, help="Output telemetry & script JSON path")
    ap.add_argument("--vram-profile", choices=["12gb", "8gb"], default="12gb")
    ap.add_argument("--clipproj", choices=["mlp", "linear"], default="mlp")
    ap.add_argument("--clipproj-path", default="", help="Optional explicit ClipProj safetensors path")
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--skip-expand", action="store_true", help="Encode --idea directly without LLM rewrite")
    ap.add_argument("--ref-images", nargs="*", default=[], help="Optional reference image paths")
    args = ap.parse_args()

    t_start = time.perf_counter()
    vram_cfg = enforce_vram_profile(args.vram_profile)
    torch.cuda.reset_peak_memory_stats()

    cp_path = Path(args.clipproj_path) if args.clipproj_path else (
        DEFAULT_CLIPPROJ_MLP if args.clipproj == "mlp" else DEFAULT_CLIPPROJ_LINEAR
    )

    model, processor, h3_tok, load_info = load_qwen3vl_fp8(DEFAULT_MODEL_DIR, vram_cfg)
    ref_paths = [Path(p) for p in args.ref_images if p]

    if args.skip_expand:
        plan = _ensure_dialogue_and_speaker_compliance({"integrated_multimodal_description": args.idea}, args.idea)
        h3_prompt = args.idea
        expand_s = 0.0
    else:
        plan, expand_s = expand_script_with_qwen3vl(model, processor, args.idea, duration_s=args.duration, ref_images=ref_paths)
        h3_prompt = format_h3_prompt(plan)

    # Free KV cache before Tap-24 extraction + ClipProj
    gc.collect()
    torch.cuda.empty_cache()

    # Load ClipProj on CPU/GPU (small enough: 40MB Linear or 576MB FP16 MLP!)
    t_enc = time.perf_counter()
    # Read tap layer from ClipProj metadata before running encoder
    proj_dev = "cpu" if args.vram_profile == "8gb" else "cuda:0"
    projector = ClipProjProjector(cp_path, device=proj_dev)
    # Phase 0 verified ClipProj is calibrated for text tokens; multi-shot ref images go through
    # VisualVAE DopeRef latent conditioning (Stage 2) while Qwen3-VL vision guides script expansion above!
    h_tap, token_tags, token_ids = extract_tap_hidden_states(
        model, h3_tok, processor, h3_prompt, tap_layer=projector.tap, ref_images=None
    )
    cond = projector(h_tap).to(dtype=torch.bfloat16).cpu()
    encode_s = round(time.perf_counter() - t_enc, 2)

    assert torch.isfinite(cond).all(), "Non-finite values detected in ClipProj conditioning output!"

    clipproj_audit = projector.audit_info()
    out_pt = Path(args.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "cond": cond,
        "token_tags": token_tags,
        "token_ids": token_ids,
        "h3_prompt": h3_prompt,
        "tactical_plan": plan,
        "clipproj_audit": clipproj_audit,
    }, str(out_pt))

    peak_torch_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    peak_torch_res = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3)
    peak_nvml = _nvml_vram_gib()
    peak_rss = _rss_gib()

    # Explicit cleanup before exit
    del projector, model, processor, h_tap
    gc.collect()
    torch.cuda.empty_cache()

    report = {
        "ok": True,
        "vram_profile": args.vram_profile,
        "vram_guard": vram_cfg,
        "load_info": load_info,
        "clipproj_audit": clipproj_audit,
        "timings_s": {
            "load_s": load_info["load_s"],
            "expand_s": expand_s,
            "encode_project_s": encode_s,
            "total_wall_s": round(time.perf_counter() - t_start, 2),
        },
        "telemetry": {
            "peak_torch_alloc_gib": peak_torch_alloc,
            "peak_torch_reserved_gib": peak_torch_res,
            "peak_nvml_vram_gib": peak_nvml,
            "peak_rss_gib": peak_rss,
        },
        "conditioning": {
            "shape": list(cond.shape),
            "dtype": str(cond.dtype),
            "finite": True,
            "vision_tokens": int((token_tags == 0).sum().item()),
            "text_tokens": int((token_tags == 1).sum().item()),
            "mean_l2_norm": round(float(cond.float().norm(dim=-1).mean().item()), 3),
            "max_l2_norm": round(float(cond.float().norm(dim=-1).max().item()), 3),
        },
        "tactical_plan": plan,
        "h3_prompt": h3_prompt,
        "out_pt": str(out_pt),
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "profile": args.vram_profile,
        "clipproj": args.clipproj,
        "cond_shape": report["conditioning"]["shape"],
        "peak_torch_alloc_gib": peak_torch_alloc,
        "peak_torch_reserved_gib": peak_torch_res,
        "peak_rss_gib": peak_rss,
        "wall_s": report["timings_s"]["total_wall_s"],
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
