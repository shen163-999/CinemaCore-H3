# -*- coding: utf-8 -*-
"""Physical Action Prompt Compiler, State Ledger & [00:00.000] Timestamp Slicer for MiniMax-H3 Continuum.

Provides:
1. Real-world martial arts & physical interaction lexicon (kinetic chain, impact recoil, fabric/rain/dust
   inertia, steel-on-steel sparks, anatomical stability).
2. Persistent Scene / Character / Prop / Wardrobe State Ledger across 60-120 chunks (prevents drift
   in clothing, weapons, lighting, and facial identity across 5-10 minute sequences).
3. Local `[00:00.000]` timestamped script parser & chunk slicer aligned to MiniMax-H3 `17k+5` duration
   blocks, with explicit transition detection (`[CUT]`, `[FADE]`, `[SCENE]`, `转场`) so Continuum knows
   when to skip LAB seam anchoring.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

PHYSICAL_ACTION_LEXICON: Dict[str, str] = {
    "kinetic_chain": (
        "grounded weight transfer from planted feet through rotating hips and shoulders, "
        "natural center-of-gravity shift, crisp elbow-to-wrist strike follow-through"
    ),
    "impact_recoil": (
        "tactile impact recoil upon contact, realistic cloth ripple and hair inertia, "
        "micro-stagger absorbed by knee flexion, zero rubbery limb deformation"
    ),
    "weapon_clash": (
        "rigid forged steel blade geometry, instantaneous metallic sparks radiating from exact contact edge, "
        "synchronized high-frequency steel ring in 32kHz stereo audio"
    ),
    "environment_coupling": (
        "wet ground splash droplets reacting to footfalls, swirling mist displaced by blade wake, "
        "consistent natural directional rim lighting with grounded contact shadows"
    ),
    "live_action_camera": (
        "live-action 35mm anamorphic cinema lens, natural shutter motion blur, authentic skin pores and fabric weave, "
        "physically coherent depth of field, zero CGI plastic sheen"
    ),
}

_TS_RE = re.compile(r"^\s*\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\]\s*(.*)$")
_TRANSITION_HINTS = ("[cut]", "[fade]", "[scene]", "scene change", "cut to", "转场", "切换场景")


def format_timestamp(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    mins = int(sec // 60)
    rem = sec - mins * 60.0
    return f"[{mins:02d}:{rem:06.3f}]"


@dataclass
class StateLedger:
    """Immutable-first scene/character/prop/wardrobe continuity ledger across long Continuum runs."""

    scene: str = ""
    lighting: str = ""
    characters: Dict[str, str] = field(default_factory=dict)
    wardrobe: Dict[str, str] = field(default_factory=dict)
    props: Dict[str, str] = field(default_factory=dict)
    audio_ambience: str = ""

    def to_anchor_clause(self) -> str:
        parts: List[str] = []
        if self.scene:
            parts.append(f"Setting: {self.scene}.")
        if self.lighting:
            parts.append(f"Lighting: {self.lighting}.")
        if self.characters:
            c_txt = "; ".join(f"{k}: {v}" for k, v in self.characters.items())
            parts.append(f"Characters: {c_txt}.")
        if self.wardrobe:
            w_txt = "; ".join(f"{k} wearing {v}" for k, v in self.wardrobe.items())
            parts.append(f"Wardrobe: {w_txt}.")
        if self.props:
            p_txt = "; ".join(f"{k}: {v}" for k, v in self.props.items())
            parts.append(f"Props: {p_txt}.")
        if self.audio_ambience:
            parts.append(f"Stereo 32kHz Audio: {self.audio_ambience}.")
        return " ".join(parts)

    def update(self, patch: Dict[str, Any]) -> None:
        if "scene" in patch:
            self.scene = str(patch["scene"])
        if "lighting" in patch:
            self.lighting = str(patch["lighting"])
        if "audio_ambience" in patch:
            self.audio_ambience = str(patch["audio_ambience"])
        for bucket in ("characters", "wardrobe", "props"):
            if isinstance(patch.get(bucket), dict):
                getattr(self, bucket).update({str(k): str(v) for k, v in patch[bucket].items()})


@dataclass
class CompiledChunkPrompt:
    chunk_index: int
    start_s: float
    end_s: float
    timestamp_tag: str
    raw_action: str
    compiled_prompt: str
    explicit_transition: bool
    physics_tags: List[str]


def _detect_physics_tags(text: str) -> List[str]:
    low = text.lower()
    tags = ["live_action_camera"]
    if any(k in low for k in ("sword", "blade", "spear", "clash", "parry", "剑", "刀", "兵器", "交锋")):
        tags.append("weapon_clash")
    if any(k in low for k in ("punch", "kick", "strike", "leap", "martial", "fight", "武打", "格斗", "出拳", "腾空")):
        tags.extend(["kinetic_chain", "impact_recoil"])
    if any(k in low for k in ("rain", "mist", "water", "dust", "bamboo", "wind", "雨", "雾", "水", "尘", "竹林")):
        tags.append("environment_coupling")
    return list(dict.fromkeys(tags))


def parse_timestamped_script(script_text: str) -> List[Dict[str, Any]]:
    """Parse local `[MM:SS.mmm] action description` lines into ordered timestamped events."""
    events: List[Dict[str, Any]] = []
    for line in script_text.splitlines():
        s = line.strip()
        if not s:
            continue
        m = _TS_RE.match(s)
        if m:
            mins = int(m.group(1))
            secs = int(m.group(2))
            ms = int(m.group(3).ljust(3, "0")) if m.group(3) else 0
            t_s = mins * 60.0 + secs + ms / 1000.0
            body = m.group(4).strip()
        else:
            t_s = (events[-1]["t_s"] + 5.0) if events else 0.0
            body = s
        is_trans = any(h in body.lower() for h in _TRANSITION_HINTS)
        events.append({"t_s": round(t_s, 3), "text": body, "explicit_transition": is_trans})
    return events


def compile_chunk_prompts(
    *,
    script_text: Optional[str] = None,
    chunk_actions: Optional[List[str]] = None,
    ledger: Optional[StateLedger] = None,
    chunk_duration_s: float = 5.167,
    overlap_s: float = 0.917,
    num_chunks: Optional[int] = None,
    enable_physics_lexicon: bool = True,
) -> List[CompiledChunkPrompt]:
    """Slice a timestamped script (or action list) into per-chunk compiled prompts anchored by StateLedger."""
    stride_s = max(1.0, float(chunk_duration_s) - float(overlap_s))
    events = parse_timestamped_script(script_text) if script_text else []

    if chunk_actions:
        n_total = len(chunk_actions) if num_chunks is None else int(num_chunks)
    elif events:
        if num_chunks is not None:
            n_total = int(num_chunks)
        else:
            max_t = max(e["t_s"] for e in events) + chunk_duration_s
            n_total = max(1, int(round((max_t - overlap_s) / stride_s)))
    else:
        n_total = max(1, int(num_chunks or 1))

    anchor_prefix = ledger.to_anchor_clause() if ledger is not None else ""
    compiled: List[CompiledChunkPrompt] = []

    for ci in range(n_total):
        t0 = round(ci * stride_s, 3)
        t1 = round(t0 + chunk_duration_s, 3)
        ts_tag = f"{format_timestamp(t0)}-{format_timestamp(t1)}"

        if chunk_actions:
            raw_act = chunk_actions[min(ci, len(chunk_actions) - 1)]
            is_trans = any(h in raw_act.lower() for h in _TRANSITION_HINTS)
        elif events:
            in_win = [e for e in events if t0 <= e["t_s"] < t1]
            if not in_win:
                prev = [e for e in events if e["t_s"] <= t0]
                in_win = [prev[-1] if prev else events[0]]
            raw_act = " ".join(e["text"] for e in in_win)
            is_trans = any(e["explicit_transition"] for e in in_win)
        else:
            raw_act = "Continuous natural live-action motion maintaining exact visual and acoustic continuity."
            is_trans = False

        p_tags = _detect_physics_tags(raw_act) if enable_physics_lexicon else []
        phys_clause = " ".join(PHYSICAL_ACTION_LEXICON[t] for t in p_tags if t in PHYSICAL_ACTION_LEXICON)
        pieces = [p for p in (anchor_prefix, f"{format_timestamp(t0)} {raw_act}", phys_clause) if p]
        compiled.append(
            CompiledChunkPrompt(
                chunk_index=ci + 1,
                start_s=t0,
                end_s=t1,
                timestamp_tag=ts_tag,
                raw_action=raw_act,
                compiled_prompt=" ".join(pieces),
                explicit_transition=bool(is_trans),
                physics_tags=p_tags,
            )
        )
    return compiled
