#!/usr/bin/env python3
"""Build the signature 15.8-second 1280x720 H.264/AAC demo video for mlx-Yue.

Dual signature showcase (zero generic text-to-music):
  - Beat 1  (0.0s - 7.8s): Editable ABC Score -> 160 BPM Heavy-Metal Happy Birthday
  - Beat 2A (7.8s - 10.3s): BEFORE - Raw Solo Piano -> Native MLX SheetSage2 ABC Transcription
  - Beat 2B (10.3s - 15.8s): AFTER - Same Transcribed Melody -> Full-Band Lo-Fi Cover

Layers:
  1. Obsidian studio backdrop (docs/assets/studio_backdrop.jpg)
  2. Transparent Dark-Bento Glass HUD overlays rendered via Playwright Chromium
  3. 30fps live FFT audio-reactive spectrum, unified progress rail, and live clock

Uses relative repo paths only. Pass --x-copy to write an optional extra copy.
"""
from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BG = REPO_ROOT / "docs/assets/studio_backdrop.jpg"
DEFAULT_OUT_MP4 = REPO_ROOT / "docs/assets/mlx_yue_demo_15s.mp4"
DEFAULT_POSTER = REPO_ROOT / "docs/assets/mlx_yue_demo_poster.jpg"

# Verified native MLX outputs & official reference source
DEFAULT_BEAT1_AUDIO = REPO_ROOT / "docs/audio/fullsong/3d90709acca67112e636.mp3"  # cover_birthday 8-step
DEFAULT_BEAT2A_AUDIO = REPO_ROOT / "outputs/official_fullsong/reference/1b91eef30046ca2f0cf5633e-score.mp3"
DEFAULT_BEAT2B_AUDIO = REPO_ROOT / "outputs/official_fullsong/audio_to_cover/fast_8step/audio.flac"

W, H = 1280, 720
FPS = 30
SR = 48000

BEAT1_START = 16.75
BEAT1_DUR = 7.8
BEAT2A_DUR = 2.5
BEAT2B_START = 22.00
BEAT2B_DUR = 5.5
T_2A = BEAT1_DUR  # 7.8s
T_2B = BEAT1_DUR + BEAT2A_DUR  # 10.3s
TOTAL_SEC = BEAT1_DUR + BEAT2A_DUR + BEAT2B_DUR  # 15.8s
CROSSFADE_SEC = 0.08

# Dedicated glass waveform stage coordinates (matched to CSS below)
STAGE_X0, STAGE_Y0, STAGE_X1, STAGE_Y1 = 68, 286, 1212, 466


def _html_template(beat: dict) -> str:
    accent = beat["accent"]
    accent_rgb = beat["accent_rgb"]
    accent_soft = beat["accent_soft"]
    abc_border = f"rgba({accent_rgb}, 0.52)" if beat.get("highlight_abc") else "rgba(148, 163, 184, 0.22)"
    abc_bg = f"rgba({accent_rgb}, 0.10)" if beat.get("highlight_abc") else "rgba(10, 15, 25, 0.78)"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1280px;
    height: 720px;
    background: transparent;
    overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Helvetica Neue", sans-serif;
    color: #f4f6fb;
    -webkit-font-smoothing: antialiased;
  }}
  .canvas {{
    position: relative;
    width: 1280px;
    height: 720px;
    padding: 32px 68px 28px 68px;
  }}
  .topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 13px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }}
  .pill {{
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 6px 14px;
    border-radius: 999px;
    background: rgba(12, 19, 31, 0.74);
    border: 1px solid rgba({accent_rgb}, 0.36);
    color: #e6f4f1;
  }}
  .dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: {accent};
    box-shadow: 0 0 12px rgba({accent_rgb}, 0.9);
  }}
  .handle {{
    color: rgba(203, 213, 225, 0.85);
    font-size: 13px;
  }}
  .progress-rail-spacer {{
    height: 18px;
  }}
  .hero {{
    margin-top: 22px;
  }}
  .eyebrow-row {{
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 10px;
  }}
  .mode-badge {{
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.08em;
    padding: 4px 10px;
    border-radius: 6px;
    background: rgba({accent_rgb}, 0.16);
    border: 1px solid rgba({accent_rgb}, 0.48);
    color: {accent_soft};
  }}
  .step-tag {{
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 12px;
    color: rgba(186, 200, 218, 0.85);
    letter-spacing: 0.05em;
  }}
  h1 {{
    font-size: 46px;
    font-weight: 750;
    letter-spacing: -0.025em;
    line-height: 1.08;
    color: #f8fafc;
    text-shadow: 0 2px 24px rgba(0, 0, 0, 0.55);
  }}
  .subtitle {{
    margin-top: 10px;
    font-size: 20px;
    font-weight: 450;
    color: rgba(203, 213, 225, 0.92);
    letter-spacing: -0.005em;
  }}
  .subtitle strong {{
    color: {accent_soft};
    font-weight: 650;
  }}

  /* Dedicated glass waveform card (matches STAGE_X0..X1, STAGE_Y0..Y1 = 68,286 -> 1212,466) */
  .wave-stage {{
    position: absolute;
    left: 68px;
    top: 286px;
    width: 1144px;
    height: 180px;
    border-radius: 20px;
    background: linear-gradient(180deg, rgba(13, 19, 31, 0.68) 0%, rgba(9, 13, 22, 0.78) 100%);
    border: 1px solid rgba({accent_rgb}, 0.30);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 18px 48px rgba(0, 0, 0, 0.45);
  }}
  .wave-label-left {{
    position: absolute;
    left: 26px;
    top: 16px;
    display: flex;
    align-items: center;
    gap: 10px;
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 12px;
    letter-spacing: 0.07em;
    color: rgba(226, 232, 240, 0.92);
  }}
  .live-chip {{
    padding: 2px 8px;
    border-radius: 4px;
    background: rgba({accent_rgb}, 0.22);
    color: {accent_soft};
    font-weight: 700;
  }}
  .wave-label-right {{
    position: absolute;
    right: 26px;
    top: 16px;
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 12px;
    color: rgba(148, 163, 184, 0.92);
    letter-spacing: 0.05em;
  }}

  /* Terminal + ABC snippet row */
  .code-row {{
    position: absolute;
    left: 68px;
    top: 486px;
    width: 1144px;
    display: grid;
    grid-template-columns: 1.18fr 1.14fr;
    gap: 16px;
  }}
  .glass-card {{
    padding: 14px 18px;
    border-radius: 14px;
    background: rgba(10, 15, 25, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.22);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.05);
  }}
  .glass-card.abc-card {{
    background: {abc_bg};
    border-color: {abc_border};
  }}
  .card-title {{
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.09em;
    color: rgba(148, 163, 184, 0.88);
    text-transform: uppercase;
    margin-bottom: 6px;
  }}
  .abc-card .card-title {{
    color: {accent_soft};
  }}
  .mono-line {{
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 12.2px;
    line-height: 1.52;
    color: #e2e8f0;
    white-space: nowrap;
    overflow: hidden;
  }}
  .mono-line .prompt {{ color: {accent}; font-weight: 700; }}
  .mono-line .flag {{ color: {accent_soft}; }}
  .mono-line .muted {{ color: rgba(148, 163, 184, 0.78); }}

  /* Bottom 3-KPI strip */
  .kpi-row {{
    position: absolute;
    left: 68px;
    top: 590px;
    width: 1144px;
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 16px;
  }}
  .kpi {{
    padding: 13px 20px;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(16, 24, 39, 0.84) 0%, rgba(11, 16, 27, 0.88) 100%);
    border: 1px solid rgba({accent_rgb}, 0.24);
  }}
  .kpi-label {{
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 11px;
    letter-spacing: 0.08em;
    color: rgba(148, 163, 184, 0.88);
    text-transform: uppercase;
  }}
  .kpi-value {{
    margin-top: 4px;
    font-size: 25px;
    font-weight: 750;
    letter-spacing: -0.02em;
    color: {accent_soft};
  }}
  .kpi-value.neutral {{
    color: #f8fafc;
  }}
  .kpi-sub {{
    margin-top: 2px;
    font-size: 12px;
    color: rgba(186, 200, 218, 0.80);
  }}

  .footer {{
    position: absolute;
    left: 68px;
    right: 68px;
    bottom: 14px;
    display: flex;
    justify-content: space-between;
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 11px;
    letter-spacing: 0.05em;
    color: rgba(148, 163, 184, 0.72);
  }}
</style>
</head>
<body>
  <div class="canvas">
    <div class="topbar">
      <div class="pill"><span class="dot"></span>M3 MAX 128GB &middot; PURE MLX &middot; 0 PYTORCH</div>
      <div class="handle">@vanchYe &middot; github.com/vanch007/mlx-Yue</div>
    </div>
    <div class="progress-rail-spacer"></div>

    <div class="hero">
      <div class="eyebrow-row">
        <span class="mode-badge">{beat["badge"]}</span>
        <span class="step-tag">{beat["step_tag"]}</span>
      </div>
      <h1>{beat["headline"]}</h1>
      <div class="subtitle">{beat["subtitle"]}</div>
    </div>

    <div class="wave-stage">
      <div class="wave-label-left"><span class="live-chip">{beat["live_chip"]}</span>{beat["track_label"]}</div>
      <div class="wave-label-right">{beat["audio_meta"]}</div>
    </div>

    <div class="code-row">
      <div class="glass-card">
        <div class="card-title">{beat["cli_title"]}</div>
        <div class="mono-line">{beat["cli_line1"]}</div>
        <div class="mono-line">{beat["cli_line2"]}</div>
      </div>
      <div class="glass-card abc-card">
        <div class="card-title">{beat["abc_title"]}</div>
        <div class="mono-line">{beat["abc_line1"]}</div>
        <div class="mono-line">{beat["abc_line2"]}</div>
      </div>
    </div>

    <div class="kpi-row">
      <div class="kpi">
        <div class="kpi-label">{beat["kpis"][0][0]}</div>
        <div class="kpi-value">{beat["kpis"][0][1]}</div>
        <div class="kpi-sub">{beat["kpis"][0][2]}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">{beat["kpis"][1][0]}</div>
        <div class="kpi-value neutral">{beat["kpis"][1][1]}</div>
        <div class="kpi-sub">{beat["kpis"][1][2]}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">{beat["kpis"][2][0]}</div>
        <div class="kpi-value neutral">{beat["kpis"][2][1]}</div>
        <div class="kpi-sub">{beat["kpis"][2][2]}</div>
      </div>
    </div>

    <div class="footer">
      <span>REAL M3 MAX OUTPUT &middot; LOUDNESS MATCHED (-14 LUFS) &middot; 48 KHZ STEREO</span>
      <span style="padding-right: 112px;">APACHE 2.0 &middot; OPEN SOURCE</span>
    </div>
  </div>
</body>
</html>
"""


BEATS = [
    {
        "id": "beat1",
        "accent": "#f59e0b",
        "accent_rgb": "245, 158, 11",
        "accent_soft": "#fcd34d",
        "highlight_abc": False,
        "badge": "01 / 02  ·  SYMBOLIC ABC → HEAVY METAL",
        "step_tag": "8-BIT AR + BF16 NAR (8 STEPS) + FP32 VAE",
        "headline": "Editable ABC Score → 160 BPM Heavy Metal",
        "subtitle": "Happy Birthday &middot; Zero-Shot MLX Cover &middot; <strong>64.8 s full song in 46.8 s</strong>",
        "live_chip": "LIVE AUDIO",
        "track_label": "cover_birthday  /  160 BPM Screamed Metal",
        "audio_meta": "48 kHz STEREO  ·  NAR 14.2 s  ·  VAE 2.4 s",
        "cli_title": "CLI Command",
        "cli_line1": '<span class="prompt">$</span> mlx-yue generate birthday_metal.json <span class="flag">--steps 8</span>',
        "cli_line2": '<span class="muted">+</span> <span class="flag">--precision 8bit</span> <span class="muted">·</span> <span class="flag">--compiled-decode</span> <span class="muted">·</span> <span class="flag">variations</span>',
        "abc_title": "Conditioned ABC Score (Real Input)",
        "abc_line1": '<span class="muted">% chorus  V: Vocal  (Q:1/4=160)</span>',
        "abc_line2": '<span class="flag">"F"</span>z16c6c2 | <span class="flag">"F"</span>d8c8f8 | <span class="flag">"C"</span>e12z4c6c2 |',
        "kpis": [
            ("SPEED (END-TO-END)", "0.72 RTF", "1.39× real-time on M3 Max"),
            ("PEAK MEMORY", "11.2 GiB", "Fits 16GB / 24GB Mac · 0 PyTorch"),
            ("COST & PRIVACY", "$0 / mo", "100% offline · 48 kHz FLAC"),
        ],
    },
    {
        "id": "beat2a",
        "accent": "#38bdf8",
        "accent_rgb": "56, 189, 248",
        "accent_soft": "#7dd3fc",
        "highlight_abc": True,
        "badge": "02 / 02  ·  BEFORE · RAW SOURCE AUDIO",
        "step_tag": "NATIVE MLX SHEETSAGE2 + MERT2 TRANSCRIPTION",
        "headline": "Audio → Native MLX SheetSage2 ABC Transcription",
        "subtitle": "Dry Solo Piano &rarr; MERT2 + SheetSage2 transcribes in <strong>15.4 s (0 PyTorch)</strong>",
        "live_chip": "BEFORE",
        "track_label": "Source Piano Recording  /  K:D#m  (85 BPM)",
        "audio_meta": "STEP 1 / 2  ·  AUDIO → EDITABLE ABC",
        "cli_title": "End-to-End Cover Command",
        "cli_line1": '<span class="prompt">$</span> mlx-yue cover <span class="flag">--audio piano.mp3 --task full --steps 8</span>',
        "cli_line2": '<span class="muted">Step 1:</span> Transcribe audio to editable ABC in pure MLX',
        "abc_title": "Transcribed ABC (Live Output · Editable)",
        "abc_line1": '<span class="muted">% intro  K:D#m  (Q:1/4=85 · SheetSage2 MLX)</span>',
        "abc_line2": '<span class="flag">"Bmaj7"</span>z8|<span class="flag">"C#"</span>z16| a3c\'3g6f2a2|g3c\'3e8z2|',
        "kpis": [
            ("TRANSCRIPTION", "15.4 s", "Native MLX SheetSage2 + MERT2"),
            ("WHITE-BOX SCORE", "Editable ABC", "Edit notes / chords before render"),
            ("RUNTIME", "0 PyTorch", "100% local Apple Silicon"),
        ],
    },
    {
        "id": "beat2b",
        "accent": "#34d399",
        "accent_rgb": "52, 211, 153",
        "accent_soft": "#6ee7b7",
        "highlight_abc": False,
        "badge": "02 / 02  ·  AFTER · NATIVE MLX 8-STEP COVER",
        "step_tag": "SAME TRANSCRIBED MELODY → FULL-BAND ARRANGEMENT",
        "headline": "Same Transcribed Melody → Full-Band Lo-Fi Cover",
        "subtitle": "224.4 s full song rendered in <strong>201.9 s</strong> (incl. 15.4 s transcription &middot; Pure MLX)",
        "live_chip": "AFTER",
        "track_label": "audio_to_cover  /  Flute + Lo-Fi Drums + Warm Bass",
        "audio_meta": "48 kHz STEREO  ·  NAR 81.3 s  ·  VAE 8.3 s",
        "cli_title": "Cover + New MLX Upgrades",
        "cli_line1": '<span class="prompt">$</span> mlx-yue cover <span class="flag">--audio piano.mp3 --steps 8 --offline</span>',
        "cli_line2": '<span class="muted">+</span> <span class="flag">variations</span> (PR #8) · <span class="flag">--approximate-acoustics</span> (PR #6)',
        "abc_title": "Same ABC → New Instruments",
        "abc_line1": '<span class="muted">% intro  K:D#m  →  Flute + Lo-Fi Drums + Bass</span>',
        "abc_line2": '<span class="flag">"Bmaj7"</span>z8|<span class="flag">"C#"</span>z16| a3c\'3g6f2a2|g3c\'3e8z2|',
        "kpis": [
            ("SPEED (END-TO-END)", "0.90 RTF", "1.11× real-time · 224.4 s in 201.9 s"),
            ("PEAK MEMORY", "11.0 GiB", "10.5 GiB MLX peak · 16GB+ Mac"),
            ("FULL TOOLKIT", "Apache 2.0", "Compose · Cover · Transcribe · LoRA"),
        ],
    },
]


def _render_hud_pngs(tmp_dir: Path) -> list[Path]:
    from playwright.sync_api import sync_playwright

    paths = []
    with sync_playwright() as p:
        chrome_bin = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        launch_kwargs = {"executable_path": str(chrome_bin)} if chrome_bin.is_file() else {}
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
        for beat in BEATS:
            html_path = tmp_dir / f"hud_{beat['id']}.html"
            png_path = tmp_dir / f"hud_{beat['id']}.png"
            html_path.write_text(_html_template(beat), encoding="utf-8")
            page.goto(html_path.as_uri(), wait_until="load")
            page.wait_for_timeout(120)
            page.screenshot(path=str(png_path), omit_background=True)
            paths.append(png_path)
        browser.close()
    return paths


def _decode_to_wav(src: Path, work_dir: Path, name: str) -> np.ndarray:
    wav_path = work_dir / f"{name}_full.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src), "-ar", str(SR), "-ac", "2", str(wav_path),
        ],
        check=True,
    )
    x, sr = sf.read(str(wav_path), dtype="float32")
    assert sr == SR, f"Expected {SR} Hz, got {sr}"
    return x


def _find_first_audible(audio: np.ndarray, threshold_db: float = -45.0) -> int:
    thresh = 10.0 ** (threshold_db / 20.0)
    mono_abs = np.max(np.abs(audio), axis=1)
    idx = np.flatnonzero(mono_abs > thresh)
    return int(idx[0]) if len(idx) else 0


def _norm_rms(seg: np.ndarray, target_rms: float = 0.18) -> np.ndarray:
    rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
    if rms > 1e-6:
        seg = seg * (target_rms / rms)
    peak = float(np.max(np.abs(seg)))
    if peak > 0.92:
        seg = seg * (0.92 / peak)
    return seg


def _extract_segment(src: Path, start_sec: float | None, dur_sec: float, work_dir: Path, name: str, auto_trim: bool = False) -> tuple[np.ndarray, float]:
    if auto_trim:
        full = _decode_to_wav(src, work_dir, name)
        start_idx = _find_first_audible(full, threshold_db=-45.0)
        # Keep slight natural attack cushion (50ms) when available
        start_idx = max(0, start_idx - int(0.05 * SR))
        used_start = start_idx / SR
        target = int(round(dur_sec * SR))
        seg = full[start_idx : start_idx + target]
    else:
        assert start_sec is not None
        used_start = start_sec
        wav_path = work_dir / f"{name}.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{start_sec:.3f}", "-t", f"{dur_sec:.3f}",
                "-i", str(src), "-ar", str(SR), "-ac", "2", str(wav_path),
            ],
            check=True,
        )
        seg, sr = sf.read(str(wav_path), dtype="float32")
        assert sr == SR
        target = int(round(dur_sec * SR))
    if len(seg) < target:
        seg = np.pad(seg, ((0, target - len(seg)), (0, 0)))
    return _norm_rms(seg[:target].copy()), used_start


def _crossfade_concat(segments: list[np.ndarray], cf_samples: int) -> np.ndarray:
    total = sum(len(s) for s in segments) - cf_samples * (len(segments) - 1)
    out = np.zeros((total, 2), dtype=np.float32)
    cursor = 0
    for i, seg in enumerate(segments):
        if i == 0:
            out[: len(seg)] = seg
            cursor = len(seg)
        else:
            t = np.linspace(0.0, math.pi / 2.0, cf_samples, dtype=np.float32)[:, None]
            out[cursor - cf_samples : cursor] = (
                out[cursor - cf_samples : cursor] * np.cos(t) + seg[:cf_samples] * np.sin(t)
            )
            rem = len(seg) - cf_samples
            out[cursor : cursor + rem] = seg[cf_samples:]
            cursor += rem
    return out


def _mix_audio(beat1_src: Path, beat2a_src: Path, beat2b_src: Path, work_dir: Path) -> tuple[np.ndarray, Path]:
    cf = int(round(CROSSFADE_SEC * SR))
    seg1, s1_t = _extract_segment(beat1_src, BEAT1_START, BEAT1_DUR + CROSSFADE_SEC / 2, work_dir, "seg1")
    seg2a, s2a_t = _extract_segment(beat2a_src, None, BEAT2A_DUR + CROSSFADE_SEC, work_dir, "seg2a", auto_trim=True)
    seg2b, s2b_t = _extract_segment(beat2b_src, BEAT2B_START, BEAT2B_DUR + CROSSFADE_SEC / 2, work_dir, "seg2b")
    print(f"   Audio cuts: Beat1={s1_t:.2f}s ({BEAT1_DUR}s), Beat2A={s2a_t:.2f}s ({BEAT2A_DUR}s), Beat2B={s2b_t:.2f}s ({BEAT2B_DUR}s)")

    mix = _crossfade_concat([seg1, seg2a, seg2b], cf)
    expected = int(round(TOTAL_SEC * SR))
    if len(mix) < expected:
        mix = np.pad(mix, ((0, expected - len(mix)), (0, 0)))
    mix = mix[:expected]

    # Punchy 40ms fade-in at t=0.0s (instant metal hook!) and clean 250ms fade-out at end
    fi = int(0.04 * SR)
    fo = int(0.25 * SR)
    mix[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    mix[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    raw_wav = work_dir / "mix_raw.wav"
    norm_wav = work_dir / "mix_norm.wav"
    sf.write(str(raw_wav), mix, SR, subtype="PCM_24")
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(raw_wav),
            "-af", "loudnorm=I=-14:TP=-1.2:LRA=9",
            "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s24le",
            str(norm_wav),
        ],
        check=True,
    )
    norm_x, _ = sf.read(str(norm_wav), dtype="float32")
    return norm_x, norm_wav


def _compute_spectrum_frames(audio: np.ndarray, n_frames: int, n_bars: int = 64) -> np.ndarray:
    mono = audio.mean(axis=1)
    fft_size = 2048
    hop = len(mono) / n_frames
    window = np.hanning(fft_size).astype(np.float32)
    freqs = np.fft.rfftfreq(fft_size, 1.0 / SR)
    edges = np.geomspace(45.0, 11000.0, n_bars + 1)
    bin_groups = []
    for b in range(n_bars):
        idx = np.where((freqs >= edges[b]) & (freqs < edges[b + 1]))[0]
        if len(idx) == 0:
            idx = np.array([int(np.argmin(np.abs(freqs - edges[b])))])
        bin_groups.append(idx)

    raw = np.zeros((n_frames, n_bars), dtype=np.float32)
    for f in range(n_frames):
        center = int(round(f * hop))
        start = max(0, center - fft_size // 2)
        chunk = mono[start : start + fft_size]
        if len(chunk) < fft_size:
            chunk = np.pad(chunk, (0, fft_size - len(chunk)))
        spec = np.abs(np.fft.rfft(chunk * window))
        for b, idx in enumerate(bin_groups):
            tilt = 1.0 + 1.15 * (b / max(1, n_bars - 1))
            raw[f, b] = float(np.mean(spec[idx])) * tilt

    comp = np.log1p(raw * 1.45)
    scale = float(np.percentile(comp, 98.5)) or 1.0
    comp = np.clip(comp / scale, 0.0, 1.0)

    smooth = np.zeros_like(comp)
    smooth[0] = comp[0]
    for f in range(1, n_frames):
        rise = comp[f] > smooth[f - 1]
        smooth[f] = np.where(
            rise,
            0.68 * comp[f] + 0.32 * smooth[f - 1],
            0.22 * comp[f] + 0.78 * smooth[f - 1],
        )
    return smooth


def _load_backdrop(bg_path: Path) -> Image.Image:
    if bg_path.is_file():
        bg = Image.open(bg_path).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    else:
        arr = np.zeros((H, W, 3), dtype=np.uint8)
        arr[:, :] = (9, 13, 20)
        bg = Image.fromarray(arr, mode="RGB")
    shade = Image.new("RGBA", (W, H), (5, 8, 14, 72))
    return Image.alpha_composite(bg.convert("RGBA"), shade).convert("RGB")


def _mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/SFNSMono.ttf"):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def build(
    bg_path: Path,
    beat1_src: Path,
    beat2a_src: Path,
    beat2b_src: Path,
    out_mp4: Path,
    poster_jpg: Path,
    x_copy: Path | None,
) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    poster_jpg.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(TOTAL_SEC * FPS))

    with tempfile.TemporaryDirectory(prefix="mlx_yue_sig_") as td:
        work = Path(td)
        print("1/4 Mixing & loudness-normalizing 15.8s real MLX signature audio...")
        audio, norm_wav = _mix_audio(beat1_src, beat2a_src, beat2b_src, work)
        print("2/4 Computing 30fps FFT spectrum envelopes...")
        spectrum = _compute_spectrum_frames(audio, n_frames, n_bars=64)
        print("3/4 Rendering 3 Dark-Bento Glass HUD overlays via Playwright...")
        hud_paths = _render_hud_pngs(work)

        backdrop = _load_backdrop(bg_path).convert("RGBA")
        bases = [Image.alpha_composite(backdrop, Image.open(p).convert("RGBA")) for p in hud_paths]
        base1, base2a, base2b = bases

        clock_font = _mono_font(12)
        print("4/4 Encoding 1280x720 H.264/AAC MP4 via ffmpeg...")
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
            "-i", "-",
            "-i", str(norm_wav),
            "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "256k", "-ar", str(SR),
            "-t", f"{TOTAL_SEC:.2f}",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        bar_x0 = STAGE_X0 + 36
        bar_x1 = STAGE_X1 - 36
        bar_span = bar_x1 - bar_x0
        n_bars = spectrum.shape[1]
        slot = bar_span / n_bars
        bar_w = max(4, int(round(slot * 0.62)))
        cy = STAGE_Y0 + 110
        max_half_h = 48

        amber_rgb = np.array([245, 158, 11], dtype=np.float32)
        amber_hi = np.array([254, 215, 102], dtype=np.float32)
        cyan_rgb = np.array([56, 189, 248], dtype=np.float32)
        cyan_hi = np.array([165, 227, 255], dtype=np.float32)
        mint_rgb = np.array([52, 211, 153], dtype=np.float32)
        mint_hi = np.array([140, 250, 210], dtype=np.float32)

        dip_half = 0.12
        for f in range(n_frames):
            t_sec = f / FPS
            # Clean dip-through-backdrop transitions at 7.8s and 10.3s (zero overlapping text)
            if t_sec < T_2A - dip_half:
                frame = base1.copy()
                c_base, c_hi = amber_rgb, amber_hi
                seg_prog = t_sec / BEAT1_DUR
            elif t_sec < T_2A:
                a = 1.0 - (t_sec - (T_2A - dip_half)) / dip_half
                frame = Image.blend(backdrop, base1, max(0.0, min(1.0, a)))
                c_base, c_hi = amber_rgb, amber_hi
                seg_prog = t_sec / BEAT1_DUR
            elif t_sec < T_2A + dip_half:
                a = (t_sec - T_2A) / dip_half
                frame = Image.blend(backdrop, base2a, max(0.0, min(1.0, a)))
                c_base, c_hi = cyan_rgb, cyan_hi
                seg_prog = (t_sec - T_2A) / (BEAT2A_DUR + BEAT2B_DUR)
            elif t_sec < T_2B - dip_half:
                frame = base2a.copy()
                c_base, c_hi = cyan_rgb, cyan_hi
                seg_prog = (t_sec - T_2A) / (BEAT2A_DUR + BEAT2B_DUR)
            elif t_sec < T_2B:
                a = 1.0 - (t_sec - (T_2B - dip_half)) / dip_half
                frame = Image.blend(backdrop, base2a, max(0.0, min(1.0, a)))
                c_base, c_hi = cyan_rgb, cyan_hi
                seg_prog = (t_sec - T_2A) / (BEAT2A_DUR + BEAT2B_DUR)
            elif t_sec < T_2B + dip_half:
                a = (t_sec - T_2B) / dip_half
                frame = Image.blend(backdrop, base2b, max(0.0, min(1.0, a)))
                c_base, c_hi = mint_rgb, mint_hi
                seg_prog = (t_sec - T_2A) / (BEAT2A_DUR + BEAT2B_DUR)
            else:
                frame = base2b.copy()
                c_base, c_hi = mint_rgb, mint_hi
                seg_prog = (t_sec - T_2A) / (BEAT2A_DUR + BEAT2B_DUR)

            seg_prog = max(0.0, min(1.0, seg_prog))
            draw = ImageDraw.Draw(frame, "RGBA")
            accent_tuple = tuple(int(v) for v in c_base)
            play_x = int(round(bar_x0 + seg_prog * bar_span))

            draw.line((bar_x0, cy, bar_x1, cy), fill=(148, 163, 184, 52), width=1)
            vals = spectrum[f]
            for b in range(n_bars):
                bx = int(round(bar_x0 + b * slot + (slot - bar_w) / 2))
                v = float(vals[b])
                bh = max(3, int(round(4 + v * (max_half_h - 4))))
                active = (bx + bar_w / 2) <= play_x
                if active:
                    col_rgb = c_base * (1.0 - 0.55 * v) + c_hi * (0.55 * v)
                    fill = (int(col_rgb[0]), int(col_rgb[1]), int(col_rgb[2]), 242)
                    if v > 0.35:
                        glow_a = int(42 * (v - 0.35) / 0.65)
                        draw.rounded_rectangle(
                            (bx - 2, cy - bh - 2, bx + bar_w + 2, cy + bh + 2),
                            radius=4,
                            fill=(accent_tuple[0], accent_tuple[1], accent_tuple[2], glow_a),
                        )
                else:
                    fill = (100, 116, 139, 108)
                draw.rounded_rectangle((bx, cy - bh, bx + bar_w, cy + bh), radius=2, fill=fill)

            # Glowing playhead cursor
            draw.line((play_x, STAGE_Y0 + 54, play_x, STAGE_Y1 - 14), fill=(accent_tuple[0], accent_tuple[1], accent_tuple[2], 70), width=7)
            draw.line((play_x, STAGE_Y0 + 54, play_x, STAGE_Y1 - 14), fill=(248, 250, 252, 235), width=2)
            draw.ellipse((play_x - 4, STAGE_Y0 + 50, play_x + 4, STAGE_Y0 + 58), fill=(248, 250, 252, 255))

            # Single unified 2-segment progress rail (Beat 1 | Beat 2A+2B)
            rail_y0, rail_y1 = 74, 78
            rail_gap = 10
            rail_w = int(round((W - 136 - rail_gap) / 2))
            s1_x0, s2_x0 = 68, 68 + rail_w + rail_gap
            draw.rounded_rectangle((s1_x0, rail_y0, s1_x0 + rail_w, rail_y1), radius=2, fill=(148, 163, 184, 58))
            draw.rounded_rectangle((s2_x0, rail_y0, s2_x0 + rail_w, rail_y1), radius=2, fill=(148, 163, 184, 58))
            if t_sec < T_2A:
                rfill = max(4, int(round(rail_w * (t_sec / BEAT1_DUR))))
                draw.rounded_rectangle((s1_x0, rail_y0, s1_x0 + rfill, rail_y1), radius=2, fill=(245, 158, 11, 255))
            else:
                draw.rounded_rectangle((s1_x0, rail_y0, s1_x0 + rail_w, rail_y1), radius=2, fill=(245, 158, 11, 128))
                rfill = max(4, int(round(rail_w * ((t_sec - T_2A) / (BEAT2A_DUR + BEAT2B_DUR)))))
                rcol = (56, 189, 248, 255) if t_sec < T_2B else (52, 211, 153, 255)
                draw.rounded_rectangle((s2_x0, rail_y0, s2_x0 + rfill, rail_y1), radius=2, fill=rcol)

            ts = f"{t_sec:04.1f}s / {TOTAL_SEC:.1f}s"
            draw.text((W - 68, H - 20), ts, fill=(accent_tuple[0], accent_tuple[1], accent_tuple[2], 240), font=clock_font, anchor="rm")

            rgb = frame.convert("RGB")
            if f == int(2.0 * FPS):
                rgb.save(poster_jpg, quality=92, optimize=True)
            proc.stdin.write(rgb.tobytes())

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {ret}")

    if x_copy is not None:
        x_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_mp4, x_copy)
        print("X COPY :", x_copy)
    print("VIDEO  :", out_mp4)
    print("POSTER :", poster_jpg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backdrop", type=Path, default=DEFAULT_BG)
    ap.add_argument("--beat1-audio", type=Path, default=DEFAULT_BEAT1_AUDIO)
    ap.add_argument("--beat2a-audio", type=Path, default=DEFAULT_BEAT2A_AUDIO)
    ap.add_argument("--beat2b-audio", type=Path, default=DEFAULT_BEAT2B_AUDIO)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT_MP4)
    ap.add_argument("--poster", type=Path, default=DEFAULT_POSTER)
    ap.add_argument("--x-copy", type=Path, default=None, help="Optional extra output copy path")
    args = ap.parse_args()
    build(args.backdrop, args.beat1_audio, args.beat2a_audio, args.beat2b_audio, args.output, args.poster, args.x_copy)


if __name__ == "__main__":
    main()
