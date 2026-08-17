"""Local GPT-SoVITS worker used by the Voice Foundry web app.

The worker keeps one TTS pipeline in GPU memory and serializes inference.  Voice
assets are normalized to short mono WAV references so uploads from phones and
videos behave consistently.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import threading
import traceback
import uuid
import wave
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

ENGINE_BOOT = Path(__file__).resolve().parent / "engines" / "GPT-SoVITS"
sys.path.insert(0, str(ENGINE_BOOT))
sys.path.insert(0, str(ENGINE_BOOT / "GPT_SoVITS"))
sys.path.insert(0, str(ENGINE_BOOT / "GPT_SoVITS" / "eres2net"))

import av
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config, resample as tts_resample
from rapidfuzz.distance import Levenshtein
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engines" / "GPT-SoVITS"
VOICE_ROOT = ROOT / "voice_assets"
VALIDATION_ROOT = ROOT / ".data" / "validation"
ASR_MODEL_DIR = ENGINE / "tools" / "asr" / "models" / "SenseVoiceSmall"
FFMPEG_DIR = ROOT / ".tools" / "ffmpeg"
VOICE_ROOT.mkdir(parents=True, exist_ok=True)
VALIDATION_ROOT.mkdir(parents=True, exist_ok=True)
if FFMPEG_DIR.exists():
    os.environ["PATH"] = f"{FFMPEG_DIR}{os.pathsep}{os.environ.get('PATH', '')}"
PORT = int(os.environ.get("GPT_WORKER_PORT", "4182"))
MODEL_VERSION = os.environ.get("GPT_MODEL_VERSION", "v2ProPlus")
DEFAULT_VITS_WEIGHTS = (
    ENGINE
    / "GPT_SoVITS"
    / "pretrained_models"
    / "v2Pro"
    / f"s2G{MODEL_VERSION}.pth"
).resolve()

app = FastAPI(title="Voice Foundry GPT worker")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
pipeline: TTS | None = None
load_error: str | None = None
active_vits_weights_path: Path | None = None
asr_model: Any | None = None
state_lock = threading.Lock()
inference_lock = threading.Lock()
asr_lock = threading.Lock()
asr_inference_lock = threading.Lock()
reference_profile_cache: dict[tuple[Any, ...], tuple[list[str], list[dict[str, Any]]]] = {}


def _decode_audio(data: bytes) -> tuple[np.ndarray, int]:
    """Decode common upload formats to mono 32 kHz PCM16."""
    container = av.open(io.BytesIO(data))
    stream = next((s for s in container.streams if s.type == "audio"), None)
    if stream is None:
        raise ValueError("没有检测到音轨")
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=32000)
    chunks: list[np.ndarray] = []
    for frame in container.decode(stream):
        converted = resampler.resample(frame)
        if converted is None:
            continue
        if not isinstance(converted, list):
            converted = [converted]
        for item in converted:
            chunks.append(item.to_ndarray().reshape(-1).astype(np.int16, copy=False))
    try:
        flushed = resampler.resample(None)
        if flushed and not isinstance(flushed, list):
            flushed = [flushed]
        for item in flushed or []:
            chunks.append(item.to_ndarray().reshape(-1).astype(np.int16, copy=False))
    except Exception:
        pass
    if not chunks:
        raise ValueError("音频没有可用采样")
    return np.concatenate(chunks), 32000


def _segment_metrics(segment: np.ndarray, sr: int) -> dict[str, float]:
    rms = float(np.sqrt(np.mean(np.square(segment)))) if segment.size else 0.0
    silence = 1.0
    segment_abs = np.abs(segment)
    clipping = float(np.mean(segment_abs >= 0.995)) if segment.size else 0.0
    frame = max(1, int(sr * 0.1))
    frame_rms = np.array([
        float(np.sqrt(np.mean(np.square(segment[offset : min(len(segment), offset + frame)]))))
        for offset in range(0, len(segment), frame)
    ])
    active_threshold = max(0.008, float(np.percentile(frame_rms, 25)) * 0.62) if frame_rms.size else 0.008
    active_ratio = float(np.mean(frame_rms >= active_threshold)) if frame_rms.size else 0.0
    silence = 1.0 - active_ratio
    return {
        "rms": rms,
        "rmsDb": 20 * np.log10(max(rms, 1e-6)),
        "silence": silence,
        "clipping": clipping,
        "activeRatio": active_ratio,
    }


def _normalize_segment(segment: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(segment))) if segment.size else 0.0
    if peak > 1e-4:
        segment = segment * min(4.0, 0.88 / peak)
    return (np.clip(segment, -1, 1) * 32767).astype(np.int16)


def _reference_candidates(samples: np.ndarray, sr: int, limit: int = 6) -> tuple[list[dict[str, Any]], float]:
    """Return spaced, speech-shaped candidate windows instead of only the loudest window."""
    original = samples.astype(np.float32) / 32768.0
    duration = len(original) / sr
    if not original.size:
        return [], duration

    frame = max(1, int(sr * 0.1))
    count = max(1, len(original) // frame)
    rms = np.array([
        float(np.sqrt(np.mean(np.square(original[i * frame : min(len(original), (i + 1) * frame)]))))
        for i in range(count)
    ])
    threshold = max(0.008, float(np.percentile(rms, 30)) * 0.62)
    active = rms >= threshold
    # Six seconds is long enough to carry timbre and prosody while keeping the
    # automatically recognized prompt tightly aligned with the reference.
    window_len = min(len(original), int(sr * 6))
    if window_len <= 0:
        return [], duration

    starts = {0}
    quiet_frames = max(2, int(0.25 / 0.1))
    for index in range(1, len(active)):
        quiet_before = not np.any(active[max(0, index - quiet_frames) : index])
        if active[index] and quiet_before:
            starts.add(max(0, index * frame - int(sr * 0.12)))
    grid_step = max(1, int(sr * 1.5))
    starts.update(range(0, max(1, len(original) - window_len + 1), grid_step))
    starts.add(max(0, len(original) - window_len))

    ranked: list[dict[str, Any]] = []
    for start in sorted(starts):
        end = min(len(original), start + window_len)
        segment = original[start:end]
        if len(segment) < min(len(original), int(sr * 3)):
            continue
        metrics = _segment_metrics(segment, sr)
        score = (
            metrics["rms"]
            * (0.45 + metrics["activeRatio"])
            * (1.0 - min(0.82, metrics["silence"]))
            * (1.0 - min(0.95, metrics["clipping"] * 20.0))
        )
        ranked.append({
            "samples": segment,
            "start": start / sr,
            "duration": len(segment) / sr,
            "score": float(score),
            **metrics,
        })

    selected: list[dict[str, Any]] = []
    for candidate in sorted(ranked, key=lambda item: item["score"], reverse=True):
        if all(abs(candidate["start"] - item["start"]) >= 4.5 for item in selected):
            selected.append(candidate)
        if len(selected) >= limit:
            break
    return selected, duration


def _load_asr_model() -> Any:
    global asr_model
    with asr_lock:
        if asr_model is not None:
            return asr_model
        if not (ASR_MODEL_DIR / "model.pt").exists():
            raise FileNotFoundError("本地中文识别模型未安装")

        import sentencepiece as spm
        from funasr.tokenizer.sentencepiece_tokenizer import SentencepiecesTokenizer

        def build_sentencepiece(tokenizer: Any) -> None:
            if tokenizer.sp is None:
                tokenizer.sp = spm.SentencePieceProcessor()
                tokenizer.sp.LoadFromSerializedProto(Path(tokenizer.bpemodel).read_bytes())

        # SentencePiece on Windows cannot open Chinese paths directly; loading bytes is equivalent.
        SentencepiecesTokenizer._build_sentence_piece_processor = build_sentencepiece
        from funasr import AutoModel

        asr_model = AutoModel(model=str(ASR_MODEL_DIR), device="cpu", disable_update=True)
        return asr_model


def _clean_transcript(value: str) -> tuple[str, str]:
    tags = re.findall(r"<\|([^|]+)\|>", value or "")
    text = re.sub(r"<\|[^|]+\|>", "", value or "")
    text = re.sub(r"\s+", "", text).strip("，。！？,.!? ")
    content_type = next((tag for tag in tags if tag in {"Speech", "Music", "Noise"}), "")
    return text, content_type


def _transcribe_reference(path: Path) -> tuple[str, str]:
    model = _load_asr_model()
    with asr_inference_lock:
        result = model.generate(
            input=str(path),
            cache={},
            language="zh",
            use_itn=True,
            batch_size_s=60,
        )
    raw = str(result[0].get("text") or "") if result else ""
    return _clean_transcript(raw)


def _public_voice(metadata: dict[str, Any]) -> dict[str, Any]:
    result = dict(metadata)
    configured = str(result.get("vitsWeightsPath") or "").strip()
    fine_tuned = False
    if configured:
        candidate = Path(configured)
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(ROOT.resolve())
            fine_tuned = resolved.is_file() and resolved.suffix.lower() == ".pth"
        except (OSError, ValueError):
            fine_tuned = False
    result["fineTuned"] = fine_tuned
    result["referencePath"] = None
    result.pop("sourcePath", None)
    result.pop("auxReferencePaths", None)
    result.pop("vitsWeightsPath", None)
    return result


def _normalize_generated_audio(audio: Any) -> np.ndarray:
    """Convert model PCM to float without changing candidate loudness."""
    source = np.asarray(audio)
    if not source.size:
        return np.zeros(0, dtype=np.float32)
    if np.issubdtype(source.dtype, np.integer):
        info = np.iinfo(source.dtype)
        scale = float(max(abs(info.min), info.max))
        result = source.astype(np.float32) / scale
    else:
        result = source.astype(np.float32)
        # GPT-SoVITS normally returns int16. Handle float containers carrying
        # PCM16 values without peak-normalizing quiet or clipped candidates.
        if float(np.max(np.abs(result))) > 1.5:
            result = result / 32768.0
    return np.clip(np.nan_to_num(result), -1.0, 1.0)


def _speaker_embedding(audio: np.ndarray, sample_rate: int) -> torch.Tensor | None:
    if pipeline is None or not getattr(pipeline, "is_v2pro", False):
        return None
    device = pipeline.configs.device
    with torch.no_grad():
        output_tensor = torch.from_numpy(audio).reshape(1, -1).to(device).float()
        if sample_rate != 16000:
            output_tensor = tts_resample(output_tensor, sample_rate, 16000, device)
        if pipeline.configs.is_half:
            output_tensor = output_tensor.half()
        embedding = pipeline.sv_model.compute_embedding3(output_tensor).squeeze(0).float()
        return F.normalize(embedding, dim=0)


def _reference_speaker_embedding() -> torch.Tensor | None:
    if pipeline is None or not getattr(pipeline, "is_v2pro", False):
        return None
    refer_spec = pipeline.prompt_cache.get("refer_spec") or []
    if not refer_spec:
        return None
    with torch.no_grad():
        reference_embeddings = [
            F.normalize(pipeline.sv_model.compute_embedding3(audio_tensor).squeeze(0).float(), dim=0)
            for _, audio_tensor in refer_spec
            if audio_tensor is not None
        ]
        if not reference_embeddings:
            return None
        if len(reference_embeddings) > 1:
            stacked = torch.stack(reference_embeddings)
            similarities = stacked @ stacked.T
            medoid_index = int(torch.argmax(similarities.mean(dim=1)).item())
            medoid = stacked[medoid_index]
            keep = similarities[medoid_index] >= 0.82
            stacked = stacked[keep]
        else:
            stacked = torch.stack(reference_embeddings)
        return F.normalize(stacked.mean(dim=0), dim=0)


def _filter_aux_reference_paths(reference: Path, aux_paths: list[str]) -> tuple[list[str], list[dict[str, Any]]]:
    """Keep only auxiliary clips that match the primary speaker embedding."""
    if pipeline is None or not getattr(pipeline, "is_v2pro", False) or not aux_paths:
        return aux_paths, []
    key = (
        str(reference),
        reference.stat().st_mtime_ns,
        tuple((str(path), Path(path).stat().st_mtime_ns) for path in aux_paths),
    )
    cached = reference_profile_cache.get(key)
    if cached is not None:
        return cached

    pipeline.set_ref_audio(str(reference))
    _, main_audio = pipeline.prompt_cache["refer_spec"][0]
    if main_audio is None:
        return [], []
    with torch.no_grad():
        main_embedding = F.normalize(
            pipeline.sv_model.compute_embedding3(main_audio).squeeze(0).float(),
            dim=0,
        )
    main_raw_audio = pipeline.prompt_cache.get("raw_audio")
    main_raw_sr = pipeline.prompt_cache.get("raw_sr")
    kept: list[str] = []
    profile: list[dict[str, Any]] = []
    try:
        for path in aux_paths:
            spec, audio_tensor = pipeline._get_ref_spec(path)
            if audio_tensor is None:
                similarity = 0.0
            else:
                with torch.no_grad():
                    embedding = F.normalize(
                        pipeline.sv_model.compute_embedding3(audio_tensor).squeeze(0).float(),
                        dim=0,
                    )
                    similarity = float(F.cosine_similarity(main_embedding, embedding, dim=0).item())
            used = similarity >= 0.85
            if used:
                kept.append(path)
            profile.append({
                "name": Path(path).name,
                "similarityScore": int(np.clip(round(similarity * 100), 0, 100)),
                "used": used,
            })
            del spec
    finally:
        pipeline.prompt_cache["raw_audio"] = main_raw_audio
        pipeline.prompt_cache["raw_sr"] = main_raw_sr
    reference_profile_cache[key] = (kept, profile)
    return kept, profile


def _speaker_similarity(
    audio: np.ndarray,
    sample_rate: int,
    output_embedding: torch.Tensor | None = None,
) -> float:
    output_embedding = output_embedding if output_embedding is not None else _speaker_embedding(audio, sample_rate)
    reference_embedding = _reference_speaker_embedding()
    if output_embedding is None or reference_embedding is None:
        return 0.0
    return float(F.cosine_similarity(reference_embedding, output_embedding, dim=0).item())


def _score_generated_audio(audio: np.ndarray, sample_rate: int, text: str) -> dict[str, Any]:
    duration = len(audio) / sample_rate if sample_rate and audio.size else 0.0
    frame_length = max(1, int(sample_rate * 0.02))
    hop_length = max(1, int(sample_rate * 0.01))
    frame_rms = np.array([
        float(np.sqrt(np.mean(np.square(audio[offset : min(len(audio), offset + frame_length)]))))
        for offset in range(0, max(1, len(audio) - frame_length + 1), hop_length)
    ]) if audio.size else np.zeros(0, dtype=np.float32)
    activity_threshold = max(0.004, float(np.percentile(frame_rms, 90)) * 0.04) if frame_rms.size else 0.004
    active_frames = frame_rms >= activity_threshold
    rms = float(np.sqrt(np.mean(np.square(frame_rms[active_frames])))) if np.any(active_frames) else 0.0
    silence = float(1.0 - np.mean(active_frames)) if active_frames.size else 1.0
    clipping = float(np.mean(np.abs(audio) >= 0.995)) if audio.size else 0.0
    speaker_embedding = _speaker_embedding(audio, sample_rate) if audio.size else None
    similarity = _speaker_similarity(audio, sample_rate, speaker_embedding) if audio.size else 0.0
    text_chars = len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text))
    minimum_duration = max(0.45, min(18.0, text_chars * 0.085))
    maximum_duration = max(4.0, text_chars * 0.75 + 4.0)
    # This ERes2Net score is a screening signal, not a human likeness percent.
    # Short clips are noisier, so use the calibrated thresholds from local A/Bs.
    minimum_similarity = 0.78 if text_chars < 16 else 0.80
    duration_ok = minimum_duration <= duration <= maximum_duration
    passed = (
        similarity >= minimum_similarity
        and duration_ok
        and rms >= 0.012
        and silence <= 0.62
        and clipping <= 0.01
    )
    score = (
        similarity * 100
        + (5 if duration_ok else -12)
        - silence * 10
        - clipping * 80
        + min(4.0, rms * 30)
    )
    return {
        "similarity": round(similarity, 4),
        "similarityScore": int(np.clip(round(similarity * 100), 0, 100)),
        "duration": round(duration, 3),
        "rms": round(rms, 4),
        "silencePercent": round(silence * 100, 1),
        "clippingPercent": round(clipping * 100, 2),
        "minimumSimilarity": minimum_similarity,
        "durationOk": duration_ok,
        "passed": passed,
        "score": round(score, 3),
        "_speakerEmbedding": speaker_embedding,
    }


def _content_units(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text))


def _split_stable_chunks(text: str, target_units: int = 26, max_units: int = 42) -> list[str]:
    """Split at semantic sentence boundaries, not every visual line or comma."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    normalized = re.sub(r"[\t ]+", "", normalized)
    if not normalized:
        return []

    paragraph_marker = "\u241e"
    normalized = re.sub(r"\n\s*\n+", paragraph_marker, normalized)
    normalized = normalized.replace("\n", "")
    strong_punctuation = set("。！？!?；;")
    weak_punctuation = set("，,、：:—")
    sentences: list[tuple[str, int]] = []
    buffer = ""
    paragraph = 0
    for char in normalized:
        if char == paragraph_marker:
            if buffer:
                if buffer[-1] not in strong_punctuation:
                    buffer += "。"
                sentences.append((buffer, paragraph))
            buffer = ""
            paragraph += 1
            continue
        buffer += char
        if char in strong_punctuation:
            sentences.append((buffer, paragraph))
            buffer = ""
    if buffer:
        if buffer[-1] not in strong_punctuation:
            buffer += "。"
        sentences.append((buffer, paragraph))

    split_sentences: list[tuple[str, int]] = []
    minimum_units = 12
    for sentence, paragraph_id in sentences:
        remaining = sentence.strip()
        while _content_units(remaining) > max_units:
            candidates: list[tuple[int, int]] = []
            for index, char in enumerate(remaining):
                if char not in weak_punctuation:
                    continue
                count = _content_units(remaining[: index + 1])
                if minimum_units <= count <= max_units:
                    candidates.append((abs(count - target_units), index + 1))
            if candidates:
                split_at = min(candidates)[1]
            else:
                count = 0
                split_at = 0
                for index, char in enumerate(remaining):
                    if re.match(r"[\u4e00-\u9fffA-Za-z0-9]", char):
                        count += 1
                    split_at = index + 1
                    if count >= max_units:
                        break
            piece = remaining[:split_at].strip().rstrip("，,、：:—") + "。"
            if _content_units(piece):
                split_sentences.append((piece, paragraph_id))
            remaining = remaining[split_at:].lstrip("，,、：:—")
        if _content_units(remaining):
            split_sentences.append((remaining, paragraph_id))

    # Merge only adjacent very short sentences. This keeps a natural line such
    # as "等水沸……" independent while joining paired aphorisms.
    merged: list[tuple[str, int]] = []
    for sentence, paragraph_id in split_sentences:
        if (
            merged
            and merged[-1][1] == paragraph_id
            and _content_units(merged[-1][0]) < 12
            and _content_units(sentence) < 12
            and _content_units(merged[-1][0] + sentence) <= max_units
        ):
            merged[-1] = (merged[-1][0] + sentence, paragraph_id)
        else:
            merged.append((sentence, paragraph_id))
    return [sentence for sentence, _ in merged if _content_units(sentence)]


def _sampling_parameters(style: float) -> tuple[float, float, int]:
    identity_style = float(np.clip(style, 0.08, 0.75))
    # Very narrow sampling makes every sentence settle into the same flat
    # cadence. This middle range keeps the speaker stable without collapsing
    # natural Mandarin phrasing.
    temperature = float(np.clip(0.68 + identity_style * 0.12, 0.68, 0.78))
    top_p = float(np.clip(0.80 + identity_style * 0.10, 0.80, 0.89))
    top_k = int(np.clip(round(10 + identity_style * 6), 10, 14))
    return temperature, top_p, top_k


def _natural_model_speed(user_speed: float, planned_speed: float = 1.0) -> float:
    """Keep VITS latent interpolation close to its artifact-free native rate."""
    return float(np.clip(user_speed + (planned_speed - 1.0) * 0.25, 0.80, 1.06))


def _build_reading_chunks(
    text: str,
    reading_plan: dict[str, Any] | None,
    user_speed: float,
    user_style: float,
    fallback_emotion: str,
) -> list[dict[str, Any]]:
    if not reading_plan or not isinstance(reading_plan.get("segments"), list):
        emotion_speed = {"温柔": 0.99, "开心": 1.02, "悲伤": 0.98, "讲故事": 0.99, "哄睡": 0.97}.get(fallback_emotion, 1.0)
        speed_factor = _natural_model_speed(user_speed, emotion_speed)
        return [
            {
                "text": chunk,
                "emotion": fallback_emotion,
                "speedFactor": speed_factor,
                "style": float(np.clip(user_style, 0.08, 0.75)),
                "pauseAfterSeconds": None,
                "direction": "",
                "forceBoundary": False,
            }
            for chunk in _split_stable_chunks(text)
        ]

    planned_segments = reading_plan["segments"]
    compact = lambda value: re.sub(r"\s+", "", value)
    if compact("".join(str(item.get("text") or "") for item in planned_segments)) != compact(text):
        raise ValueError("AI 朗读计划与原文不一致")

    groups: list[list[dict[str, Any]]] = []
    current_group: list[dict[str, Any]] = []
    current_units = 0
    for segment in planned_segments:
        segment_units = max(1, _content_units(str(segment.get("text") or "")))
        preserve_boundary = bool(current_group) and (
            segment.get("forceBoundary") is True
            or current_group[-1].get("forceBoundary") is True
            or str(current_group[-1].get("emotion") or "自然")
            != str(segment.get("emotion") or "自然")
        )
        if current_group and (
            preserve_boundary
            or current_units >= 24
            or current_units + segment_units > 42
        ):
            groups.append(current_group)
            current_group = []
            current_units = 0
        current_group.append(segment)
        current_units += segment_units
    if current_group:
        trailing_units = sum(_content_units(str(item.get("text") or "")) for item in current_group)
        if groups and trailing_units < 14:
            previous_units = sum(_content_units(str(item.get("text") or "")) for item in groups[-1])
            preserves_boundary = (
                any(item.get("forceBoundary") is True for item in groups[-1])
                or any(item.get("forceBoundary") is True for item in current_group)
                or str(groups[-1][-1].get("emotion") or "自然")
                != str(current_group[0].get("emotion") or "自然")
            )
            if not preserves_boundary and previous_units + trailing_units <= 42:
                groups[-1].extend(current_group)
            else:
                groups.append(current_group)
        else:
            groups.append(current_group)

    result: list[dict[str, Any]] = []
    for group in groups:
        segment_text = "".join(str(item.get("text") or "") for item in group)
        units = [max(1, _content_units(str(item.get("text") or ""))) for item in group]
        total_units = sum(units)
        emotion_weights: dict[str, int] = {}
        for item, units_count in zip(group, units):
            item_emotion = str(item.get("emotion") or "自然")
            emotion_weights[item_emotion] = emotion_weights.get(item_emotion, 0) + units_count
        emotion = max(emotion_weights, key=emotion_weights.get)
        plan_speed = float(np.clip(sum(
            float(item.get("speed") or 1.0) * units_count
            for item, units_count in zip(group, units)
        ) / total_units, 0.78, 1.18))
        plan_style = float(np.clip(sum(
            float(item.get("style") or 0.3) * units_count
            for item, units_count in zip(group, units)
        ) / total_units, 0.10, 0.72))
        emotion_speed_offset, emotion_style = {
            "温柔": (-0.005, -0.01),
            "开心": (0.015, 0.06),
            "悲伤": (-0.010, 0.02),
            "讲故事": (-0.005, 0.04),
            "哄睡": (-0.020, -0.04),
        }.get(emotion, (0.0, 0.0))
        plan_style = float(np.clip(plan_style + emotion_style, 0.10, 0.72))
        last_segment = group[-1]
        force_boundary = any(item.get("forceBoundary") is True for item in group)
        direction = "；".join(
            str(item.get("direction") or "") for item in group if item.get("direction")
        )[:40]
        # DeepSeek already supplies exact semantic boundaries. Keep short planned
        # text verbatim so a trailing comma is not rewritten as "，。".
        parts = [segment_text.strip()] if _content_units(segment_text) <= 42 else _split_stable_chunks(segment_text)
        if not parts:
            continue
        speed_factor = float(np.clip(
            _natural_model_speed(user_speed, plan_speed) + emotion_speed_offset,
            0.80,
            1.06,
        ))
        adjusted_style = float(np.clip(plan_style + (user_style - 0.35) * 0.15, 0.12, 0.65))
        pause_seconds = float(np.clip(float(last_segment.get("pauseAfterMs") or 260) / 1000.0, 0.08, 0.65))
        for index, part in enumerate(parts):
            result.append({
                "text": part,
                "emotion": emotion,
                "speedFactor": speed_factor,
                "style": adjusted_style,
                "pauseAfterSeconds": pause_seconds if index == len(parts) - 1 else None,
                "direction": direction,
                "forceBoundary": force_boundary,
            })
    return result


def _trim_generated_silence(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if not audio.size:
        return audio
    frame_length = max(1, int(sample_rate * 0.02))
    hop_length = max(1, int(sample_rate * 0.01))
    starts = np.arange(0, max(1, len(audio) - frame_length + 1), hop_length)
    frame_rms = np.array([
        float(np.sqrt(np.mean(np.square(audio[start : min(len(audio), start + frame_length)]))))
        for start in starts
    ])
    threshold = max(0.004, float(np.percentile(frame_rms, 90)) * 0.04) if frame_rms.size else 0.004
    active = np.flatnonzero(frame_rms >= threshold)
    if not active.size:
        return audio
    start = max(0, int(starts[active[0]]) - int(sample_rate * 0.03))
    end = min(len(audio), int(starts[active[-1]]) + frame_length + int(sample_rate * 0.05))
    return audio[start:end]


def _fade_edges(audio: np.ndarray, sample_rate: int, milliseconds: float = 8.0) -> np.ndarray:
    result = audio.copy()
    fade = min(len(result) // 3, max(1, int(sample_rate * milliseconds / 1000)))
    if fade > 1:
        result[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        result[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return result


def _pause_seconds(chunk: str) -> float:
    stripped = chunk.rstrip()
    if not stripped:
        return 0.18
    if stripped.endswith(("！", "!", "？", "?")):
        return 0.40
    if stripped.endswith("。"):
        return 0.32
    if stripped.endswith(("；", ";")):
        return 0.24
    if stripped.endswith(("，", ",", "、", "：", ":", "—")):
        return 0.14
    return 0.18


def _join_generated_chunks(chunks: list[dict[str, Any]], speed_factor: float = 1.0) -> tuple[int, np.ndarray]:
    sample_rate = int(chunks[0]["sampleRate"])
    prepared = [_trim_generated_silence(item["audio"], sample_rate) for item in chunks]
    if any(int(item["sampleRate"]) != sample_rate for item in chunks):
        raise RuntimeError("分段采样率不一致")
    rms_values = [float(np.sqrt(np.mean(np.square(audio)))) for audio in prepared if audio.size]
    target_db = float(np.clip(np.median([20 * np.log10(max(value, 1e-6)) for value in rms_values]), -24, -16)) if rms_values else -20.0
    target_rms = 10 ** (target_db / 20)
    output: list[np.ndarray] = []
    for index, (item, audio) in enumerate(zip(chunks, prepared)):
        if audio.size and target_rms > 1e-5:
            rms = float(np.sqrt(np.mean(np.square(audio))))
            if rms > 1e-5:
                audio = audio * float(np.clip(target_rms / rms, 10 ** (-3 / 20), 10 ** (3 / 20)))
        output.append(_fade_edges(audio, sample_rate))
        if index < len(chunks) - 1:
            planned_pause = item.get("pauseAfterSeconds")
            if planned_pause is None:
                item_speed = float(item.get("speedFactor") or speed_factor)
                pause = float(np.clip(_pause_seconds(item["text"]) / np.sqrt(max(item_speed, 0.1)), 0.08, 0.65))
            else:
                pause = float(np.clip(planned_pause, 0.08, 0.90))
            output.append(np.zeros(int(sample_rate * pause), dtype=np.float32))
    joined = np.concatenate(output) if output else np.zeros(sample_rate, dtype=np.float32)
    peak = float(np.max(np.abs(joined))) if joined.size else 0.0
    if peak > 0.95:
        joined = joined * (0.95 / peak)
    return sample_rate, np.clip(np.nan_to_num(joined), -0.95, 0.95)


def _validation_text(value: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", value)).lower()


def _validate_generated_set(
    chunks: list[dict[str, Any]],
    source_text: str,
    speed_factor: float,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    sample_rate, audio = _join_generated_chunks(chunks, speed_factor)
    temp_path = VALIDATION_ROOT / f"{uuid.uuid4().hex}.wav"
    try:
        sf.write(temp_path, audio, sample_rate, format="WAV", subtype="PCM_16")
        transcript, _content_type = _transcribe_reference(temp_path)
        target = _validation_text(source_text)
        recognized = _validation_text(transcript)
        distance = Levenshtein.distance(recognized, target)
        character_error_rate = distance / max(1, len(target))
        maximum_error_rate = 0.18 if len(target) < 20 else 0.12
        return sample_rate, audio, {
            "available": True,
            "transcript": transcript,
            "characterErrorRate": round(character_error_rate, 4),
            "textAccuracyScore": int(np.clip(round((1.0 - character_error_rate) * 100), 0, 100)),
            "maximumCharacterErrorRate": maximum_error_rate,
            "passed": character_error_rate <= maximum_error_rate,
        }
    except Exception as exc:
        return sample_rate, audio, {
            "available": False,
            "transcript": "",
            "characterErrorRate": None,
            "textAccuracyScore": None,
            "maximumCharacterErrorRate": None,
            "passed": True,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        temp_path.unlink(missing_ok=True)


def _run_pipeline_once(request: dict[str, Any]) -> tuple[int, np.ndarray]:
    """Consume the generator fully so its delayed errors cannot be swallowed."""
    if pipeline is None:
        raise RuntimeError("GPT-SoVITS 模型尚未加载")
    generator = pipeline.run(request)
    outputs: list[tuple[int, Any]] = []
    try:
        for output in generator:
            if not isinstance(output, tuple) or len(output) != 2:
                raise RuntimeError("模型返回了无效音频结果")
            outputs.append(output)
    finally:
        generator.close()
    if len(outputs) != 1:
        raise RuntimeError(f"非流式推理应返回 1 段音频，实际返回 {len(outputs)} 段")
    sample_rate, raw_audio = outputs[0]
    audio = _normalize_generated_audio(raw_audio)
    if not audio.size or not np.all(np.isfinite(audio)) or float(np.max(np.abs(audio))) < 1e-4:
        raise RuntimeError("模型返回了空白音频")
    return int(sample_rate), audio


def _generate_best_chunk(
    request: dict[str, Any],
    text: str,
    temperature: float,
    top_p: float,
    top_k: int,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    attempt_errors: list[str] = []
    seeds_to_try = seeds or [42, 1701, 20260719]
    for index, seed in enumerate(seeds_to_try):
        candidate_request = dict(request)
        candidate_request.update({
            "text": text,
            "text_split_method": "cut0",
            "batch_size": 1,
            "split_bucket": False,
            "fragment_interval": 0.0,
            "streaming_mode": False,
            "seed": seed,
            "temperature": max(0.54, temperature - index * 0.03),
            "top_p": max(0.64, top_p - index * 0.025),
            "top_k": max(5, top_k - index),
        })
        try:
            sample_rate, candidate_audio = _run_pipeline_once(candidate_request)
            candidate_audio = _trim_generated_silence(candidate_audio, sample_rate)
            quality = _score_generated_audio(candidate_audio, sample_rate, text)
            candidates.append({
                "audio": candidate_audio,
                "sampleRate": sample_rate,
                "seed": seed,
                "quality": quality,
            })
        except Exception as attempt_exc:
            attempt_errors.append(f"{type(attempt_exc).__name__}: {attempt_exc}")
            traceback.print_exc()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if not candidates:
        raise RuntimeError("；".join(attempt_errors) or "模型没有返回可用音频")
    best = max(candidates, key=lambda item: (
        item["quality"]["durationOk"]
        and item["quality"]["rms"] >= 0.012
        and item["quality"]["silencePercent"] <= 62
        and item["quality"]["clippingPercent"] <= 1,
        item["quality"]["similarity"],
        item["quality"]["score"],
    ))
    return {
        **best,
        "text": text,
        "attempts": len(candidates) + len(attempt_errors),
        "candidateSimilarities": [item["quality"]["similarityScore"] for item in candidates],
    }


def _write_wav(path: Path, samples: np.ndarray, sr: int = 32000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(samples.tobytes())


def _read_b64(value: str) -> bytes:
    value = re.sub(r"^data:[^;]+;base64,", "", str(value))
    return base64.b64decode(value)


def _empty_prompt_cache() -> dict[str, Any]:
    return {
        "ref_audio_path": None,
        "prompt_semantic": None,
        "refer_spec": [],
        "prompt_text": None,
        "prompt_lang": None,
        "phones": None,
        "bert_features": None,
        "norm_text": None,
        "aux_ref_audio_paths": [],
    }


def _resolve_vits_weights_path(voice: dict[str, Any]) -> Path:
    configured = str(voice.get("vitsWeightsPath") or "").strip()
    if not configured:
        return DEFAULT_VITS_WEIGHTS
    candidate = Path(configured)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    try:
        candidate = candidate.resolve(strict=True)
    except OSError as exc:
        raise FileNotFoundError(f"声音专属模型不存在：{candidate}") from exc
    if not candidate.is_file() or candidate.suffix.lower() != ".pth":
        raise ValueError("声音专属模型必须是项目目录内的 .pth 文件")
    try:
        candidate.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError("声音专属模型不在当前项目目录内") from exc
    return candidate


def _activate_vits_weights(voice: dict[str, Any]) -> Path:
    """Switch the per-voice decoder while the caller holds inference_lock."""
    global active_vits_weights_path
    if pipeline is None:
        raise RuntimeError("GPT-SoVITS 模型尚未加载")
    target = _resolve_vits_weights_path(voice)
    current = active_vits_weights_path
    if current is None:
        current = Path(str(pipeline.configs.vits_weights_path)).resolve()
    if os.path.normcase(str(current)) == os.path.normcase(str(target)):
        active_vits_weights_path = target
        return target

    previous = current
    try:
        pipeline.init_vits_weights(str(target))
    except Exception as exc:
        pipeline.configs.vits_weights_path = str(previous)
        raise RuntimeError(f"声音专属模型加载失败：{target.name}：{exc}") from exc
    pipeline.prompt_cache = _empty_prompt_cache()
    pipeline.empty_cache()
    active_vits_weights_path = target
    return target


def _load_pipeline() -> None:
    global pipeline, load_error, active_vits_weights_path
    try:
        os.chdir(ENGINE)
        sys_path = str(ENGINE)
        if sys_path not in sys.path:
            sys.path.insert(0, sys_path)
        config = TTS_Config({
            "custom": {
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "is_half": bool(torch.cuda.is_available()),
                "version": MODEL_VERSION,
                "t2s_weights_path": str(ENGINE / "GPT_SoVITS" / "pretrained_models" / "s1v3.ckpt"),
                "vits_weights_path": str(DEFAULT_VITS_WEIGHTS),
                "cnhuhbert_base_path": str(ENGINE / "GPT_SoVITS" / "pretrained_models" / "chinese-hubert-base"),
                "bert_base_path": str(ENGINE / "GPT_SoVITS" / "pretrained_models" / "chinese-roberta-wwm-ext-large"),
            }
        })
        pipeline = TTS(config)
        active_vits_weights_path = DEFAULT_VITS_WEIGHTS
        load_error = None
    except Exception as exc:  # keep the health endpoint available for diagnosis
        load_error = f"{type(exc).__name__}: {exc}"
        pipeline = None
        active_vits_weights_path = None


@app.on_event("startup")
def startup() -> None:
    threading.Thread(target=_load_pipeline, daemon=True).start()


@app.get("/health")
def health() -> dict[str, Any]:
    with state_lock:
        if load_error:
            return {
                "ready": False,
                "state": "error",
                "model": MODEL_VERSION,
                "asrInstalled": (ASR_MODEL_DIR / "model.pt").exists(),
                "error": load_error,
            }
        return {
            "ready": pipeline is not None,
            "state": "ready" if pipeline else "loading",
            "model": MODEL_VERSION,
            "activeVits": active_vits_weights_path.name if active_vits_weights_path else None,
            "asrInstalled": (ASR_MODEL_DIR / "model.pt").exists(),
        }


@app.post("/clone")
def clone(payload: dict[str, Any]):
    if not payload.get("audioBase64"):
        return JSONResponse({"error": "缺少音频文件"}, status_code=400)
    voice_dir: Path | None = None
    try:
        samples, sr = _decode_audio(_read_b64(payload["audioBase64"]))
        candidates, source_duration = _reference_candidates(samples, sr)
        if not candidates:
            raise ValueError("没有找到可用的人声片段")

        voice_id = f"gpt_{uuid.uuid4().hex}"
        voice_dir = VOICE_ROOT / voice_id
        voice_dir.mkdir(parents=True, exist_ok=True)
        source_path = voice_dir / "source.wav"
        _write_wav(source_path, samples, sr)
        manual_prompt = str(payload.get("promptText") or "").strip()
        analyzed: list[dict[str, Any]] = []
        asr_error = ""
        for index, candidate in enumerate(candidates):
            path = voice_dir / f"candidate_{index + 1}.wav"
            _write_wav(path, _normalize_segment(candidate["samples"]), sr)
            transcript = ""
            content_type = ""
            try:
                transcript, content_type = _transcribe_reference(path)
            except Exception as exc:
                asr_error = f"{type(exc).__name__}: {exc}"
            transcript_chars = len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", transcript))
            manual_match = SequenceMatcher(None, manual_prompt, transcript).ratio() if manual_prompt and transcript else 0.0
            speech_bonus = 2.5 if content_type == "Speech" else (-5.0 if content_type in {"Music", "Noise"} else 0.0)
            selection_score = (
                speech_bonus
                + min(5.0, transcript_chars / max(2.0, candidate["duration"] * 0.7))
                + manual_match * 8.0
                - index * 0.12
            )
            analyzed.append({
                **candidate,
                "path": path,
                "transcript": transcript,
                "contentType": content_type,
                "transcriptChars": transcript_chars,
                "manualMatch": manual_match,
                "selectionScore": selection_score,
            })

        primary = max(analyzed, key=lambda item: item["selectionScore"])
        if manual_prompt and (not primary["transcript"] or primary["manualMatch"] >= 0.65):
            prompt_text = manual_prompt
            prompt_source = "manual"
        elif primary["transcript"]:
            prompt_text = primary["transcript"]
            prompt_source = "auto"
        else:
            prompt_text = manual_prompt
            prompt_source = "manual-unverified" if manual_prompt else "missing"
        eligible_aux = [
            item for item in sorted(analyzed, key=lambda entry: entry["selectionScore"], reverse=True)
            if item is not primary
            and item["contentType"] != "Music"
            and item["transcriptChars"] >= 4
            and abs(item["start"] - primary["start"]) >= 6.0
        ][:2]

        reference = voice_dir / "reference.wav"
        primary["path"].replace(reference)
        aux_paths: list[str] = []
        kept_paths = {reference}
        for index, item in enumerate(eligible_aux, start=2):
            aux_path = voice_dir / f"reference_{index}.wav"
            item["path"].replace(aux_path)
            aux_paths.append(str(aux_path))
            kept_paths.add(aux_path)
        for item in analyzed:
            if item["path"].exists() and item["path"] not in kept_paths:
                item["path"].unlink(missing_ok=True)

        reference_count = 1 + len(aux_paths)
        quality = int(np.clip(
            68
            + (primary["rmsDb"] + 18) * 1.1
            - primary["silence"] * 22
            - primary["clipping"] * 100
            + min(8, primary["transcriptChars"] / 5)
            + len(aux_paths) * 3,
            0,
            99,
        ))
        if not prompt_text:
            advice = "没有识别出参考台词，请在创建前手动填写录音内容"
        elif primary["contentType"] == "Music":
            advice = "检测到演唱或音乐，建议改用干净的说话录音"
        elif source_duration < 8:
            advice = "样本偏短，建议补充到 30 秒以上以提升相似度"
        elif primary["clipping"] > 0.01:
            advice = "录音有削波，建议降低录音音量后重新上传"
        else:
            advice = f"已识别参考台词，并选取 {reference_count} 段同源人声增强音色"

        metrics = {
            "sourceDuration": round(source_duration, 2),
            "selectedDuration": round(primary["duration"], 2),
            "selectedStart": round(primary["start"], 2),
            "totalReferenceDuration": round(primary["duration"] + sum(item["duration"] for item in eligible_aux), 2),
            "referenceCount": reference_count,
            "sampleRate": sr,
            "rmsDb": round(float(primary["rmsDb"]), 1),
            "silencePercent": round(primary["silence"] * 100, 1),
            "clippingPercent": round(primary["clipping"] * 100, 2),
            "qualityScore": quality,
            "transcript": prompt_text,
            "promptTextSource": prompt_source,
            "speechType": primary["contentType"] or "Unknown",
            "asrError": asr_error or None,
            "advice": advice,
        }
        metadata = {
            "voiceId": voice_id,
            "name": payload.get("name") or "宝宝原声",
            "type": "clone",
            "model": MODEL_VERSION,
            "sourcePath": str(source_path),
            "referencePath": str(reference),
            "auxReferencePaths": aux_paths,
            "promptText": prompt_text,
            "createdAt": payload.get("createdAt"),
            "metrics": metrics,
        }
        (voice_dir / "voice.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return _public_voice(metadata)
    except Exception as exc:
        if voice_dir and voice_dir.exists():
            for item in voice_dir.rglob("*"):
                if item.is_file():
                    item.unlink(missing_ok=True)
            voice_dir.rmdir()
        return JSONResponse({"error": f"音频分析失败：{exc}"}, status_code=400)


@app.get("/voices")
def voices() -> list[dict[str, Any]]:
    result = []
    for item in VOICE_ROOT.glob("gpt_*/voice.json"):
        try:
            data = json.loads(item.read_text(encoding="utf-8"))
            result.append(_public_voice(data))
        except Exception:
            continue
    return sorted(result, key=lambda item: item.get("createdAt") or "", reverse=True)


@app.delete("/voices/{voice_id}")
def delete_voice(voice_id: str):
    if not re.fullmatch(r"gpt_[a-f0-9]{32}", voice_id):
        return JSONResponse({"error": "音色 ID 无效"}, status_code=400)
    folder = VOICE_ROOT / voice_id
    if not folder.exists():
        return JSONResponse({"error": "音色不存在"}, status_code=404)
    for item in folder.rglob("*"):
        if item.is_file():
            item.unlink(missing_ok=True)
    folder.rmdir()
    return {"deleted": True, "voiceId": voice_id}


def _seed_set_rank(item: dict[str, Any]) -> tuple[Any, ...]:
    return (item["qualityPassed"], item["passedCount"], item["cadenceInRange"], item["score"])


def _assemble_seed_set(seed: int, current_chunks: list[dict[str, Any]], text: str) -> dict[str, Any]:
    """Score one complete reading (a seed set) with the shared quality gates."""
    weights = [max(1, _content_units(item["text"])) for item in current_chunks]
    similarities = [item["quality"]["similarity"] for item in current_chunks]
    weighted_similarity = float(np.average(similarities, weights=weights))
    minimum_similarity = min(similarities)
    embeddings = [item["quality"].get("_speakerEmbedding") for item in current_chunks]
    valid_embeddings = [embedding for embedding in embeddings if embedding is not None]
    if len(valid_embeddings) > 1:
        stacked_embeddings = torch.stack(valid_embeddings)
        pairwise = stacked_embeddings @ stacked_embeddings.T
        indices = torch.triu_indices(len(valid_embeddings), len(valid_embeddings), offset=1)
        consistency = float(pairwise[indices[0], indices[1]].min().item())
    else:
        consistency = 1.0
    passed_count = sum(bool(item["quality"]["passed"]) for item in current_chunks)
    set_speed = float(np.average(
        [item["speedFactor"] for item in current_chunks],
        weights=weights,
    ))
    set_sample_rate, set_audio, text_validation = _validate_generated_set(
        current_chunks,
        text,
        set_speed,
    )
    cadence_seconds_per_character = sum(
        float(item["quality"]["duration"]) for item in current_chunks
    ) / max(1, sum(weights))
    cadence_in_range = 0.20 <= cadence_seconds_per_character <= 0.36
    quality_passed = (
        passed_count == len(current_chunks)
        and consistency >= 0.85
        and text_validation["passed"]
        and cadence_seconds_per_character <= 0.38
    )
    error_penalty = float(text_validation.get("characterErrorRate") or 0.0) * 0.20
    cadence_penalty = abs(cadence_seconds_per_character - 0.28) * 0.65
    set_score = minimum_similarity * 0.55 + weighted_similarity * 0.30 + consistency * 0.15 - error_penalty - cadence_penalty
    return {
        "seed": seed,
        "chunks": current_chunks,
        "weightedSimilarity": weighted_similarity,
        "minimumSimilarity": minimum_similarity,
        "consistency": consistency,
        "passedCount": passed_count,
        "qualityPassed": quality_passed,
        "score": set_score,
        "sampleRate": set_sample_rate,
        "audio": set_audio,
        "speed": set_speed,
        "textValidation": text_validation,
        "cadenceSecondsPerCharacter": cadence_seconds_per_character,
        "cadenceInRange": cadence_in_range,
    }


@app.post("/speech")
def speech(payload: dict[str, Any]):
    if pipeline is None:
        return JSONResponse({"error": load_error or "GPT-SoVITS 模型正在加载，请稍后再试"}, status_code=503)
    text = str(payload.get("text") or "").strip()
    voice_id = str(payload.get("voiceId") or "")
    if not text or not voice_id:
        return JSONResponse({"error": "缺少文本或音色"}, status_code=400)
    if not re.fullmatch(r"gpt_[a-f0-9]{32}", voice_id):
        return JSONResponse({"error": "音色 ID 无效"}, status_code=400)
    voice_file = VOICE_ROOT / voice_id / "voice.json"
    if not voice_file.exists():
        return JSONResponse({"error": "音色不存在或已删除"}, status_code=404)
    voice = json.loads(voice_file.read_text(encoding="utf-8"))
    reference = Path(voice["referencePath"])
    emotion = str(payload.get("emotion") or "自然")
    speed = float(payload.get("speed") or 1.0)
    raw_style = payload.get("style")
    style = float(0.35 if raw_style is None or raw_style == "" else raw_style)
    evaluation_mode = payload.get("evaluationMode") is True
    reading_plan = payload.get("readingPlan") if isinstance(payload.get("readingPlan"), dict) else None
    if reading_plan:
        emotion = str(reading_plan.get("primaryEmotion") or emotion)
    temperature, top_p, top_k = _sampling_parameters(style)
    prompt_text = str(voice.get("promptText") or "")
    aux_reference_paths = [path for path in voice.get("auxReferencePaths", []) if Path(path).exists()]
    request = {
        "text": text,
        "text_lang": "zh",
        "ref_audio_path": str(reference),
        "aux_ref_audio_paths": aux_reference_paths,
        "prompt_text": prompt_text,
        "prompt_lang": "zh",
        "top_k": top_k,
        "top_p": top_p,
        "temperature": temperature,
        "text_split_method": "cut0",
        "batch_size": 1,
        "batch_threshold": 0.75,
        "split_bucket": False,
        "speed_factor": float(np.clip(speed, 0.72, 1.28)),
        "fragment_interval": 0.0,
        "seed": 42,
        "parallel_infer": True,
        "repetition_penalty": 1.35,
        "sample_steps": 32,
        "super_sampling": False,
        "streaming_mode": False,
    }
    try:
        chunks = _build_reading_chunks(text, reading_plan, speed, style, emotion)
        if not chunks:
            return JSONResponse({"error": "文本中没有可朗读内容"}, status_code=400)
        seed_sets: list[dict[str, Any]] = []
        seed_set_errors: list[str] = []
        repaired_segments: list[int] = []
        total_attempts = 0
        voice_seeds = [42, 1701] if evaluation_mode else [42, 1701, 20260719, 314159]
        with inference_lock:
            active_weights = _activate_vits_weights(voice)
            filtered_aux_paths, reference_profile = _filter_aux_reference_paths(reference, aux_reference_paths)
            request["aux_ref_audio_paths"] = filtered_aux_paths
            for seed_index, voice_seed in enumerate(voice_seeds):
                # Compare at least two complete, internally consistent readings.
                # A third set is only useful when both initial readings contain
                # a severely off-speaker segment.
                if (
                    not evaluation_mode
                    and seed_index >= 2
                    and seed_sets
                    and any(item["qualityPassed"] for item in seed_sets)
                ):
                    break
                current_chunks: list[dict[str, Any]] = []
                try:
                    for chunk_index, chunk in enumerate(chunks):
                        chunk_temperature, chunk_top_p, chunk_top_k = _sampling_parameters(chunk["style"])
                        chunk_request = dict(request)
                        chunk_request["speed_factor"] = chunk["speedFactor"]
                        total_attempts += 1
                        generated = _generate_best_chunk(
                            chunk_request,
                            chunk["text"],
                            chunk_temperature,
                            chunk_top_p,
                            chunk_top_k,
                            seeds=[(voice_seed + chunk_index * 1009) & 0x7FFFFFFF],
                        )
                        generated.update({
                            "emotion": chunk["emotion"],
                            "speedFactor": chunk["speedFactor"],
                            "style": chunk["style"],
                            "pauseAfterSeconds": chunk["pauseAfterSeconds"],
                            "direction": chunk["direction"],
                            "forceBoundary": chunk["forceBoundary"],
                        })
                        current_chunks.append(generated)
                except Exception as seed_exc:
                    seed_set_errors.append(f"种子 {voice_seed}：{type(seed_exc).__name__}: {seed_exc}")
                    continue

                seed_sets.append(_assemble_seed_set(voice_seed, current_chunks, text))
                first_set = seed_sets[-1]
                # 首套候选已全项通过且每项指标都留有余量时直接采用，
                # 跳过后续整套合成；常见场景下的生成时间约减半。
                if (
                    not evaluation_mode
                    and seed_index == 0
                    and first_set["qualityPassed"]
                    and first_set["textValidation"]["available"]
                    and float(first_set["textValidation"]["characterErrorRate"] or 0.0) <= 0.05
                    and first_set["minimumSimilarity"] >= 0.84
                    and first_set["consistency"] >= 0.90
                    and first_set["cadenceInRange"]
                ):
                    break

            # 定点修复：最佳候选套里只有少数分段未过门槛时，用更保守的
            # 采样只重生这些分段，避免整套报废或让用户整体重试。
            if not evaluation_mode and seed_sets:
                best_index = max(range(len(seed_sets)), key=lambda i: _seed_set_rank(seed_sets[i]))
                best_preview = seed_sets[best_index]
                failed_indices = [
                    index for index, item in enumerate(best_preview["chunks"])
                    if not item["quality"]["passed"]
                ]
                if (
                    not best_preview["qualityPassed"]
                    and failed_indices
                    and len(failed_indices) * 2 <= len(best_preview["chunks"])
                ):
                    for chunk_index in failed_indices:
                        chunk = chunks[chunk_index]
                        chunk_temperature, chunk_top_p, chunk_top_k = _sampling_parameters(chunk["style"])
                        chunk_request = dict(request)
                        chunk_request["speed_factor"] = chunk["speedFactor"]
                        repair_seeds = [
                            (best_preview["seed"] + chunk_index * 1009 + offset) & 0x7FFFFFFF
                            for offset in (40503, 90407, 271828)
                        ]
                        total_attempts += len(repair_seeds)
                        try:
                            candidate = _generate_best_chunk(
                                chunk_request,
                                chunk["text"],
                                chunk_temperature,
                                chunk_top_p,
                                chunk_top_k,
                                seeds=repair_seeds,
                            )
                        except Exception:
                            continue
                        candidate.update({
                            "emotion": chunk["emotion"],
                            "speedFactor": chunk["speedFactor"],
                            "style": chunk["style"],
                            "pauseAfterSeconds": chunk["pauseAfterSeconds"],
                            "direction": chunk["direction"],
                            "forceBoundary": chunk["forceBoundary"],
                        })
                        previous = best_preview["chunks"][chunk_index]
                        if candidate["quality"]["passed"] or candidate["quality"]["similarity"] > previous["quality"]["similarity"]:
                            best_preview["chunks"][chunk_index] = candidate
                            repaired_segments.append(chunk_index + 1)
                    if repaired_segments:
                        seed_sets[best_index] = _assemble_seed_set(
                            best_preview["seed"],
                            best_preview["chunks"],
                            text,
                        )

        if not seed_sets:
            raise RuntimeError("；".join(seed_set_errors) or "模型没有返回完整的分段音频")
        selected_set = max(seed_sets, key=_seed_set_rank)
        selected_chunks = selected_set["chunks"]
        for segment_index, item in enumerate(selected_chunks):
            item["attempts"] = len(seed_sets)
            item["candidateSimilarities"] = [
                seed_set["chunks"][segment_index]["quality"]["similarityScore"]
                for seed_set in seed_sets
            ]

        average_speed = selected_set["speed"]
        sample_rate = selected_set["sampleRate"]
        audio = selected_set["audio"]
        weights = [max(1, _content_units(item["text"])) for item in selected_chunks]
        similarities = [item["quality"]["similarity"] for item in selected_chunks]
        weighted_similarity = float(np.average(similarities, weights=weights))
        segment_scores = [item["quality"]["similarityScore"] for item in selected_chunks]
        minimum_similarity_score = min(segment_scores)
        quality_passed = (
            all(item["quality"]["passed"] for item in selected_chunks)
            and selected_set["consistency"] >= 0.85
            and selected_set["textValidation"]["passed"]
            and selected_set["cadenceSecondsPerCharacter"] <= 0.38
        )
        attempts = total_attempts
        failed_segments = [
            index + 1 for index, item in enumerate(selected_chunks) if not item["quality"]["passed"]
        ]
        failed_reasons = []
        for index in failed_segments:
            quality = selected_chunks[index - 1]["quality"]
            if quality["similarity"] < quality["minimumSimilarity"]:
                failed_reasons.append(f"第 {index} 段声纹 {quality['similarityScore']}%")
            else:
                failed_reasons.append(f"第 {index} 段时长或音频质量异常")
        if selected_set["consistency"] < 0.85:
            failed_reasons.append(f"段间声线一致度 {int(round(selected_set['consistency'] * 100))}%")
        if not selected_set["textValidation"]["passed"]:
            failed_reasons.append(
                f"回听文字准确度 {selected_set['textValidation']['textAccuracyScore']}%"
            )
        if selected_set["cadenceSecondsPerCharacter"] > 0.38:
            failed_reasons.append("整体节奏过慢")
        buffer = io.BytesIO()
        sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
        return {
            "audio": base64.b64encode(buffer.getvalue()).decode("ascii"),
            "contentType": "audio/wav",
            "sampleRate": sample_rate,
            "model": str(voice.get("model") or MODEL_VERSION),
            "vitsWeightsName": active_weights.name,
            "emotion": emotion,
            "speed": round(average_speed, 4),
            "readingPlanApplied": bool(reading_plan),
            "transcript": selected_set["textValidation"]["transcript"],
            "characterErrorRate": selected_set["textValidation"]["characterErrorRate"],
            "textAccuracyScore": selected_set["textValidation"]["textAccuracyScore"],
            "textValidationAvailable": selected_set["textValidation"]["available"],
            "similarity": round(weighted_similarity, 4),
            "similarityScore": int(np.clip(round(weighted_similarity * 100), 0, 100)),
            "minimumSimilarityScore": minimum_similarity_score,
            "qualityPassed": quality_passed,
            "qualityWarning": None if quality_passed else ("；".join(failed_reasons) or "声纹未达高相似标准") + "。已返回最接近的一版，可继续使用；想更像请在声音库跑一键高相似优化",
            "attempts": attempts,
            "candidateSimilarities": [
                seed_set["chunks"][index]["quality"]["similarityScore"]
                for seed_set in seed_sets
                for index in range(len(chunks))
            ],
            "segmentCount": len(selected_chunks),
            "segmentScores": segment_scores,
            "selectedSeed": selected_set["seed"],
            "repairedSegments": repaired_segments,
            "voiceConsistencyScore": int(np.clip(round(selected_set["consistency"] * 100), 0, 100)),
            "cadenceSecondsPerCharacter": round(selected_set["cadenceSecondsPerCharacter"], 4),
            "referenceCountUsed": 1 + len(filtered_aux_paths),
            "auxReferenceProfile": reference_profile,
            "seedSetScores": [
                {
                    "seed": seed_set["seed"],
                    "averageSimilarityScore": int(round(seed_set["weightedSimilarity"] * 100)),
                    "minimumSimilarityScore": int(round(seed_set["minimumSimilarity"] * 100)),
                    "voiceConsistencyScore": int(round(seed_set["consistency"] * 100)),
                    "qualityPassed": seed_set["qualityPassed"],
                    "characterErrorRate": seed_set["textValidation"]["characterErrorRate"],
                    "textAccuracyScore": seed_set["textValidation"]["textAccuracyScore"],
                    "cadenceSecondsPerCharacter": round(seed_set["cadenceSecondsPerCharacter"], 4),
                }
                for seed_set in seed_sets
            ],
            "segments": [
                {
                    "index": index + 1,
                    "text": item["text"],
                    "similarityScore": item["quality"]["similarityScore"],
                    "minimumSimilarity": item["quality"]["minimumSimilarity"],
                    "qualityPassed": item["quality"]["passed"],
                    "attempts": item["attempts"],
                    "candidateSimilarities": item["candidateSimilarities"],
                    "duration": item["quality"]["duration"],
                    "emotion": item["emotion"],
                    "speed": round(item["speedFactor"], 3),
                    "style": round(item["style"], 3),
                    "pauseAfterMs": int(round((item.get("pauseAfterSeconds") or 0) * 1000)),
                    "direction": item.get("direction") or "",
                    "forceBoundary": item.get("forceBoundary") is True,
                }
                for index, item in enumerate(selected_chunks)
            ],
        }
    except Exception as exc:
        request_id = uuid.uuid4().hex[:10]
        print(f"speech request failed [{request_id}]")
        traceback.print_exc()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return JSONResponse({"error": f"GPT-SoVITS 生成失败：{exc}（错误编号 {request_id}）"}, status_code=500)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")
