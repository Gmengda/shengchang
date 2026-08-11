from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import librosa
import numpy as np
from rapidfuzz.distance import Levenshtein


ROOT = Path(__file__).resolve().parents[2]
AB_ROOT = Path(__file__).resolve().parent / "ab_eval"
sys.path.insert(0, str(ROOT))

from gpt_worker import _transcribe_reference  # noqa: E402


TARGET_TEXT = """陆鸿渐一生寻茶，不恋功名，
写下《茶经》，世人奉为茶圣。
俗世行事多求急功近利，
烹茶却要静待水沸、细候出汤。
一盏清茶入口，先苦后甘，缓缓润喉，
原来品茗，品的不是茶——
是等。等水沸，等茶醒，
等苦尽，等甘来。
万事不可急于求成，
茶如此，人生亦如此。
陆鸿渐一生考究山水灵泉，
不取浑浊市井之水烹茶。"""
REFERENCE_F0_MEDIAN = 246.1


def normalize_text(value: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", value)).lower()


def analyze_audio(path: Path) -> dict[str, object]:
    audio, sample_rate = librosa.load(path, sr=None, mono=True)
    f0, _, _ = librosa.pyin(
        audio,
        fmin=65,
        fmax=800,
        sr=sample_rate,
        frame_length=2048,
        hop_length=320,
    )
    voiced = f0[np.isfinite(f0)]
    transcript, content_type = _transcribe_reference(path)
    target = normalize_text(TARGET_TEXT)
    recognized = normalize_text(transcript)
    distance = Levenshtein.distance(recognized, target)
    percentiles = np.percentile(voiced, [10, 50, 90]) if voiced.size else [0.0, 0.0, 0.0]
    median = float(percentiles[1])
    semitone_delta = 12 * np.log2(median / REFERENCE_F0_MEDIAN) if median > 0 else 99.0
    return {
        "duration": round(len(audio) / sample_rate, 3),
        "sampleRate": int(sample_rate),
        "transcript": transcript,
        "contentType": content_type,
        "characterErrorRate": round(distance / max(1, len(target)), 4),
        "editDistance": int(distance),
        "targetCharacters": len(target),
        "recognizedCharacters": len(recognized),
        "voicedRatio": round(float(voiced.size / max(1, len(f0))), 4),
        "f0P10": round(float(percentiles[0]), 1),
        "f0Median": round(median, 1),
        "f0P90": round(float(percentiles[2]), 1),
        "f0MedianSemitoneDelta": round(float(semitone_delta), 2),
    }


def main() -> None:
    results = []
    for name in ("baseline", "e2", "e4", "e6", "e8"):
        wav_path = AB_ROOT / f"{name}.wav"
        metadata_path = AB_ROOT / f"{name}.json"
        if not wav_path.is_file() or not metadata_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        analysis = analyze_audio(wav_path)
        item = {
            "checkpoint": name,
            "selectedSeed": metadata.get("selectedSeed"),
            "similarityScore": metadata.get("similarityScore"),
            "minimumSimilarityScore": metadata.get("minimumSimilarityScore"),
            "voiceConsistencyScore": metadata.get("voiceConsistencyScore"),
            "segmentScores": metadata.get("segmentScores"),
            "qualityPassed": metadata.get("qualityPassed"),
            **analysis,
        }
        results.append(item)
        print(
            f"{name:8s} avg/min/consistent="
            f"{item['similarityScore']}/{item['minimumSimilarityScore']}/{item['voiceConsistencyScore']} "
            f"CER={analysis['characterErrorRate']:.1%} "
            f"F0={analysis['f0P10']}/{analysis['f0Median']}/{analysis['f0P90']}Hz "
            f"duration={analysis['duration']}s"
        )
    (AB_ROOT / "analysis.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
