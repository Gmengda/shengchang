"""用文字描述凭空设计音色（Qwen3-TTS-12Hz-1.7B-VoiceDesign）。

由 server.js 以独立进程启动，与 GPT-SoVITS 推理进程互斥使用显卡：
加载模型 → 按描述生成设计样本 → 写出 design.wav 与 status.json。
显存不足时自动退回 CPU 慢速生成（音色设计是一次性操作，可接受）。
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import traceback
import wave
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "engines" / "Qwen3-TTS-12Hz-1.7B-VoiceDesign"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StatusWriter:
    def __init__(self, job_dir: Path):
        self.file = job_dir / "status.json"
        self.created_at = _now()

    def write(self, state: str, stage: str, progress: int, message: str, **extra) -> None:
        payload = {
            "schemaVersion": 1,
            "state": state,
            "stage": stage,
            "progress": progress,
            "message": message,
            "createdAt": self.created_at,
            "updatedAt": _now(),
            **extra,
        }
        tmp = self.file.with_name("status.json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.file)


def _save_wav(path: Path, audio, sample_rate: int) -> float:
    import numpy as np

    data = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 1.0:
        data = data / peak
    pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())
    return float(data.size) / float(sample_rate)


def _is_cuda_memory_error(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    text = str(exc).lower()
    return "out of memory" in text or "cuda error" in text


def _generate_sample(device: str, dtype, description: str, text: str):
    """Load the model on one device, synthesize, and return (audio, sample_rate)."""
    import torch
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        str(MODEL_DIR),
        device_map=device,
        dtype=dtype,
    )
    try:
        wavs, sample_rate = model.generate_voice_design(
            text=text,
            instruct=description,
        )
        audio = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        if hasattr(audio, "detach"):
            audio = audio.detach().to("cpu", dtype=torch.float32).numpy()
        return audio, int(sample_rate)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen3-TTS 音色设计作业")
    parser.add_argument("--description", required=True, help="目标音色的自然语言描述")
    parser.add_argument("--text", required=True, help="设计样本要朗读的台词")
    parser.add_argument("--job-dir", required=True, help="作业输出目录")
    args = parser.parse_args()

    job_dir = Path(args.job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    status = StatusWriter(job_dir)
    description = args.description.strip()
    text = args.text.strip()

    try:
        if not MODEL_DIR.exists():
            raise RuntimeError("音色设计模型未安装（缺少 engines/Qwen3-TTS-12Hz-1.7B-VoiceDesign）")
        status.write("running", "loading", 8, "正在加载音色设计模型（首次约需 1-2 分钟）")

        import torch

        attempts = []
        if torch.cuda.is_available():
            attempts.append(("cuda:0", torch.bfloat16, "GPU"))
        attempts.append(("cpu", torch.float32, "CPU"))

        audio = None
        sample_rate = 0
        used_device = ""
        last_error: BaseException | None = None
        for device, dtype, label in attempts:
            try:
                status.write(
                    "running",
                    "generating",
                    30,
                    f"正在用 {label} 生成设计样本……" + ("（CPU 较慢，约 2-6 分钟）" if label == "CPU" else ""),
                )
                audio, sample_rate = _generate_sample(device, dtype, description, text)
                used_device = label
                break
            except BaseException as exc:  # noqa: BLE001 —— 需要拦截 OOM 再退 CPU
                last_error = exc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if device.startswith("cuda") and _is_cuda_memory_error(exc):
                    continue
                raise
        if audio is None:
            raise RuntimeError(f"生成失败：{last_error}")

        status.write("running", "saving", 90, "正在写出设计样本")
        result_file = job_dir / "design.wav"
        duration = _save_wav(result_file, audio, sample_rate)
        if duration < 3.0:
            raise RuntimeError("生成的样本过短，请调整描述或台词后重试")
        status.write(
            "completed",
            "completed",
            100,
            f"设计完成（{used_device} 生成，{duration:.1f} 秒）",
            resultFile="design.wav",
            sampleRate=sample_rate,
            durationSeconds=round(duration, 2),
            device=used_device,
            description=description,
            sampleText=text,
        )
        return 0
    except Exception as exc:  # noqa: BLE001 —— 终态必须落盘给前端
        traceback.print_exc()
        status.write("failed", "failed", 100, f"音色设计失败：{exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
