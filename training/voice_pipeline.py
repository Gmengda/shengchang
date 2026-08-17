#!/usr/bin/env python3
"""One-command, per-voice GPT-SoVITS v2ProPlus fine-tuning pipeline.

The pipeline is resumable while a run is in progress. After a job completes,
only ``status.json`` and the selected evaluation sample are kept under
``training/jobs/<voiceId>``. The selected decoder is copied into the voice's
own asset directory and recorded in ``voice.json``.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Iterator
import uuid
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VOICE_ROOT = ROOT / "voice_assets"
JOBS_ROOT = HERE / "jobs"
SOVITS_TOOL_ROOT = HERE / "sovits_v2proplus"
sys.path.insert(0, str(SOVITS_TOOL_ROOT))

from prepare_sovits import (  # noqa: E402
    WorkLayout,
    check_environment,
    clean_transcript,
    load_local_asr,
    prepare_dataset,
    prepare_features,
    sha256,
    train_sovits,
    write_training_config,
)


VOICE_ID_PATTERN = re.compile(r"gpt_[a-f0-9]{32}\Z")
CANDIDATE_PATTERN = re.compile(r"_e(?P<epoch>2|4|6|8)_s(?P<step>\d+)\.pth\Z", re.I)
DEFAULT_EVALUATION_TEXT = (
    "清晨的风轻轻吹过窗边，阳光慢慢落在书页上。"
    "今天我想讲一个温暖的故事，让每一句话都清楚自然，也保留属于我的声音。"
)
STAGE_PROGRESS = {
    "initializing": 2,
    "dataset": 8,
    "features": 28,
    "training": 48,
    "candidates": 76,
    "evaluation": 80,
    "finalizing": 96,
    "cleanup": 98,
    "completed": 100,
    "failed": 100,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def content_units(value: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", value)).lower()


def edit_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def process_is_running(pid: int) -> bool:
    """Check PID liveness without ever signalling a process on Windows."""
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    import ctypes
    from ctypes import wintypes

    process_query_limited_information = 0x1000
    still_active = 259
    error_access_denied = 5
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    open_process = kernel32.OpenProcess
    open_process.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    open_process.restype = wintypes.HANDLE
    get_exit_code = kernel32.GetExitCodeProcess
    get_exit_code.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    get_exit_code.restype = wintypes.BOOL
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL

    ctypes.set_last_error(0)
    handle = open_process(process_query_limited_information, False, pid)
    if not handle:
        # An access-denied process still exists; lack of permission must not
        # make us delete a potentially live job lock.
        return ctypes.get_last_error() == error_access_denied
    try:
        exit_code = wintypes.DWORD()
        if not get_exit_code(handle, ctypes.byref(exit_code)):
            return True
        return exit_code.value == still_active
    finally:
        close_handle(handle)


@dataclass(frozen=True)
class Candidate:
    epoch: int
    step: int
    path: Path

    @property
    def label(self) -> str:
        return f"e{self.epoch}"


class Status:
    def __init__(self, path: Path, voice_id: str, voice_name: str) -> None:
        self.path = path
        self._write_lock = threading.RLock()
        if path.is_file():
            self.data = read_json(path)
        else:
            self.data = {
                "schemaVersion": 1,
                "voiceId": voice_id,
                "voiceName": voice_name,
                "state": "queued",
                "stage": "initializing",
                "progress": 0,
                "createdAt": utc_now(),
                "updatedAt": utc_now(),
                "stages": {},
            }
            atomic_write_json(path, self.data)

    def update(
        self,
        stage: str,
        *,
        state: str = "running",
        progress: int | None = None,
        message: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        with self._write_lock:
            now = utc_now()
            stages = self.data.setdefault("stages", {})
            entry = stages.setdefault(stage, {"startedAt": now})
            entry.update({"state": state, "message": message, "updatedAt": now})
            if details:
                entry.update(details)
            if state in {"completed", "failed", "skipped"}:
                entry["finishedAt"] = now
            self.data.update(
                {
                    "state": state if stage in {"completed", "failed"} else "running",
                    "stage": stage,
                    "progress": STAGE_PROGRESS.get(stage, 0) if progress is None else int(progress),
                    "message": message,
                    "updatedAt": now,
                }
            )
            atomic_write_json(self.path, self.data)

    def heartbeat(
        self,
        stage: str,
        *,
        progress: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        with self._write_lock:
            if self.data.get("stage") != stage or self.data.get("state") != "running":
                return
            now = utc_now()
            self.data["heartbeatAt"] = now
            self.data["updatedAt"] = now
            if progress is not None:
                self.data["progress"] = int(progress)
            entry = self.data.setdefault("stages", {}).setdefault(stage, {"startedAt": now})
            entry["heartbeatAt"] = now
            if details:
                entry.update(details)
            atomic_write_json(self.path, self.data)


@contextlib.contextmanager
def status_heartbeat(
    status: Status,
    stage: str,
    *,
    train_log: Path | None = None,
    interval_seconds: float = 5.0,
) -> Iterator[None]:
    stop = threading.Event()
    initial_log_size = train_log.stat().st_size if train_log and train_log.is_file() else 0

    def run() -> None:
        while not stop.is_set():
            progress: int | None = None
            details: dict[str, Any] | None = None
            if train_log and train_log.is_file():
                try:
                    with train_log.open("r", encoding="utf-8", errors="ignore") as handle:
                        current_size = train_log.stat().st_size
                        handle.seek(initial_log_size if current_size >= initial_log_size else 0)
                        log_text = handle.read()
                    epochs = re.findall(r"(?:Train )?Epoch:\s*(\d+)", log_text)
                    if epochs:
                        epoch = min(8, max(0, int(epochs[-1])))
                        progress = 48 + int(epoch / 8 * 26)
                        details = {"currentEpoch": epoch, "totalEpochs": 8}
                except OSError:
                    pass
            status.heartbeat(stage, progress=progress, details=details)
            stop.wait(interval_seconds)

    thread = threading.Thread(target=run, name=f"{stage}-status-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=max(1.0, interval_seconds + 1.0))


@contextlib.contextmanager
def process_lock(lock: Path, description: str) -> Iterator[None]:
    lock.parent.mkdir(parents=True, exist_ok=True)
    descriptor: int | None = None
    for attempt in range(2):
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError as exc:
            owner = lock.read_text(encoding="ascii", errors="ignore").strip()
            owner_pid = int(owner) if owner.isdigit() else 0
            owner_running = process_is_running(owner_pid)
            if owner_running or attempt:
                raise RuntimeError(
                    f"{description} is already held by PID {owner or 'unknown'}."
                ) from exc
            # A killed training process can leave its lock behind. Only remove
            # it after verifying that its recorded process no longer exists.
            lock.unlink(missing_ok=True)
    if descriptor is None:
        raise RuntimeError("Unable to acquire the voice training lock")
    try:
        os.write(descriptor, str(os.getpid()).encode("ascii"))
        os.close(descriptor)
        yield
    finally:
        with contextlib.suppress(OSError):
            lock.unlink()


@contextlib.contextmanager
def job_lock(job_root: Path) -> Iterator[None]:
    with process_lock(job_root / ".pipeline.lock", "This voice training job"):
        yield


@contextlib.contextmanager
def gpu_lock() -> Iterator[None]:
    """Serialize all feature extraction, training and evaluation on one GPU."""
    with process_lock(JOBS_ROOT / ".gpu.lock", "The global voice-training GPU"):
        yield


def safe_voice_paths(voice_id: str) -> tuple[Path, Path, Path]:
    if not VOICE_ID_PATTERN.fullmatch(voice_id):
        raise ValueError("voiceId must match gpt_<32 lowercase hex characters>")
    voice_dir = (VOICE_ROOT / voice_id).resolve()
    job_dir = (JOBS_ROOT / voice_id).resolve()
    voice_dir.relative_to(VOICE_ROOT.resolve())
    job_dir.relative_to(JOBS_ROOT.resolve())
    voice_json = voice_dir / "voice.json"
    if not voice_json.is_file():
        raise FileNotFoundError(f"Voice metadata does not exist: {voice_json}")
    return voice_dir, voice_json, job_dir


def resolve_source(voice: dict[str, Any], voice_dir: Path) -> Path:
    configured = str(voice.get("sourcePath") or "").strip()
    if not configured:
        raise ValueError("voice.json does not contain sourcePath")
    source = Path(configured)
    if not source.is_absolute():
        source = ROOT / source
    source = source.resolve(strict=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    # Uploaded sources are expected to be owned by this voice. This prevents a
    # malformed voice.json from making a cleanup job operate on unrelated data.
    try:
        source.relative_to(voice_dir)
    except ValueError as exc:
        raise ValueError("sourcePath must be inside this voice asset directory") from exc
    return source


def dataset_summary(layout: WorkLayout) -> dict[str, Any]:
    accepted = 0
    duration = 0.0
    if layout.audit.is_file():
        with layout.audit.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row.get("accepted") == "yes":
                    accepted += 1
                    duration += float(row.get("duration_seconds") or 0)
    return {"segments": accepted, "durationSeconds": round(duration, 2)}


def feature_set_ready(layout: WorkLayout) -> bool:
    expected = (
        layout.feature_manifest,
        layout.experiment / "2-name2text.txt",
        layout.experiment / "4-cnhubert",
        layout.experiment / "5-wav32k",
        layout.experiment / "7-sv_cn",
    )
    return all(path.exists() for path in expected)


def clear_partial_dataset(layout: WorkLayout) -> None:
    """Remove only an interrupted dataset stage so a retry can rebuild it."""
    layout.annotation.unlink(missing_ok=True)
    layout.audit.unlink(missing_ok=True)
    if layout.clips.exists():
        shutil.rmtree(layout.clips)


def clear_partial_features(layout: WorkLayout) -> None:
    """Remove incomplete derived features while preserving trained checkpoints."""
    artifacts = (
        layout.experiment / "2-name2text.txt",
        layout.experiment / "3-bert",
        layout.experiment / "4-cnhubert",
        layout.experiment / "5-wav32k",
        layout.experiment / "7-sv_cn",
        layout.feature_manifest,
    )
    for artifact in artifacts:
        if artifact.is_dir():
            shutil.rmtree(artifact)
        else:
            artifact.unlink(missing_ok=True)


def discover_candidates(layout: WorkLayout) -> list[Candidate]:
    by_epoch: dict[int, Candidate] = {}
    for path in layout.weights.glob("*.pth"):
        match = CANDIDATE_PATTERN.search(path.name)
        if not match:
            continue
        candidate = Candidate(int(match["epoch"]), int(match["step"]), path.resolve())
        previous = by_epoch.get(candidate.epoch)
        if previous is None or candidate.step > previous.step:
            by_epoch[candidate.epoch] = candidate
    return [by_epoch[epoch] for epoch in sorted(by_epoch)]


def request_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 10) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(
        url,
        data=data,
        method="GET" if payload is None else "POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Worker returned HTTP {exc.code}: {body[:1000]}") from exc
    if not isinstance(result, dict):
        raise RuntimeError("Worker returned a non-object JSON response")
    if result.get("error"):
        raise RuntimeError(str(result["error"]))
    return result


def validate_worker_url(worker_url: str) -> tuple[str, int]:
    parsed = urlparse(worker_url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("The evaluation worker must be a local http://127.0.0.1 service")
    return parsed.hostname, parsed.port or 80


def worker_health(worker_url: str) -> dict[str, Any] | None:
    try:
        return request_json(f"{worker_url.rstrip('/')}/health", timeout=2)
    except (OSError, RuntimeError, URLError, ValueError):
        return None


def worker_ready(worker_url: str) -> bool:
    health = worker_health(worker_url)
    return bool(health and health.get("ready") is True)


@contextlib.contextmanager
def evaluation_worker(
    worker_url: str,
    job_root: Path,
    *,
    spawn_if_needed: bool,
    startup_timeout: int,
) -> Iterator[None]:
    _host, port = validate_worker_url(worker_url)
    health = worker_health(worker_url)
    if health is not None:
        deadline = time.monotonic() + startup_timeout
        while health.get("ready") is not True and time.monotonic() < deadline:
            if health.get("state") == "error":
                raise RuntimeError(f"Existing GPT worker failed to load: {health.get('error')}")
            time.sleep(1)
            health = worker_health(worker_url)
            if health is None:
                break
        if health is not None:
            if health.get("ready") is not True:
                raise TimeoutError(
                    f"Existing GPT worker did not become ready within {startup_timeout} seconds"
                )
            yield
            return
    if not spawn_if_needed:
        raise RuntimeError(f"GPT worker is not ready at {worker_url}")

    log_path = job_root / "evaluation_worker.log"
    log_handle = log_path.open("a", encoding="utf-8")
    environment = os.environ.copy()
    environment["GPT_WORKER_PORT"] = str(port)
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process: subprocess.Popen[Any] | None = None
    try:
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "gpt_worker.py")],
            cwd=ROOT,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    f"Temporary GPT worker exited with code {process.returncode}; see {log_path}"
                )
            if worker_ready(worker_url):
                break
            time.sleep(1)
        else:
            raise TimeoutError(f"GPT worker did not become ready within {startup_timeout} seconds")
        yield
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        log_handle.close()


def transcribe(asr_model: Any, wav_path: Path) -> tuple[str, str]:
    result = asr_model.generate(
        input=str(wav_path),
        cache={},
        language="zh",
        use_itn=True,
        batch_size_s=30,
    )
    raw = str(result[0].get("text") or "") if result else ""
    return clean_transcript(raw)


def pitch_statistics(wav_path: Path) -> dict[str, float]:
    import librosa
    import numpy as np

    audio, sample_rate = librosa.load(str(wav_path), sr=None, mono=True)
    f0, _voiced_flag, _voiced_probability = librosa.pyin(
        audio,
        fmin=65,
        fmax=900,
        sr=sample_rate,
        frame_length=2048,
        hop_length=320,
    )
    voiced = f0[np.isfinite(f0)]
    values = np.percentile(voiced, [10, 50, 90]) if voiced.size else [0.0, 0.0, 0.0]
    return {
        "durationSeconds": round(len(audio) / sample_rate, 3),
        "f0P10": round(float(values[0]), 1),
        "f0Median": round(float(values[1]), 1),
        "f0P90": round(float(values[2]), 1),
    }


def recover_evaluation_sandbox(job_root: Path) -> None:
    """Remove a sandbox left by a killed evaluator, using only a safe marker."""
    marker = job_root / "evaluation_voice.json"
    if not marker.is_file():
        return
    metadata = read_json(marker)
    temporary_id = str(metadata.get("temporaryVoiceId") or "")
    if not VOICE_ID_PATTERN.fullmatch(temporary_id):
        raise RuntimeError(f"Invalid evaluation sandbox marker: {marker}")
    temporary_dir = (VOICE_ROOT / temporary_id).resolve()
    try:
        temporary_dir.relative_to(VOICE_ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(f"Evaluation sandbox escapes voice asset root: {temporary_dir}") from exc
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    marker.unlink(missing_ok=True)


@contextlib.contextmanager
def evaluation_voice_sandbox(
    original_voice_id: str,
    original_voice: dict[str, Any],
    job_root: Path,
) -> Iterator[tuple[str, Path]]:
    """Expose a candidate through a throwaway voice ID, never the formal one."""
    recover_evaluation_sandbox(job_root)
    temporary_id = f"gpt_{uuid.uuid4().hex}"
    temporary_dir = (VOICE_ROOT / temporary_id).resolve()
    temporary_dir.relative_to(VOICE_ROOT.resolve())
    marker = job_root / "evaluation_voice.json"
    atomic_write_json(
        marker,
        {
            "schemaVersion": 1,
            "temporaryVoiceId": temporary_id,
            "originalVoiceId": original_voice_id,
            "pid": os.getpid(),
            "createdAt": utc_now(),
        },
    )
    temporary_dir.mkdir(parents=True, exist_ok=False)
    temporary_json = temporary_dir / "voice.json"
    temporary_metadata = dict(original_voice)
    temporary_metadata["voiceId"] = temporary_id
    temporary_metadata["type"] = "evaluation"
    temporary_metadata["name"] = f"[pipeline evaluation] {original_voice.get('name') or original_voice_id}"
    temporary_metadata["_pipelineEvaluation"] = {
        "originalVoiceId": original_voice_id,
        "pid": os.getpid(),
    }
    try:
        atomic_write_json(temporary_json, temporary_metadata)
        yield temporary_id, temporary_json
    finally:
        with contextlib.suppress(OSError):
            shutil.rmtree(temporary_dir)
        marker.unlink(missing_ok=True)


def evaluate_candidate(
    candidate: Candidate,
    *,
    evaluation_voice_id: str,
    evaluation_voice_json: Path,
    evaluation_root: Path,
    worker_url: str,
    evaluation_text: str,
    asr_model: Any,
    reference_f0: float,
) -> dict[str, Any]:
    temporary_voice = read_json(evaluation_voice_json)
    temporary_voice["vitsWeightsPath"] = str(candidate.path)
    temporary_voice["model"] = f"v2ProPlus evaluation {candidate.label}"
    atomic_write_json(evaluation_voice_json, temporary_voice)
    response = request_json(
        f"{worker_url.rstrip('/')}/speech",
        {
            "voiceId": evaluation_voice_id,
            "text": evaluation_text,
            "emotion": "讲故事",
            "speed": 1.0,
            "style": 0.3,
            "evaluationMode": True,
        },
        timeout=900,
    )

    audio_value = str(response.pop("audio", ""))
    if not audio_value:
        raise RuntimeError(f"Worker returned no audio for {candidate.label}")
    wav_path = evaluation_root / f"{candidate.label}.wav"
    wav_path.write_bytes(base64.b64decode(audio_value))
    transcript, content_type = transcribe(asr_model, wav_path)
    target = content_units(evaluation_text)
    recognized = content_units(transcript)
    cer = edit_distance(target, recognized) / max(1, len(target))
    pitch = pitch_statistics(wav_path)
    output_f0 = pitch["f0Median"]
    semitone_delta = (
        12 * math.log2(output_f0 / reference_f0)
        if output_f0 > 0 and reference_f0 > 0
        else 99.0
    )
    average_similarity = float(response.get("similarityScore") or 0) / 100
    minimum_similarity = float(response.get("minimumSimilarityScore") or 0) / 100
    consistency = float(response.get("voiceConsistencyScore") or 0) / 100
    ranking_score = (
        minimum_similarity * 0.45
        + average_similarity * 0.30
        + consistency * 0.15
        + max(0.0, 1.0 - cer) * 0.10
        - min(abs(semitone_delta), 8.0) * 0.003
    )
    result = {
        "checkpoint": candidate.label,
        "epoch": candidate.epoch,
        "step": candidate.step,
        "weightPath": str(candidate.path),
        "weightSha256": sha256(candidate.path),
        "similarityScore": int(response.get("similarityScore") or 0),
        "minimumSimilarityScore": int(response.get("minimumSimilarityScore") or 0),
        "voiceConsistencyScore": int(response.get("voiceConsistencyScore") or 0),
        "segmentScores": response.get("segmentScores") or [],
        "selectedSeed": response.get("selectedSeed"),
        "qualityPassed": bool(response.get("qualityPassed")),
        "transcript": transcript,
        "contentType": content_type,
        "characterErrorRate": round(cer, 4),
        "f0MedianSemitoneDelta": round(semitone_delta, 2),
        "rankingScore": round(ranking_score, 6),
        "audioPath": str(wav_path),
        **pitch,
    }
    atomic_write_json(evaluation_root / f"{candidate.label}.json", result)
    return result


def evaluate_candidates(
    candidates: list[Candidate],
    *,
    voice_id: str,
    voice: dict[str, Any],
    job_root: Path,
    worker_url: str,
    evaluation_text: str,
    spawn_worker: bool,
    worker_startup_timeout: int,
    status: Status,
) -> tuple[Candidate, list[dict[str, Any]]]:
    evaluation_root = job_root / "evaluation"
    evaluation_root.mkdir(parents=True, exist_ok=True)
    reference = Path(str(voice.get("referencePath") or ""))
    if not reference.is_file():
        raise FileNotFoundError(f"Voice reference does not exist: {reference}")
    reference_f0 = pitch_statistics(reference)["f0Median"]
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    with evaluation_voice_sandbox(voice_id, voice, job_root) as (evaluation_voice_id, evaluation_voice_json):
        with evaluation_worker(
            worker_url,
            job_root,
            spawn_if_needed=spawn_worker,
            startup_timeout=worker_startup_timeout,
        ):
            asr_model = load_local_asr()
            for index, candidate in enumerate(candidates, start=1):
                progress = 80 + int(index / max(1, len(candidates)) * 14)
                status.update(
                    "evaluation",
                    progress=progress,
                    message=f"Evaluating {candidate.label} ({index}/{len(candidates)})",
                    details={"completedCandidates": index - 1, "totalCandidates": len(candidates)},
                )
                try:
                    results.append(
                        evaluate_candidate(
                            candidate,
                            evaluation_voice_id=evaluation_voice_id,
                            evaluation_voice_json=evaluation_voice_json,
                            evaluation_root=evaluation_root,
                            worker_url=worker_url,
                            evaluation_text=evaluation_text,
                            asr_model=asr_model,
                            reference_f0=reference_f0,
                        )
                    )
                except Exception as exc:
                    errors.append({"checkpoint": candidate.label, "error": f"{type(exc).__name__}: {exc}"})

    atomic_write_json(
        evaluation_root / "analysis.json",
        {"evaluationText": evaluation_text, "results": results, "errors": errors},
    )
    if not results:
        raise RuntimeError(f"All candidate evaluations failed: {errors}")
    best_result = max(
        results,
        key=lambda item: (
            item["qualityPassed"],
            item["rankingScore"],
            item["minimumSimilarityScore"],
            item["similarityScore"],
            -item["characterErrorRate"],
        ),
    )
    selected = next(candidate for candidate in candidates if candidate.epoch == best_result["epoch"])
    return selected, results


def finalize_voice(
    selected: Candidate,
    evaluations: list[dict[str, Any]],
    *,
    voice_dir: Path,
    voice_json: Path,
    voice: dict[str, Any],
    dataset: dict[str, Any],
    job_root: Path,
) -> tuple[Path, dict[str, Any]]:
    selected_result = next(
        (item for item in evaluations if item.get("epoch") == selected.epoch),
        {},
    )
    final_weight = voice_dir / f"sovits_finetuned_{selected.label}.pth"
    old_weights = [
        path for path in voice_dir.glob("sovits_finetuned_*.pth") if path != final_weight
    ]
    temporary = voice_dir / f".{final_weight.name}.{os.getpid()}.tmp"
    shutil.copy2(selected.path, temporary)
    if sha256(temporary) != sha256(selected.path):
        temporary.unlink(missing_ok=True)
        raise RuntimeError("The copied final model failed its SHA-256 integrity check")
    # Replacing the destination is atomic. If this process dies before the
    # metadata switch, the old formal model remains valid.
    os.replace(temporary, final_weight)

    updated = dict(voice)
    updated["model"] = f"v2ProPlus · 专属微调 {selected.label}"
    updated["vitsWeightsPath"] = str(final_weight.resolve())
    updated["fineTune"] = {
        "checkpoint": f"{selected.label}_s{selected.step}",
        "datasetSegments": dataset.get("segments", 0),
        "datasetDuration": dataset.get("durationSeconds", 0),
        "similarityScore": selected_result.get("similarityScore"),
        "minimumSimilarityScore": selected_result.get("minimumSimilarityScore"),
        "voiceConsistencyScore": selected_result.get("voiceConsistencyScore"),
        "characterErrorRate": selected_result.get("characterErrorRate"),
        "weightSha256": sha256(final_weight),
        "completedAt": utc_now(),
        "jobPath": str(job_root),
        "candidateScores": [
            {
                "checkpoint": item.get("checkpoint"),
                "similarityScore": item.get("similarityScore"),
                "minimumSimilarityScore": item.get("minimumSimilarityScore"),
                "voiceConsistencyScore": item.get("voiceConsistencyScore"),
                "characterErrorRate": item.get("characterErrorRate"),
                "rankingScore": item.get("rankingScore"),
            }
            for item in evaluations
        ],
    }
    # Switch the formal metadata only after the new model is complete and
    # verified. Cleanup below is deliberately best-effort after this point.
    atomic_write_json(voice_json, updated)
    cleanup_errors: list[str] = []
    for previous in old_weights:
        try:
            previous.unlink(missing_ok=True)
        except OSError as exc:
            cleanup_errors.append(f"{previous.name}: {exc}")
    if cleanup_errors:
        updated["fineTune"]["oldWeightCleanupErrors"] = cleanup_errors
        # Preserve the new model pointer even when an antivirus/indexer keeps
        # an obsolete file open for a short time.
        atomic_write_json(voice_json, updated)
    return final_weight, updated


def clean_large_checkpoints(layout: WorkLayout, final_weight: Path) -> dict[str, Any]:
    removed = 0
    reclaimed = 0
    targets = set(layout.weights.glob("*.pth"))
    if layout.experiment.exists():
        targets.update(layout.experiment.rglob("G_*.pth"))
        targets.update(layout.experiment.rglob("D_*.pth"))
    for path in targets:
        if path.resolve() == final_weight.resolve() or not path.is_file():
            continue
        size = path.stat().st_size
        path.unlink()
        removed += 1
        reclaimed += size
    return {"removedFiles": removed, "reclaimedBytes": reclaimed}


def selected_label_from_status(status: dict[str, Any]) -> str | None:
    stages = status.get("stages") if isinstance(status.get("stages"), dict) else {}
    for key in ("completed", "evaluation", "finalizing"):
        stage = stages.get(key) if isinstance(stages.get(key), dict) else {}
        epoch = stage.get("selectedEpoch") or (stage.get("details") or {}).get("selectedEpoch")
        if epoch:
            return f"e{int(epoch)}"
    details = status.get("details") if isinstance(status.get("details"), dict) else {}
    if details.get("selectedEpoch"):
        return f"e{int(details['selectedEpoch'])}"
    return None


def _remove_path(path: Path) -> tuple[int, int]:
    removed = 0
    reclaimed = 0
    if path.is_file():
        reclaimed = path.stat().st_size
        path.unlink()
        return 1, reclaimed
    if not path.is_dir():
        return 0, 0
    for child in path.rglob("*"):
        if child.is_file():
            reclaimed += child.stat().st_size
            removed += 1
    shutil.rmtree(path, ignore_errors=True)
    return removed, reclaimed


def prune_completed_job(job_root: Path, selected_label: str | None = None) -> dict[str, Any]:
    """Keep only status.json and the winning evaluation sample after success."""
    removed = 0
    reclaimed = 0
    keep_eval = {f"{selected_label}.wav", f"{selected_label}.json"} if selected_label else set()
    if not job_root.is_dir():
        return {"removedFiles": 0, "reclaimedBytes": 0, "keptEvaluation": selected_label}
    for child in list(job_root.iterdir()):
        if child.name in {".pipeline.lock", "status.json"}:
            continue
        if child.name == "evaluation" and child.is_dir() and keep_eval:
            for item in list(child.iterdir()):
                if item.name in keep_eval:
                    continue
                file_removed, file_reclaimed = _remove_path(item)
                removed += file_removed
                reclaimed += file_reclaimed
            continue
        file_removed, file_reclaimed = _remove_path(child)
        removed += file_removed
        reclaimed += file_reclaimed
    return {"removedFiles": removed, "reclaimedBytes": reclaimed, "keptEvaluation": selected_label}


def prune_other_completed_jobs(current_voice_id: str) -> None:
    if not JOBS_ROOT.is_dir():
        return
    for folder in JOBS_ROOT.iterdir():
        if not folder.is_dir() or folder.name == current_voice_id:
            continue
        status_path = folder / "status.json"
        if not status_path.is_file():
            continue
        try:
            status = read_json(status_path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if status.get("state") != "completed":
            continue
        prune_completed_job(folder, selected_label_from_status(status))


def clear_job_for_force(job_root: Path) -> None:
    for child in job_root.iterdir():
        if child.name == ".pipeline.lock":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    voice_dir, voice_json, job_root = safe_voice_paths(args.voice_id)
    with job_lock(job_root), gpu_lock():
        prune_other_completed_jobs(args.voice_id)
        recover_evaluation_sandbox(job_root)
        if args.force:
            clear_job_for_force(job_root)
        voice = read_json(voice_json)
        status = Status(job_root / "status.json", args.voice_id, str(voice.get("name") or args.voice_id))
        configured_weight = Path(str(voice.get("vitsWeightsPath") or ""))
        if (
            not args.force
            and status.data.get("state") == "completed"
            and configured_weight.is_file()
        ):
            completed = status.data.get("stages", {}).get("completed", {})
            return {
                "voiceId": args.voice_id,
                "selectedEpoch": completed.get("selectedEpoch"),
                "selectedCheckpoint": completed.get("selectedCheckpoint"),
                "vitsWeightsPath": str(configured_weight),
                "fineTune": voice.get("fineTune") or {},
                "elapsedSeconds": 0.0,
                "alreadyCompleted": True,
            }
        started = time.monotonic()
        layout = WorkLayout(
            root=job_root,
            speaker=args.voice_id,
            experiment_name=f"{args.voice_id}_v2pp",
        )
        try:
            status.update("initializing", message="Validating voice and local model environment")
            source = resolve_source(voice, voice_dir)
            source_hash = sha256(source)
            prior_source_hash = status.data.get("sourceSha256")
            if prior_source_hash and prior_source_hash != source_hash:
                raise RuntimeError("The source audio changed; rerun with --force to rebuild the dataset")
            status.data.update({"sourcePath": str(source), "sourceSha256": source_hash})
            atomic_write_json(status.path, status.data)
            if not check_environment(
                require_discriminator=True,
                require_dataset=False,
                require_free_vram=False,
                minimum_free_vram=args.min_free_vram,
                layout=layout,
            ):
                raise RuntimeError("Local GPT-SoVITS environment preflight failed")
            status.update("initializing", state="completed", message="Environment is ready")

            if layout.annotation.is_file() and layout.audit.is_file():
                status.update("dataset", state="completed", message="Reusing prepared dataset")
            else:
                clear_partial_dataset(layout)
                status.update("dataset", message="Slicing source audio and running SenseVoice transcription")
                with status_heartbeat(status, "dataset"):
                    prepare_dataset(source, layout)
                status.update("dataset", state="completed", message="Dataset prepared")
            dataset = dataset_summary(layout)
            if dataset["segments"] < 3:
                raise RuntimeError("Fewer than three accepted speech segments are available")
            status.data["dataset"] = dataset
            atomic_write_json(status.path, status.data)

            if feature_set_ready(layout):
                status.update("features", state="completed", message="Reusing aligned training features")
            else:
                clear_partial_features(layout)
                status.update("features", message="Extracting text, HuBERT, WAV and speaker features")
                with status_heartbeat(status, "features"):
                    prepare_features(args.feature_min_free_vram, layout)
                status.update("features", state="completed", message="Training features are ready")

            config_path = write_training_config(
                job_root / "train_config.json",
                layout,
                epochs=8,
            )
            candidates = discover_candidates(layout)
            if {item.epoch for item in candidates} != {2, 4, 6, 8}:
                status.update("training", message="Training SoVITS decoder for 8 epochs")
                with status_heartbeat(
                    status,
                    "training",
                    train_log=layout.experiment / "train.log",
                ):
                    train_sovits(config_path, args.min_free_vram, layout)
                candidates = discover_candidates(layout)
                status.update("training", state="completed", message="Eight training epochs completed")
            else:
                status.update("training", state="completed", message="Reusing existing epoch checkpoints")

            epochs = {item.epoch for item in candidates}
            missing = sorted({2, 4, 6, 8} - epochs)
            if missing:
                raise RuntimeError(f"Training did not produce candidate epochs: {missing}")
            status.update(
                "candidates",
                state="completed",
                message="Found e2, e4, e6 and e8 candidates",
                details={
                    "candidates": [
                        {"epoch": item.epoch, "step": item.step, "path": str(item.path)}
                        for item in candidates
                    ]
                },
            )

            if args.skip_evaluation:
                if args.select_epoch is None:
                    raise ValueError("--skip-evaluation requires an explicit --select-epoch")
                selected = next(item for item in candidates if item.epoch == args.select_epoch)
                evaluations: list[dict[str, Any]] = []
                status.update(
                    "evaluation",
                    state="skipped",
                    progress=94,
                    message=f"Evaluation skipped; explicitly selected {selected.label}",
                )
            else:
                status.update("evaluation", progress=80, message="Starting automatic candidate evaluation")
                with status_heartbeat(status, "evaluation"):
                    selected, evaluations = evaluate_candidates(
                        candidates,
                        voice_id=args.voice_id,
                        voice=voice,
                        job_root=job_root,
                        worker_url=args.worker_url,
                        evaluation_text=args.evaluation_text,
                        spawn_worker=not args.no_spawn_worker,
                        worker_startup_timeout=args.worker_startup_timeout,
                        status=status,
                    )
                status.update(
                    "evaluation",
                    state="completed",
                    progress=95,
                    message=f"Selected {selected.label} from {len(evaluations)} successful candidates",
                    details={"selectedEpoch": selected.epoch, "results": evaluations},
                )

            status.update("finalizing", message=f"Installing selected {selected.label} decoder")
            final_weight, updated_voice = finalize_voice(
                selected,
                evaluations,
                voice_dir=voice_dir,
                voice_json=voice_json,
                voice=voice,
                dataset=dataset,
                job_root=job_root,
            )
            status.update("finalizing", state="completed", message=f"Installed {final_weight.name}")
            status.update("cleanup", message="Removing intermediate training artifacts")
            checkpoint_cleanup = clean_large_checkpoints(layout, final_weight)
            cleanup = prune_completed_job(job_root, selected.label)
            cleanup = {
                **checkpoint_cleanup,
                "removedFiles": checkpoint_cleanup["removedFiles"] + cleanup["removedFiles"],
                "reclaimedBytes": checkpoint_cleanup["reclaimedBytes"] + cleanup["reclaimedBytes"],
                "keptEvaluation": selected.label,
            }
            status.update(
                "cleanup",
                state="completed",
                message=f"只保留最终选用的 {selected.label}，已清理 {cleanup['removedFiles']} 个中间文件",
                details=cleanup,
            )
            result = {
                "voiceId": args.voice_id,
                "selectedEpoch": selected.epoch,
                "selectedCheckpoint": f"{selected.label}_s{selected.step}",
                "vitsWeightsPath": str(final_weight),
                "fineTune": updated_voice["fineTune"],
                "elapsedSeconds": round(time.monotonic() - started, 1),
                "cleanup": cleanup,
            }
            status.update("completed", state="completed", message="Voice fine-tuning pipeline completed", details=result)
            return result
        except Exception as exc:
            status.update(
                "failed",
                state="failed",
                message=f"{type(exc).__name__}: {exc}",
                details={"errorType": type(exc).__name__, "elapsedSeconds": round(time.monotonic() - started, 1)},
            )
            raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run or resume the complete pipeline for one voice")
    run.add_argument("--voice-id", required=True)
    run.add_argument("--worker-url", default="http://127.0.0.1:4182")
    run.add_argument("--evaluation-text", default=DEFAULT_EVALUATION_TEXT)
    # RTX 3060 Laptop 6 GB：Windows 桌面合成后常见空闲约 4.4 GB。
    # 旧门槛 4500 MiB 会把 4413 这种完全够用的情况误判失败。
    run.add_argument("--min-free-vram", type=int, default=4_000)
    run.add_argument("--feature-min-free-vram", type=int, default=3_800)
    run.add_argument("--worker-startup-timeout", type=int, default=240)
    run.add_argument("--no-spawn-worker", action="store_true")
    run.add_argument("--skip-evaluation", action="store_true")
    run.add_argument("--select-epoch", type=int, choices=(2, 4, 6, 8))
    run.add_argument("--force", action="store_true", help="Rebuild only this voice's job directory")

    status = subparsers.add_parser("status", help="Print one voice's machine-readable status")
    status.add_argument("--voice-id", required=True)

    check = subparsers.add_parser("check", help="Read-only local environment and voice preflight")
    check.add_argument("--voice-id", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "status":
        _voice_dir, _voice_json, job_root = safe_voice_paths(args.voice_id)
        status_path = job_root / "status.json"
        value = read_json(status_path) if status_path.is_file() else {"voiceId": args.voice_id, "state": "not_started"}
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return 0
    if args.command == "check":
        voice_dir, voice_json, job_root = safe_voice_paths(args.voice_id)
        voice = read_json(voice_json)
        source = resolve_source(voice, voice_dir)
        layout = WorkLayout(job_root, speaker=args.voice_id, experiment_name=f"{args.voice_id}_v2pp")
        ok = check_environment(
            require_discriminator=True,
            require_dataset=False,
            require_free_vram=False,
            minimum_free_vram=0,
            layout=layout,
        )
        print(f"[{'OK' if source.is_file() else 'FAIL'}] Voice source: {source}")
        return 0 if ok else 1
    if args.command == "run":
        result = run_pipeline(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
