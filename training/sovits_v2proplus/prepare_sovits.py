#!/usr/bin/env python3
"""Prepare a local GPT-SoVITS v2ProPlus SoVITS-only fine-tune dataset.

Nothing runs at import time. Use the explicit subcommands documented in README.md.
The script deliberately does not download weights or start training.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Iterable


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
ENGINE_ROOT = PROJECT_ROOT / "engines" / "GPT-SoVITS"
GPT_ROOT = ENGINE_ROOT / "GPT_SoVITS"
FFMPEG_ROOT = PROJECT_ROOT / ".tools" / "ffmpeg"
WORK_ROOT = HERE / "work"


@dataclass(frozen=True)
class WorkLayout:
    """All mutable paths for one isolated SoVITS training job."""

    root: Path
    speaker: str = "voice"
    experiment_name: str = "voice_v2pp"
    annotation_filename: str = "training.list"

    @property
    def clips(self) -> Path:
        return self.root / "clips"

    @property
    def annotation(self) -> Path:
        return self.root / self.annotation_filename

    @property
    def audit(self) -> Path:
        return self.root / "asr_audit.csv"

    @property
    def experiment(self) -> Path:
        return self.root / "experiment"

    @property
    def feature_manifest(self) -> Path:
        return self.experiment / ".source-list.sha256"

    @property
    def weights(self) -> Path:
        return self.root / "weights"


DEFAULT_LAYOUT = WorkLayout(
    root=WORK_ROOT,
    speaker="female_archer",
    experiment_name="female_archer_v2pp",
    annotation_filename="female_archer.list",
)

# Backwards-compatible aliases for the original manually operated commands.
CLIPS_ROOT = DEFAULT_LAYOUT.clips
LIST_PATH = DEFAULT_LAYOUT.annotation
AUDIT_PATH = DEFAULT_LAYOUT.audit
EXP_ROOT = DEFAULT_LAYOUT.experiment
FEATURE_LIST_SHA_PATH = DEFAULT_LAYOUT.feature_manifest

DEFAULT_SOURCE = Path(r"D:\桌面\女射手座.mp3")
ASR_MODEL = ENGINE_ROOT / "tools" / "asr" / "models" / "SenseVoiceSmall"
BERT_MODEL = GPT_ROOT / "pretrained_models" / "chinese-roberta-wwm-ext-large"
HUBERT_MODEL = GPT_ROOT / "pretrained_models" / "chinese-hubert-base"
G2PW_MODEL = GPT_ROOT / "text" / "G2PWModel"
SV_MODEL = GPT_ROOT / "pretrained_models" / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt"
S2_GENERATOR = GPT_ROOT / "pretrained_models" / "v2Pro" / "s2Gv2ProPlus.pth"
S2_DISCRIMINATOR = GPT_ROOT / "pretrained_models" / "v2Pro" / "s2Dv2ProPlus.pth"

if FFMPEG_ROOT.is_dir():
    os.environ["PATH"] = f"{FFMPEG_ROOT}{os.pathsep}{os.environ.get('PATH', '')}"

EXPECTED_FILES = {
    S2_GENERATOR: (
        200_125_741,
        "d42a22bbbf65fb2bbdd45ad6a66841156977db45c7aabe0a6992ff378d9c7d3b",
    ),
    S2_DISCRIMINATOR: (
        126_432_639,
        "635cd84bf6f7f9b8d41c88c7106f81d782c794c61f931845214ea037b0c5bef2",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def free_vram_mib() -> int | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return int(result.stdout.strip().splitlines()[0])
    except (OSError, ValueError, subprocess.CalledProcessError, IndexError):
        return None


def _release_gpu_memory() -> None:
    # 不要在这里 import torch：一旦父进程创建 CUDA context，
    # 6GB 卡上会立刻吃掉几百 MiB，反而让预检更紧。
    gc.collect()


def wait_for_free_vram(minimum_free_vram: int, attempts: int = 5) -> int | None:
    """Give subprocesses a moment to release VRAM before the hard preflight."""
    _release_gpu_memory()
    free = free_vram_mib()
    for _ in range(max(1, attempts)):
        if free is not None and free >= minimum_free_vram:
            return free
        time.sleep(1.5)
        _release_gpu_memory()
        free = free_vram_mib()
    return free


def count_feature_files(folder: Path) -> int:
    return len(list(folder.glob("*.pt"))) if folder.exists() else 0


def text_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_environment(
    *,
    require_discriminator: bool,
    require_dataset: bool,
    require_free_vram: bool,
    minimum_free_vram: int,
    layout: WorkLayout = DEFAULT_LAYOUT,
) -> bool:
    checks: list[tuple[str, bool, str]] = []
    checks.append(("Python 3.10 runtime", sys.version_info[:2] == (3, 10), sys.executable))
    checks.append(("GPT-SoVITS source", (GPT_ROOT / "s2_train.py").is_file(), str(GPT_ROOT)))
    checks.append(("Local SenseVoice", (ASR_MODEL / "model.pt").is_file(), str(ASR_MODEL)))
    checks.append(("CN-HuBERT", (HUBERT_MODEL / "pytorch_model.bin").is_file(), str(HUBERT_MODEL)))
    checks.append(("Chinese RoBERTa", (BERT_MODEL / "pytorch_model.bin").is_file(), str(BERT_MODEL)))
    checks.append(("G2PW Chinese phoneme model", (G2PW_MODEL / "g2pW.onnx").is_file(), str(G2PW_MODEL)))
    checks.append(("ERes2Net speaker model", SV_MODEL.is_file(), str(SV_MODEL)))

    for path, (expected_size, expected_hash) in EXPECTED_FILES.items():
        exists = path.is_file()
        good = exists and path.stat().st_size == expected_size
        detail = f"{path} ({path.stat().st_size if exists else 0}/{expected_size} bytes)"
        if good:
            actual_hash = sha256(path)
            good = actual_hash.lower() == expected_hash
            detail += f" sha256={actual_hash}"
        label = "v2ProPlus generator" if path == S2_GENERATOR else "v2ProPlus discriminator"
        if path == S2_DISCRIMINATOR and not require_discriminator and not exists:
            print(f"[MISSING, allowed for data prep] {label}: {detail}")
        else:
            checks.append((label, good, detail))

    if require_dataset:
        list_ready = layout.annotation.is_file() and layout.annotation.stat().st_size > 0
        text_ready = (layout.experiment / "2-name2text.txt").is_file()
        hubert_count = count_feature_files(layout.experiment / "4-cnhubert")
        wav_dir = layout.experiment / "5-wav32k"
        wav_count = len(list(wav_dir.glob("*.wav"))) if wav_dir.exists() else 0
        sv_count = count_feature_files(layout.experiment / "7-sv_cn")
        manifest_matches = (
            list_ready
            and layout.feature_manifest.is_file()
            and layout.feature_manifest.read_text(encoding="ascii").strip()
            == text_sha256(layout.annotation)
        )
        checks.extend(
            [
                ("Training annotation", list_ready, str(layout.annotation)),
                ("Text/phone features", text_ready, str(layout.experiment / "2-name2text.txt")),
                ("CN-HuBERT features", hubert_count > 1, f"{hubert_count} files"),
                ("32 kHz training WAV", wav_count > 1, f"{wav_count} files"),
                ("Speaker embeddings", sv_count > 1, f"{sv_count} files"),
                ("Annotation/feature manifest", manifest_matches, str(layout.feature_manifest)),
            ]
        )

    if require_free_vram:
        free = free_vram_mib()
        checks.append(
            (
                "Free GPU memory",
                free is not None and free >= minimum_free_vram,
                f"{free if free is not None else 'unknown'} MiB; need >= {minimum_free_vram} MiB",
            )
        )

    ok = True
    for label, passed, detail in checks:
        ok = ok and passed
        print(f"[{'OK' if passed else 'FAIL'}] {label}: {detail}")
    return ok


def clean_transcript(raw: str) -> tuple[str, str]:
    tags = re.findall(r"<\|([^|]+)\|>", raw or "")
    text = re.sub(r"<\|[^|]+\|>", "", raw or "")
    text = re.sub(r"\s+", "", text).strip("，。！？,.!? ")
    content_type = next((tag for tag in tags if tag in {"Speech", "Music", "Noise"}), "")
    return text, content_type


def content_units(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text))


def normalize_clip(audio):
    import numpy as np

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= 1e-7:
        return audio.astype(np.float32)
    # This matches the official slicer normalization: half normalized, half original.
    normalized = (audio / peak * (0.95 * 0.5)) + (audio * 0.5)
    return np.clip(normalized, -1.0, 1.0).astype(np.float32)


def clip_metrics(audio, sample_rate: int) -> tuple[float, float, float]:
    import numpy as np

    duration = len(audio) / sample_rate
    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    rms_db = 20.0 * float(np.log10(max(rms, 1e-7)))
    clipping = float(np.mean(np.abs(audio) >= 0.995)) if audio.size else 0.0
    return duration, rms_db, clipping


def split_long_chunk(audio, sample_rate: int, max_seconds: float = 12.0) -> Iterable:
    """Recursively split long clips only at a clearly quiet internal valley."""
    import numpy as np

    duration = len(audio) / sample_rate
    if duration <= max_seconds:
        yield audio
        return

    frame_length = max(1, int(sample_rate * 0.06))
    hop_length = max(1, int(sample_rate * 0.01))
    starts = np.arange(0, max(1, len(audio) - frame_length + 1), hop_length)
    rms = np.asarray(
        [float(np.sqrt(np.mean(np.square(audio[start : start + frame_length])))) for start in starts]
    )
    positions = starts / sample_rate
    lower = max(3.0, duration * 0.33)
    upper = min(max_seconds, duration - 3.0)
    candidates = np.flatnonzero((positions >= lower) & (positions <= upper))
    if not candidates.size:
        yield audio
        return

    best = int(candidates[np.argmin(rms[candidates])])
    valley = float(rms[best])
    median = float(np.median(rms))
    valley_db = 20.0 * float(np.log10(max(valley, 1e-7)))
    if valley_db > -38.0 and valley > median * 0.25:
        # A forced cut inside continuous speech would invalidate both transcripts.
        yield audio
        return

    split_sample = int(starts[best] + frame_length // 2)
    for piece in (audio[:split_sample], audio[split_sample:]):
        yield from split_long_chunk(piece, sample_rate, max_seconds=max_seconds)


def iter_training_chunks(audio, sample_rate: int) -> Iterable:
    """Use the official silence slicer and avoid forced mid-word cuts."""
    sys.path.insert(0, str(ENGINE_ROOT))
    from tools.slicer2 import Slicer

    slicer = Slicer(
        sr=sample_rate,
        threshold=-38.0,
        min_length=2_500,
        min_interval=220,
        hop_size=10,
        max_sil_kept=180,
    )
    for chunk, _start, _end in slicer.slice(audio):
        # The official trainer accepts 0.6-54 seconds. Do not split inside a word
        # just to hit an arbitrary duration target. Long clips are split only at
        # a strong internal energy valley.
        for piece in split_long_chunk(chunk, sample_rate):
            if 1.2 <= len(piece) / sample_rate <= 54.0:
                yield normalize_clip(piece)


def load_local_asr():
    import sentencepiece as spm
    from funasr.tokenizer.sentencepiece_tokenizer import SentencepiecesTokenizer

    def build_sentencepiece(tokenizer) -> None:
        if tokenizer.sp is None:
            tokenizer.sp = spm.SentencePieceProcessor()
            tokenizer.sp.LoadFromSerializedProto(Path(tokenizer.bpemodel).read_bytes())

    # SentencePiece cannot open this project's Chinese Windows path directly.
    SentencepiecesTokenizer._build_sentence_piece_processor = build_sentencepiece
    from funasr import AutoModel

    return AutoModel(model=str(ASR_MODEL), device="cpu", disable_update=True)


def prepare_dataset(source: Path, layout: WorkLayout = DEFAULT_LAYOUT) -> None:
    import librosa
    import numpy as np
    import soundfile as sf

    if not source.is_file():
        raise FileNotFoundError(source)
    if layout.annotation.exists() or any(layout.clips.glob("clip_*.wav")):
        raise RuntimeError(
            f"Refusing to overwrite an existing dataset under {layout.root}. "
            "Move that directory aside before rebuilding."
        )

    layout.root.mkdir(parents=True, exist_ok=True)
    layout.clips.mkdir(parents=True, exist_ok=True)
    audio, sample_rate = librosa.load(str(source), sr=32_000, mono=True)
    audio = np.asarray(audio, dtype=np.float32)
    chunks = list(iter_training_chunks(audio, sample_rate))
    if len(chunks) < 3:
        raise RuntimeError(f"Only {len(chunks)} usable clips were found; at least 3 are required.")

    model = load_local_asr()
    rows: list[dict[str, object]] = []
    annotations: list[str] = []
    try:
        for index, chunk in enumerate(chunks, start=1):
            clip_path = layout.clips / f"clip_{index:03d}.wav"
            sf.write(clip_path, chunk, sample_rate, subtype="PCM_16")
            duration, rms_db, clipping = clip_metrics(chunk, sample_rate)
            result = model.generate(
                input=str(clip_path),
                cache={},
                language="zh",
                use_itn=True,
                batch_size_s=30,
            )
            raw = str(result[0].get("text") or "") if result else ""
            text, content_type = clean_transcript(raw)

            reasons: list[str] = []
            if content_type in {"Music", "Noise"}:
                reasons.append(content_type)
            if content_units(text) < 2:
                reasons.append("too little recognized speech")
            if rms_db < -38.0:
                reasons.append("too quiet")
            if clipping > 0.01:
                reasons.append("clipping")
            accepted = not reasons
            if accepted:
                annotations.append(f"{clip_path.resolve()}|{layout.speaker}|zh|{text}")

            rows.append(
                {
                    "file": clip_path.name,
                    "duration_seconds": round(duration, 3),
                    "rms_db": round(rms_db, 2),
                    "clipping_percent": round(clipping * 100.0, 3),
                    "content_type": content_type or "unknown",
                    "accepted": "yes" if accepted else "no",
                    "reason": "; ".join(reasons),
                    "transcript": text,
                }
            )
    finally:
        del model
        gc.collect()

    if len(annotations) < 3:
        raise RuntimeError(f"ASR accepted only {len(annotations)} clips; do not train this dataset.")
    layout.annotation.write_text("\n".join(annotations) + "\n", encoding="utf-8")
    with layout.audit.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Prepared {len(annotations)}/{len(rows)} clips")
    print(f"Annotation: {layout.annotation}")
    print(f"ASR audit: {layout.audit}")


def run_official(
    script: str,
    environment: dict[str, str],
    arguments: list[str] | None = None,
) -> None:
    env = os.environ.copy()
    env.update(environment)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    python_paths = [str(GPT_ROOT), str(ENGINE_ROOT)]
    if env.get("PYTHONPATH"):
        python_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    # The bundled Windows Python uses an embedded-path layout and ignores
    # PYTHONPATH. Bootstrap runpy with explicit source roots instead.
    bootstrap = (
        "import runpy,sys;"
        f"sys.path[:0]=[{str(GPT_ROOT)!r},{str(ENGINE_ROOT)!r}];"
        "path=sys.argv[1];sys.argv=sys.argv[1:];"
        "runpy.run_path(path,run_name='__main__')"
    )
    command = [
        sys.executable,
        "-s",
        "-c",
        bootstrap,
        str(ENGINE_ROOT / script),
        *(arguments or []),
    ]
    print("Running:", " ".join(command))
    subprocess.run(command, cwd=ENGINE_ROOT, env=env, check=True)


def merge_single_part(part_path: Path, final_path: Path) -> None:
    if not part_path.is_file() or part_path.stat().st_size == 0:
        raise RuntimeError(f"Expected feature file was not produced: {part_path}")
    final_path.write_text(part_path.read_text(encoding="utf-8"), encoding="utf-8")
    part_path.unlink()


def prepare_features(
    minimum_free_vram: int,
    layout: WorkLayout = DEFAULT_LAYOUT,
) -> None:
    if not layout.annotation.is_file():
        raise FileNotFoundError(f"Run the dataset stage first: {layout.annotation}")
    free = wait_for_free_vram(minimum_free_vram)
    if free is None or free < minimum_free_vram:
        raise RuntimeError(
            f"显卡空闲显存不足（当前 {free if free is not None else '未知'} MiB，"
            f"特征提取需要至少 {minimum_free_vram} MiB）。请关闭配音窗口或其他占显卡的程序后重试。"
        )

    current_list_sha = text_sha256(layout.annotation)
    feature_paths = [
        layout.experiment / "2-name2text.txt",
        layout.experiment / "3-bert",
        layout.experiment / "4-cnhubert",
        layout.experiment / "5-wav32k",
        layout.experiment / "7-sv_cn",
    ]
    existing_artifacts = [path for path in feature_paths if path.exists()]
    if existing_artifacts:
        previous_sha = (
            layout.feature_manifest.read_text(encoding="ascii").strip()
            if layout.feature_manifest.is_file()
            else ""
        )
        if previous_sha != current_list_sha:
            raise RuntimeError(
                "The annotation changed after features were generated. Move "
                f"{layout.experiment} aside and run the feature stage again; "
                "mixing old BERT features is unsafe."
            )

    layout.experiment.mkdir(parents=True, exist_ok=True)
    common = {
        "inp_text": str(layout.annotation),
        "inp_wav_dir": str(layout.clips),
        "exp_name": layout.experiment_name,
        "opt_dir": str(layout.experiment),
        "i_part": "0",
        "all_parts": "1",
        "_CUDA_VISIBLE_DEVICES": "0",
        "is_half": "True",
        "version": "v2ProPlus",
    }

    run_official(
        "GPT_SoVITS/prepare_datasets/1-get-text.py",
        {**common, "bert_pretrained_dir": str(BERT_MODEL)},
    )
    merge_single_part(
        layout.experiment / "2-name2text-0.txt",
        layout.experiment / "2-name2text.txt",
    )

    run_official(
        "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py",
        {**common, "cnhubert_base_dir": str(HUBERT_MODEL)},
    )
    run_official(
        "GPT_SoVITS/prepare_datasets/2-get-sv.py",
        {**common, "sv_path": str(SV_MODEL)},
    )

    text_count = sum(
        1
        for line in (layout.experiment / "2-name2text.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    )
    hubert_count = count_feature_files(layout.experiment / "4-cnhubert")
    wav_count = len(list((layout.experiment / "5-wav32k").glob("*.wav")))
    sv_count = count_feature_files(layout.experiment / "7-sv_cn")
    print(f"Feature counts: text={text_count}, hubert={hubert_count}, wav={wav_count}, sv={sv_count}")
    if min(text_count, hubert_count, wav_count, sv_count) < 3:
        raise RuntimeError("Feature extraction produced too few aligned samples; do not train.")
    layout.feature_manifest.write_text(current_list_sha + "\n", encoding="ascii")


def write_training_config(
    destination: Path,
    layout: WorkLayout,
    *,
    template: Path = HERE / "train_config.json",
    epochs: int = 8,
) -> Path:
    """Materialize an absolute-path config for one isolated job."""
    config = json.loads(template.read_text(encoding="utf-8"))
    config["train"]["epochs"] = int(epochs)
    # RTX 3060 Laptop 6 GB stability profile. 16000 samples is exactly 25
    # frames at the 640-sample hop and lowers activation memory without
    # changing the model architecture or batch size.
    config["train"]["segment_size"] = 16_000
    config["train"]["num_workers"] = 2
    config["train"]["prefetch_factor"] = 2
    config["train"]["persistent_workers"] = False
    config["train"]["optimizer_foreach"] = False
    config["train"]["pretrained_s2G"] = str(S2_GENERATOR.resolve())
    config["train"]["pretrained_s2D"] = str(S2_DISCRIMINATOR.resolve())
    config["data"]["exp_dir"] = str(layout.experiment.resolve())
    config["s2_ckpt_dir"] = str(layout.experiment.resolve())
    config["save_weight_dir"] = str(layout.weights.resolve())
    config["name"] = layout.experiment_name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def train_sovits(
    config: Path,
    minimum_free_vram: int,
    layout: WorkLayout = DEFAULT_LAYOUT,
) -> None:
    free = wait_for_free_vram(minimum_free_vram)
    if not check_environment(
        require_discriminator=True,
        require_dataset=True,
        require_free_vram=True,
        minimum_free_vram=minimum_free_vram,
        layout=layout,
    ):
        if free is not None and free < minimum_free_vram:
            raise RuntimeError(
                f"显卡空闲显存不足（当前 {free} MiB，训练需要至少 {minimum_free_vram} MiB）。"
                "请关闭其他占用显卡的程序后，再点「重新优化」。"
            )
        raise RuntimeError("训练环境检查未通过，请查看训练日志后重试")
    config = config.resolve()
    if not config.is_file():
        raise FileNotFoundError(config)
    layout.weights.mkdir(parents=True, exist_ok=True)
    (layout.experiment / "logs_s2_v2ProPlus").mkdir(parents=True, exist_ok=True)
    run_official(
        "GPT_SoVITS/s2_train.py",
        {},
        ["--config", str(config)],
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check", help="Read-only environment preflight")
    check.add_argument("--require-discriminator", action="store_true")
    check.add_argument("--require-dataset", action="store_true")
    check.add_argument("--require-free-vram", action="store_true")
    check.add_argument("--min-free-vram", type=int, default=4_000)
    check.add_argument("--work-dir", type=Path, default=WORK_ROOT)
    check.add_argument("--speaker", default="female_archer")
    check.add_argument("--experiment-name", default="female_archer_v2pp")

    dataset = subparsers.add_parser("dataset", help="Slice and transcribe the source audio")
    dataset.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    dataset.add_argument("--work-dir", type=Path, default=WORK_ROOT)
    dataset.add_argument("--speaker", default="female_archer")
    dataset.add_argument("--experiment-name", default="female_archer_v2pp")

    features = subparsers.add_parser("features", help="Run official SoVITS feature preparation")
    features.add_argument("--min-free-vram", type=int, default=3_800)
    features.add_argument("--work-dir", type=Path, default=WORK_ROOT)
    features.add_argument("--speaker", default="female_archer")
    features.add_argument("--experiment-name", default="female_archer_v2pp")

    train = subparsers.add_parser("train", help="Run SoVITS-only fine-tuning")
    train.add_argument("--config", type=Path, default=HERE / "train_config.json")
    train.add_argument("--min-free-vram", type=int, default=4_000)
    train.add_argument("--work-dir", type=Path, default=WORK_ROOT)
    train.add_argument("--speaker", default="female_archer")
    train.add_argument("--experiment-name", default="female_archer_v2pp")

    config = subparsers.add_parser("config", help="Write a job-specific training config")
    config.add_argument("--output", type=Path, required=True)
    config.add_argument("--template", type=Path, default=HERE / "train_config.json")
    config.add_argument("--epochs", type=int, default=8)
    config.add_argument("--work-dir", type=Path, required=True)
    config.add_argument("--speaker", default="voice")
    config.add_argument("--experiment-name", default="voice_v2pp")
    return parser


def layout_from_args(args: argparse.Namespace) -> WorkLayout:
    root = Path(args.work_dir).resolve()
    is_legacy_default = root == WORK_ROOT.resolve()
    return WorkLayout(
        root=root,
        speaker=str(args.speaker),
        experiment_name=str(args.experiment_name),
        annotation_filename="female_archer.list" if is_legacy_default else "training.list",
    )


def main() -> int:
    args = build_parser().parse_args()
    layout = layout_from_args(args)
    if args.command == "check":
        return 0 if check_environment(
            require_discriminator=args.require_discriminator,
            require_dataset=args.require_dataset,
            require_free_vram=args.require_free_vram,
            minimum_free_vram=args.min_free_vram,
            layout=layout,
        ) else 1
    if args.command == "dataset":
        prepare_dataset(args.source, layout)
        return 0
    if args.command == "features":
        prepare_features(args.min_free_vram, layout)
        return 0
    if args.command == "train":
        train_sovits(args.config, args.min_free_vram, layout)
        return 0
    if args.command == "config":
        write_training_config(
            args.output,
            layout,
            template=args.template,
            epochs=args.epochs,
        )
        print(args.output.resolve())
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
