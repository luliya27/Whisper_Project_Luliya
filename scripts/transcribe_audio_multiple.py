import argparse
from datetime import datetime
from pathlib import Path

from faster_whisper import WhisperModel


SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus"}


def transcribe_audio_file(audio_path: Path, model: WhisperModel, output_dir: Path, language: str | None = None) -> None:
    print(f"Processing: {audio_path}")
    try:
        segments, info = model.transcribe(str(audio_path), beam_size=5, language=language, vad_filter=True)
    except KeyboardInterrupt:
        print(f"\nInterrupted while transcribing: {audio_path}")
        raise

    lines = []
    for segment in segments:
        lines.append(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")

    transcript = "\n".join(lines)
    # 保存帶有時間戳記的記錄，以避免覆蓋。
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"{audio_path.stem}_{timestamp}.txt"
    out_path.write_text(transcript, encoding="utf-8")
    print(f"Saved transcript: {out_path}")
    print(f"Detected language: {info.language}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch transcribe audio files with faster-whisper")
    parser.add_argument("input_dir", help="Folder containing audio files")
    parser.add_argument("--output-dir", default="outputs", help="Folder to save transcript text files")
    # 使用的 Whisper 模型大小
    parser.add_argument("--model-size", default="base", help="Whisper model size (tiny, base, small, medium, large-v2, large-v3)")
    parser.add_argument("--device", default="cpu", help="Device: cpu or cuda")
    parser.add_argument("--compute-type", default="int8", help="Compute type for the model")
    parser.add_argument("--language", default=None, help="Optional language code, example: zh or en")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 初始化 Whisper 模型
    model = WhisperModel(args.model_size, device=args.device, compute_type=args.compute_type)

    audio_files = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    if not audio_files:
        print(f"No supported audio files found in: {input_dir}")
        raise SystemExit(1)

    # 批量處理音頻文件
    for audio_file in sorted(audio_files):
        try:
            transcribe_audio_file(audio_file, model, output_dir, language=args.language)
        # 處理鍵盤中斷，以便在批次期間優雅退出
        except KeyboardInterrupt:
            print("\nBatch transcription interrupted by user. Stopping early.")
            break
