import argparse
from datetime import datetime
from pathlib import Path

from faster_whisper import WhisperModel

# 初始化OpenCC以進行簡體中文到繁體中文的轉換
try:
    from opencc import OpenCC
except ImportError:
    OpenCC = None

# 支持的音頻文件擴展名
# SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus"}
def to_traditional_chinese(text: str) -> str:
    if not text:
        return text
    # 如果OpenCC未安裝，返回原始文本
    if OpenCC is None:
        print("opencc not installed; returning original text")
        return text
    converter = OpenCC("s2t")
    return converter.convert(text)

def build_output_path(audio_path: str, output_path: str | None) -> Path | None:
    if not output_path:
        return None

    output_file = Path(output_path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if output_file.suffix:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file = output_file.with_name(f"{output_file.stem}_{timestamp}{output_file.suffix}")
        return output_file

    output_file.mkdir(parents=True, exist_ok=True)
    return output_file / f"{Path(audio_path).stem}_{timestamp}.txt"


def transcribe_audio(audio_path: str, output_path: str | None = None, model_size: str = "small", device: str = "cpu", compute_type: str = "int8", language: str | None = None) -> str:
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, info = model.transcribe(audio_path, beam_size=5, language=language, vad_filter=True)

    lines = []
    for segment in segments:
        lines.append(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")

    text = "\n".join(lines)
    traditional_text = to_traditional_chinese(text)
    print(traditional_text)
    print(f"\nDetected language: {info.language}")

    if output_path:
        output_file = build_output_path(audio_path, output_path)
        if output_file is not None:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.write_text(traditional_text, encoding="utf-8")
            print(f"Saved transcript to: {output_file}")

    return traditional_text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe an audio file with faster-whisper")
    parser.add_argument("audio", help="Path to the input audio file")
    parser.add_argument("--output", help="Optional path to save the transcript text")
    # 使用的 Whisper 模型大小
    parser.add_argument("--model-size", default="base", help="Whisper model size (tiny, base, small, medium, large-v2, large-v3)")
    parser.add_argument("--device", default="cpu", help="Device: cpu or cuda")
    parser.add_argument("--compute-type", default="int8", help="Compute type for the model")
    parser.add_argument("--language", default=None, help="Optional language code, example: zh or en")
    args = parser.parse_args()
    
    # 調用轉錄函數 
    transcribe_audio(
        audio_path=args.audio,
        output_path=args.output,
        model_size=args.model_size,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language,
    )
