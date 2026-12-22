import base64
import os
import re
import subprocess
import tempfile
from typing import List, Optional, Tuple

import requests

from app.decorators.timeit import timeit
from app.models.transcriber_model import TranscriptResult, TranscriptSegment
from app.services.provider import ProviderService
from app.transcriber.base import Transcriber
from app.utils.logger import get_logger
from events import transcription_finished
from ffmpeg_helper import resolve_ffmpeg_executable

logger = get_logger(__name__)

# 超过 35 分钟自动切片，每片 30 分钟，避开单次输出 token 上限与请求体体积限制
CHUNK_THRESHOLD_SEC = 35 * 60
CHUNK_DURATION_SEC = 30 * 60

_TIMESTAMP_LINE_RE = re.compile(r"^\s*(?:\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]|(\d{1,2}):(\d{2})(?::(\d{2}))?)\s*(.+)$")

TRANSCRIBE_PROMPT = (
    "请将这段音频完整、准确地转写为带时间戳的逐字稿。\n"
    "要求：\n"
    "1. 严格按如下行格式输出，不要任何开场白、总结或额外说明：\n"
    "[MM:SS] 转写文本\n"
    "2. 保持原话完整，合理断句并补充标点，不要概括或跳过后半段。\n"
    "3. 遇到说话人停顿或换气处另起一行标注时间戳。"
)


def _probe_duration_sec(file_path: str) -> float:
    ffmpeg_bin = resolve_ffmpeg_executable() or "ffmpeg"
    ffprobe_bin = ffmpeg_bin[:-6] + "ffprobe" if ffmpeg_bin.endswith("ffmpeg") else "ffprobe"
    try:
        out = subprocess.check_output(
            [
                ffprobe_bin,
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                file_path,
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return float(out)
    except Exception:
        return 0.0


def _transcode_and_split(input_path: str) -> Tuple[List[Tuple[str, float]], List[str]]:
    """把输入音频压为单声道 16kHz 16kbps MP3，长音频按 CHUNK_DURATION_SEC 切片。

    返回 ([(chunk_path, offset_sec), ...], temp_files_to_cleanup)
    """
    ffmpeg_bin = resolve_ffmpeg_executable() or "ffmpeg"
    duration = _probe_duration_sec(input_path)
    temp_files: List[str] = []

    if duration <= 0:
        logger.warning(f"无法探测音频时长，先压制单声道 MP3 再按需切片: {input_path}")
        fd, out_path = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
        temp_files.append(out_path)
        cmd = [
            ffmpeg_bin, "-y", "-i", input_path,
            "-ac", "1", "-ar", "16000", "-b:a", "16k",
            "-vn", out_path,
            "-hide_banner", "-loglevel", "error",
        ]
        subprocess.run(cmd, check=True)
        duration = _probe_duration_sec(out_path)
        if duration <= CHUNK_THRESHOLD_SEC:
            return [(out_path, 0.0)], temp_files
        input_path = out_path

    if duration <= CHUNK_THRESHOLD_SEC:
        fd, out_path = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
        temp_files.append(out_path)
        cmd = [
            ffmpeg_bin, "-y", "-i", input_path,
            "-ac", "1", "-ar", "16000", "-b:a", "16k",
            "-vn", out_path,
            "-hide_banner", "-loglevel", "error",
        ]
        subprocess.run(cmd, check=True)
        return [(out_path, 0.0)], temp_files

    chunks: List[Tuple[str, float]] = []
    start = 0.0
    while start < duration:
        fd, out_path = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
        temp_files.append(out_path)
        cmd = [
            ffmpeg_bin, "-y",
            "-ss", str(start),
            "-t", str(CHUNK_DURATION_SEC),
            "-i", input_path,
            "-ac", "1", "-ar", "16000", "-b:a", "16k",
            "-vn", out_path,
            "-hide_banner", "-loglevel", "error",
        ]
        subprocess.run(cmd, check=True)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            chunks.append((out_path, start))
        start += CHUNK_DURATION_SEC

    return chunks, temp_files


def _parse_gemini_lines(text: str, offset_sec: float, chunk_duration_hint: float) -> List[TranscriptSegment]:
    segments: List[TranscriptSegment] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _TIMESTAMP_LINE_RE.match(line)
        if m:
            if m.group(1) is not None:
                a, b, c = m.group(1), m.group(2), m.group(3)
            else:
                a, b, c = m.group(4), m.group(5), m.group(6)
            if c is not None:
                sec = int(a) * 3600 + int(b) * 60 + int(c)
            else:
                sec = int(a) * 60 + int(b)
            content = m.group(7).strip()
            if content:
                segments.append(TranscriptSegment(start=offset_sec + sec, end=offset_sec + sec + 5.0, text=content))
        else:
            # 没带时间戳的续行并入上一段或独立成段
            if segments:
                segments[-1].text = f"{segments[-1].text} {line}".strip()
            else:
                segments.append(TranscriptSegment(start=offset_sec, end=offset_sec + 5.0, text=line))

    for i in range(len(segments) - 1):
        if segments[i + 1].start > segments[i].start:
            segments[i].end = segments[i + 1].start
    if segments and chunk_duration_hint > 0:
        segments[-1].end = max(segments[-1].start + 1.0, offset_sec + chunk_duration_hint)
    return segments


class GeminiAudioTranscriber(Transcriber):
    """通过 Gemini 原生 v1beta generateContent + inlineData 进行低码率音频转写。"""

    def _resolve_endpoint(self) -> Tuple[str, str, str]:
        base_url = os.getenv("GEMINI_AUDIO_BASE_URL", "").strip()
        api_key = os.getenv("GEMINI_AUDIO_API_KEY", "").strip()
        model = os.getenv("GEMINI_AUDIO_MODEL", "gemini-3.5-flash-lite").strip()

        if not api_key or not base_url:
            # 回退从数据库已配置的 gpg / gemini 供应商读取
            for pid in ("gpg", "gemini"):
                provider = ProviderService.get_provider_by_id(pid)
                if provider and provider.get("api_key"):
                    api_key = api_key or provider["api_key"]
                    if not base_url and provider.get("base_url"):
                        url = provider["base_url"].rstrip("/")
                        if url.endswith("/openai"):
                            url = url[:-len("/openai")]
                        base_url = url
                    break

        if not base_url:
            base_url = "http://192.168.68.234:8888/v1beta"
        base_url = base_url.rstrip("/")

        if not api_key:
            raise RuntimeError(
                "未配置 Gemini 音频转写凭据：请在 .env 设置 GEMINI_AUDIO_API_KEY，"
                "或在供应商配置中填写 gpg/gemini 的 API Key"
            )
        return base_url, api_key, model

    def _call_gemini_audio(self, base_url: str, api_key: str, model: str, mp3_path: str) -> str:
        with open(mp3_path, "rb") as f:
            b64_audio = base64.b64encode(f.read()).decode("ascii")

        endpoint = f"{base_url}/models/{model}:generateContent"
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": TRANSCRIBE_PROMPT},
                        {"inlineData": {"mimeType": "audio/mp3", "data": b64_audio}},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.1},
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        resp = requests.post(endpoint, json=payload, headers=headers, timeout=300)
        if resp.status_code >= 400:
            raise RuntimeError(f"Gemini Audio 请求失败 ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini Audio 未返回候选结果: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()

    @timeit
    def transcript(self, file_path: str) -> TranscriptResult:
        base_url, api_key, model = self._resolve_endpoint()
        logger.info(f"使用 GeminiAudioTranscriber: model={model}, file={file_path}")

        chunks, temp_files = _transcode_and_split(file_path)
        all_segments: List[TranscriptSegment] = []
        raw_texts: List[str] = []

        try:
            for idx, (chunk_path, offset_sec) in enumerate(chunks, 1):
                logger.info(f"Gemini Audio 转写分段 {idx}/{len(chunks)} (offset={offset_sec:.0f}s)")
                text = self._call_gemini_audio(base_url, api_key, model, chunk_path)
                raw_texts.append(text)
                chunk_dur = _probe_duration_sec(chunk_path)
                all_segments.extend(_parse_gemini_lines(text, offset_sec, chunk_dur))
        finally:
            for tmp in temp_files:
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except OSError:
                    pass

        full_text = " ".join(seg.text for seg in all_segments).strip()
        result = TranscriptResult(
            language="zh",
            full_text=full_text,
            segments=all_segments,
            raw={"model": model, "chunks": len(chunks), "raw_texts": raw_texts},
        )
        transcription_finished.send({
            "file_path": file_path,
            "result": result,
        })
        return result
