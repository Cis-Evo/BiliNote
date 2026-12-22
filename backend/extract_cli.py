#!/usr/bin/env python3
"""BiliNote Termux CLI — 从 B 站链接提取字幕或通过 Gemini Audio 转写文字。"""

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
URL_EXTRACT_RE = re.compile(r"https?://[^\s<>\"'\]）)]+")


def _fmt_ts(sec: float) -> str:
    total = max(0, int(sec))
    m, s = divmod(total, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _extract_first_url(raw: str) -> str:
    m = URL_EXTRACT_RE.search(raw.strip())
    return m.group(0) if m else raw.strip()


def _sanitize_filename(name: str, fallback: str = "bilibili_note") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n]+', "_", name).strip(" .")
    return cleaned[:120] if cleaned else fallback


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(
        description="提取 B 站视频文字内容（优先原生字幕，无字幕自动走音频转写）"
    )
    parser.add_argument("url", help="B 站视频链接或包含链接的分享文本")
    parser.add_argument(
        "--out-dir",
        default="~/storage/downloads",
        help="输出目录（默认 ~/storage/downloads）",
    )
    parser.add_argument("--out-file", default=None, help="显式指定输出文件路径")
    parser.add_argument(
        "--format",
        choices=("txt", "md", "json"),
        default="txt",
        help="输出格式（默认 txt）",
    )
    parser.add_argument(
        "--no-timestamps",
        action="store_true",
        help="不输出 [MM:SS] 时间戳，仅保留正文",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="同时将结果打印到标准输出",
    )
    parser.add_argument(
        "--transcriber",
        default=None,
        help="无字幕时使用的转写器类型（默认读取配置/gemini-audio）",
    )
    args = parser.parse_args()

    orig_cwd = Path.cwd()
    out_file_abs = (
        (orig_cwd / Path(args.out_file).expanduser()).resolve()
        if args.out_file
        else None
    )
    out_dir_abs = (orig_cwd / Path(args.out_dir).expanduser()).resolve()

    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    os.chdir(BACKEND_DIR)
    load_dotenv(BACKEND_DIR / ".env")

    import yt_dlp
    from app.downloaders.base import YDL_RETRY_OPTS
    from app.downloaders.bilibili_downloader import BilibiliDownloader
    from app.services.transcriber_config_manager import TranscriberConfigManager
    from app.transcriber.transcriber_provider import get_transcriber
    from app.utils.url_parser import extract_video_id, normalize_video_url
    from app.validators.video_url_validator import is_supported_video_url

    raw_url = _extract_first_url(args.url)
    url = normalize_video_url(raw_url)
    if not is_supported_video_url(url):
        print(f"错误: 不支持的链接格式: {raw_url}", file=sys.stderr)
        return 1

    video_id = extract_video_id(url, "bilibili") or "bilibili_video"
    tmp_dir = tempfile.mkdtemp(prefix="bili_extract_")

    try:
        dl = BilibiliDownloader()
        ydl_opts = {**YDL_RETRY_OPTS, "quiet": True, "no_warnings": True}
        if getattr(dl, "_cookiefile", None):
            ydl_opts["cookiefile"] = dl._cookiefile
            ydl_opts["http_headers"] = {"Referer": "https://www.bilibili.com"}

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False) or {}
        title = info.get("title") or video_id
        duration = info.get("duration") or 0
        print(f"[info] 标题: {title} | 时长: {duration}s", file=sys.stderr)

        source = "B站原生字幕"
        result = dl.download_subtitles(url, output_dir=tmp_dir)
        if not result or not result.segments:
            ttype = args.transcriber or TranscriberConfigManager().get_transcriber_type()
            print(f"[info] 无可用字幕，切换音频转写 ({ttype})...", file=sys.stderr)
            source = f"音频转写 ({ttype})"
            audio = dl.download(url, output_dir=tmp_dir)
            result = get_transcriber(ttype).transcript(audio.file_path)

        if not result or not result.segments:
            print("错误: 未能提取到任何有效文字内容", file=sys.stderr)
            return 1

        if args.format == "json":
            output_text = json.dumps(
                {
                    "title": title,
                    "url": url,
                    "source": source,
                    "language": result.language,
                    "full_text": result.full_text,
                    "segments": [
                        {"start": s.start, "end": s.end, "text": s.text}
                        for s in result.segments
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n"
        else:
            header = (
                [f"# {title}", "", f"- 链接: {url}", f"- 提取方式: {source}", ""]
                if args.format == "md"
                else [f"标题: {title}", f"链接: {url}", f"提取方式: {source}", ""]
            )
            body = [
                s.text if args.no_timestamps else f"[{_fmt_ts(s.start)}] {s.text}"
                for s in result.segments
            ]
            output_text = "\n".join(header + body) + "\n"

        if out_file_abs:
            target_path = out_file_abs
        else:
            safe_name = _sanitize_filename(title, fallback=video_id)
            target_path = out_dir_abs / f"{safe_name}.{args.format}"

        _atomic_write_text(target_path, output_text)
        print(
            f"[done] 已写入: {target_path} ({len(result.segments)} 段, {len(result.full_text)} 字)",
            file=sys.stderr,
        )

        if args.stdout:
            sys.stdout.write(output_text)

        return 0
    except Exception as exc:
        print(f"错误: 提取失败: {exc}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
