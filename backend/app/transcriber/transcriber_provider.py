import threading
from enum import Enum

from app.transcriber.bcut import BcutTranscriber
from app.transcriber.gemini_audio import GeminiAudioTranscriber
from app.transcriber.groq import GroqTranscriber
from app.transcriber.kuaishou import KuaishouTranscriber
from app.utils.logger import get_logger

logger = get_logger(__name__)

MLX_WHISPER_AVAILABLE = False


class TranscriberType(str, Enum):
    GEMINI_AUDIO = "gemini-audio"
    BCUT = "bcut"
    KUAISHOU = "kuaishou"
    GROQ = "groq"


logger.info("初始化转录服务提供器")

_transcribers = {
    TranscriberType.GEMINI_AUDIO: None,
    TranscriberType.BCUT: None,
    TranscriberType.KUAISHOU: None,
    TranscriberType.GROQ: None,
}

_transcriber_configs = {key: None for key in _transcribers}
_transcriber_init_lock = threading.Lock()


def _init_transcriber(key: TranscriberType, cls, *args, **kwargs):
    init_config = (args, tuple(sorted(kwargs.items())))
    with _transcriber_init_lock:
        instance = _transcribers[key]
        if instance is None or _transcriber_configs[key] != init_config:
            action = "创建" if instance is None else "按新配置重新创建"
            logger.info(f"{action} {cls.__name__} 实例: {key}")
            new_instance = cls(*args, **kwargs)
            _transcribers[key] = new_instance
            _transcriber_configs[key] = init_config
            logger.info(f"{cls.__name__} 创建成功")
        return _transcribers[key]


def get_gemini_audio_transcriber():
    return _init_transcriber(TranscriberType.GEMINI_AUDIO, GeminiAudioTranscriber)


def get_groq_transcriber():
    return _init_transcriber(TranscriberType.GROQ, GroqTranscriber)


def get_bcut_transcriber():
    return _init_transcriber(TranscriberType.BCUT, BcutTranscriber)


def get_kuaishou_transcriber():
    return _init_transcriber(TranscriberType.KUAISHOU, KuaishouTranscriber)


def get_transcriber(transcriber_type="gemini-audio", model_size=None, device="cuda"):
    """获取指定类型的转录器实例（Termux 轻量版只保留在线/多模态通道）"""
    logger.info(f"请求转录器类型: {transcriber_type}")

    try:
        transcriber_enum = TranscriberType(transcriber_type)
    except ValueError:
        logger.warning(f'未知转录器类型 "{transcriber_type}"，默认使用 gemini-audio')
        transcriber_enum = TranscriberType.GEMINI_AUDIO

    if transcriber_enum == TranscriberType.GEMINI_AUDIO:
        return get_gemini_audio_transcriber()
    if transcriber_enum == TranscriberType.BCUT:
        return get_bcut_transcriber()
    if transcriber_enum == TranscriberType.KUAISHOU:
        return get_kuaishou_transcriber()
    if transcriber_enum == TranscriberType.GROQ:
        return get_groq_transcriber()

    return get_gemini_audio_transcriber()
