from app.downloaders.bilibili_downloader import BilibiliDownloader
from app.downloaders.local_downloader import LocalDownloader

SUPPORT_PLATFORM_MAP = {
    'bilibili': BilibiliDownloader(),
    'local': LocalDownloader(),
}