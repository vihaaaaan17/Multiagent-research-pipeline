"""
sources/extractors/youtube_extractor.py
---------------------------------------------------------------------
YouTube Transcript Extractor for Noesis Source Intelligence.
Supports manual and auto-generated transcripts across all API versions.
---------------------------------------------------------------------
"""

import re
import urllib.parse
from typing import Dict, Any, List


def parse_youtube_video_id(url_or_id: str) -> str:
    """Extract 11-character YouTube video ID from various URL formats."""
    clean = url_or_id.strip()
    if len(clean) == 11 and re.match(r"^[a-zA-Z0-9_-]{11}$", clean):
        return clean

    parsed = urllib.parse.urlparse(clean)
    if "youtu.be" in parsed.netloc:
        return parsed.path.lstrip("/")
    if "youtube.com" in parsed.netloc:
        qs = urllib.parse.parse_qs(parsed.query)
        if "v" in qs:
            return qs["v"][0]
        path_parts = [p for p in parsed.path.split("/") if p]
        if path_parts and path_parts[0] in ["embed", "v", "shorts", "live"] and len(path_parts) > 1:
            return path_parts[1]

    raise ValueError(f"Could not extract valid YouTube video ID from: '{url_or_id}'")


def extract_youtube_content(url_or_id: str) -> Dict[str, Any]:
    """
    Extract video title and timestamped transcript segments from a YouTube video.
    Returns dict:
      {
        "video_id": str,
        "title": str,
        "text": str,
        "segments": [{"start": float, "duration": float, "text": str, "timestamp": str}],
        "extraction_method": str
      }
    """
    video_id = parse_youtube_video_id(url_or_id)
    video_title = f"YouTube Video [{video_id}]"

    # Try YouTube OEmbed for real title
    try:
        import requests
        oembed_url = f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json"
        resp = requests.get(oembed_url, timeout=5)
        if resp.status_code == 200:
            video_title = resp.json().get("title", video_title)
    except Exception:
        pass

    segments: List[Dict[str, Any]] = []
    full_text_lines: List[str] = []
    method_used = "youtube_transcript_api"
    fetched = None

    try:
        from youtube_transcript_api import YouTubeTranscriptApi

        # Strategy 1: v1.x API instance method list() -> find_transcript() -> fetch()
        try:
            api = YouTubeTranscriptApi()
            if hasattr(api, "list"):
                t_list = api.list(video_id)
                # Try preferred languages
                try:
                    t_obj = t_list.find_transcript(["en", "en-US", "en-GB", "en-CA", "en-AU"])
                except Exception:
                    # Pick first available transcript if specific language not found
                    avail = list(t_list)
                    t_obj = avail[0] if avail else None

                if t_obj:
                    fetched = t_obj.fetch()
            elif hasattr(api, "fetch"):
                fetched = api.fetch(video_id)
        except Exception:
            pass

        # Strategy 2: Legacy static method fallback
        if fetched is None:
            try:
                if hasattr(YouTubeTranscriptApi, "get_transcript"):
                    fetched = YouTubeTranscriptApi.get_transcript(video_id, languages=["en", "en-US", "en-GB"])
            except Exception:
                pass

        if fetched is not None:
            for item in fetched:
                if isinstance(item, dict):
                    start = float(item.get("start", 0.0))
                    dur = float(item.get("duration", 0.0))
                    t_text = str(item.get("text", "")).strip()
                else:
                    start = float(getattr(item, "start", 0.0))
                    dur = float(getattr(item, "duration", 0.0))
                    t_text = str(getattr(item, "text", "")).strip()

                if t_text:
                    mins = int(start // 60)
                    secs = int(start % 60)
                    time_str = f"{mins:02d}:{secs:02d}"
                    segments.append({"start": start, "duration": dur, "text": t_text, "timestamp": time_str})
                    full_text_lines.append(f"[{time_str}] {t_text}")
        else:
            raise RuntimeError(f"Could not retrieve transcript tracks for YouTube video '{video_id}'")

    except Exception as ex:
        method_used = "fallback_mock_transcript"
        err_str = str(ex)
        if "TranscriptsDisabled" in err_str or "disabled" in err_str.lower():
            reason = "transcripts are disabled by the video owner"
        elif "VideoUnavailable" in err_str or "unavailable" in err_str.lower():
            reason = "the video is unavailable, private, or invalid"
        elif "NoTranscriptFound" in err_str or "no transcript" in err_str.lower():
            reason = "no transcript/subtitle track exists for this video"
        elif "IpBlocked" in err_str or "blocked" in err_str.lower() or "Too Many Requests" in err_str:
            reason = "YouTube is temporarily rate-limiting transcript requests from this IP"
        else:
            reason = f"transcript fetch failed ({ex})"

        full_text_lines.append(
            f"[YouTube Transcript Unavailable] Video ID: {video_id} — {reason}. "
            f"To analyse this video, please copy-paste the transcript or key points manually as a text source."
        )

    full_text = "\n".join(full_text_lines)

    return {
        "video_id": video_id,
        "title": video_title,
        "text": full_text,
        "segments": segments,
        "extraction_method": method_used
    }

