"""
sources/status.py
---------------------------------------------------------------------
Source Enum Statuses and Types for Noesis Source Intelligence.
---------------------------------------------------------------------
"""

from enum import Enum


class SourceStatus(str, Enum):
    CREATED = "CREATED"
    PROCESSING = "PROCESSING"
    READY = "READY"
    FAILED = "FAILED"


class SourceType(str, Enum):
    PDF = "pdf"
    WEB = "web"
    YOUTUBE = "youtube"
    AUDIO = "audio"
    TEXT = "text"
