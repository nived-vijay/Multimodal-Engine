import base64
import io
import logging
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from moviepy import VideoFileClip
from openai import OpenAI
from PIL import Image

from config import settings
from storage.blob_store import blob_store

logger = logging.getLogger(__name__)


@dataclass
class TimeIndexedMediaChunk:
    content: str
    media_type: str  # 'audio_transcript' | 'video_keyframe'
    start_time: float
    end_time: float
    file_uri: str
    tile_uri: Optional[str] = None
    bounding_box: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ContinuousMediaProcessor:
    """
    Audio & Video Ingestion Engine:
    - Scene-change video keyframe extraction (reduces redundant frame analysis).
    - Timestamped Whisper audio transcription.
    - Decoupled time-indexed chunks for temporal citations and deep-linking.
    """

    def __init__(
        self,
        scene_threshold: Optional[float] = None,
        min_scene_interval: Optional[float] = None,
        vision_model: Optional[str] = None,
        whisper_model: Optional[str] = None,
    ):
        self.scene_threshold = (
            scene_threshold if scene_threshold is not None else settings.media_scene_threshold
        )
        self.min_scene_interval = (
            min_scene_interval if min_scene_interval is not None else settings.media_min_scene_interval
        )
        self.vision_model = vision_model or settings.vision_model
        self.whisper_model = whisper_model or settings.whisper_model
        self.client = OpenAI()

    def process_media(self, file_path: str, file_hash: str) -> List[TimeIndexedMediaChunk]:
        """Ingests video/audio files, returning time-indexed chunks."""
        ext = os.path.splitext(file_path)[1].lower()
        is_video = ext in {".mp4", ".avi", ".mov", ".mkv", ".webm"}

        chunks: List[TimeIndexedMediaChunk] = []
        audio_path = file_path
        video_clip = None

        try:
            if is_video:
                video_clip = VideoFileClip(file_path)
                chunks.extend(self._extract_scene_change_keyframes(video_clip, file_path, file_hash))

                if video_clip.audio is not None:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as audio_temp:
                        audio_path = audio_temp.name
                    video_clip.audio.write_audiofile(audio_path, logger=None)

            if os.path.exists(audio_path):
                chunks.extend(self._transcribe_audio_with_timestamps(audio_path, file_path))
        finally:
            if is_video and audio_path != file_path and os.path.exists(audio_path):
                try:
                    os.remove(audio_path)
                except OSError:
                    pass
            if video_clip is not None:
                video_clip.close()

        return chunks

    def _extract_scene_change_keyframes(
        self, clip: VideoFileClip, file_path: str, file_hash: str
    ) -> List[TimeIndexedMediaChunk]:
        """Detects scene transitions via thumbnail mean-absolute pixel difference."""
        chunks: List[TimeIndexedMediaChunk] = []
        duration = clip.duration

        prev_frame_gray = None
        last_keyframe_time = -self.min_scene_interval
        keyframe_times: List[int] = []

        for t in range(0, int(duration)):
            frame = clip.get_frame(t)
            pil_img = Image.fromarray(frame).convert("L").resize((64, 64))
            frame_arr = np.array(pil_img, dtype=np.float32)

            if prev_frame_gray is None:
                keyframe_times.append(t)
                last_keyframe_time = t
                prev_frame_gray = frame_arr
                continue

            diff = float(np.mean(np.abs(frame_arr - prev_frame_gray)))
            if diff > self.scene_threshold and (t - last_keyframe_time) >= self.min_scene_interval:
                keyframe_times.append(t)
                last_keyframe_time = t
                prev_frame_gray = frame_arr

        logger.info("Detected %d scene keyframes across %.1fs video.", len(keyframe_times), duration)

        for kf_time in keyframe_times:
            frame = clip.get_frame(kf_time)
            img = Image.fromarray(frame)
            img_bytes_io = io.BytesIO()
            img.save(img_bytes_io, format="JPEG", quality=85)
            img_bytes = img_bytes_io.getvalue()

            tile_name = f"keyframes/{file_hash}/kf_{int(kf_time)}s.jpg"
            tile_uri = blob_store.upload_bytes(img_bytes, tile_name, content_type="image/jpeg")

            scene_desc = self._analyze_keyframe(img_bytes, kf_time)
            end_t = min(kf_time + self.min_scene_interval, duration)

            chunks.append(
                TimeIndexedMediaChunk(
                    content=f"[Visual Keyframe at {kf_time:.1f}s]: {scene_desc}",
                    media_type="video_keyframe",
                    start_time=float(kf_time),
                    end_time=float(end_t),
                    file_uri=file_path,
                    tile_uri=tile_uri,
                    bounding_box=[0.0, 0.0, 1.0, 1.0],
                    metadata={"timestamp": kf_time, "tile_uri": tile_uri, "media_type": "video_keyframe"},
                )
            )

        return chunks

    def _analyze_keyframe(self, img_bytes: bytes, timestamp: float) -> str:
        """Uses the configured vision model to extract on-screen text and visual context."""
        b64_img = base64.b64encode(img_bytes).decode("utf-8")
        try:
            resp = self.client.chat.completions.create(
                model=self.vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Extract all visible text and give a concise 1-2 sentence description of this video frame.",
                            },
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                        ],
                    }
                ],
                max_tokens=150,
                temperature=0.1,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.error("Keyframe visual analysis failed at %ss: %s", timestamp, exc)
            return f"Video scene keyframe at {timestamp:.1f}s"

    def _transcribe_audio_with_timestamps(self, audio_path: str, original_uri: str) -> List[TimeIndexedMediaChunk]:
        """Transcribes audio with segment-level timestamps via Whisper."""
        chunks: List[TimeIndexedMediaChunk] = []
        try:
            with open(audio_path, "rb") as f:
                transcription = self.client.audio.transcriptions.create(
                    model=self.whisper_model,
                    file=f,
                    response_format="verbose_json",
                    timestamp_granularities=["segment"],
                )

            segments = getattr(transcription, "segments", []) or []
            for seg in segments:
                text = (seg.get("text", "") if isinstance(seg, dict) else getattr(seg, "text", "")).strip()
                start_t = float(seg.get("start", 0.0) if isinstance(seg, dict) else getattr(seg, "start", 0.0))
                end_t = float(seg.get("end", 0.0) if isinstance(seg, dict) else getattr(seg, "end", 0.0))

                if text:
                    chunks.append(
                        TimeIndexedMediaChunk(
                            content=f"[Audio Segment {start_t:.1f}s - {end_t:.1f}s]: {text}",
                            media_type="audio_transcript",
                            start_time=start_t,
                            end_time=end_t,
                            file_uri=original_uri,
                            metadata={"start_time": start_t, "end_time": end_t, "media_type": "audio_transcript"},
                        )
                    )
        except Exception as exc:
            logger.error("Audio transcription failed for %s: %s", audio_path, exc)

        return chunks
