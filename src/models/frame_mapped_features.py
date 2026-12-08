"""Read native-frame embeddings for an explicitly resampled observation timeline."""

from pathlib import Path

from src.models.inference_cache import ObservationFeatures, video_frames


def source_video(annotations):
    mapping = annotations.get("source_frame_mapping") or {}
    return Path(mapping.get("source_video_path") or annotations.get("original_video_path") or "")


class FrameMappedFeatures(ObservationFeatures):
    """Keep source cache keys and pixel crops; change only frame lookup."""

    def __init__(self, current, mapping):
        self.__dict__.update(current.__dict__)
        self.stride = int(mapping["stride"])
        self.frame_count = int(mapping["frame_count"])
        if self.stride < 1 or self.frame_count < 1:
            raise ValueError("Invalid source frame mapping")
        if self.cache.source.get("sha256") != mapping["source_video_sha256"]:
            raise ValueError("Frame mapping and embedding cache refer to different source bytes")

    def key(self, frame, box):
        if not 0 <= int(frame) < self.frame_count:
            raise ValueError("Frame outside resampled observation timeline")
        return super().key(int(frame) * self.stride, box)


def mapped_images(video, mapping):
    stride = int(mapping["stride"])

    def decode(wanted):
        for frame, image in video_frames(video, {int(f) * stride for f in wanted}):
            yield frame // stride, image

    return decode
