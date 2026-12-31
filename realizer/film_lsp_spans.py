"""Frame-level evidence from normal-speed LSP screenings."""

from pydantic import Field

from .film_lsp_baseline import StrictModel


class Span(StrictModel):
    start: int = Field(ge=0)
    stop: int = Field(gt=0)
    evidence: str = Field(pattern=r"\S")


class Screening(StrictModel):
    reviewer: str = Field(pattern=r"\S")
    playback_rate: float = Field(ge=1, le=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def affected_frames(review, digest, frames, categories):
    if review is None:
        return None
    if review.sha256 != digest:
        raise ValueError("review does not match video SHA-256")
    counts = {}
    for key in categories:
        spans = getattr(review, key)
        if spans is None:
            counts[key] = None
            continue
        affected = set()
        for span in spans:
            if not span.start < span.stop <= frames:
                raise ValueError(f"invalid {key} frame range")
            affected.update(range(span.start, span.stop))
        counts[key] = len(affected)
    return counts
