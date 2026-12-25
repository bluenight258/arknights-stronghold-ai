"""Read completion badges relative to the detected opening-strategy grid."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Literal

import cv2
import numpy as np

if TYPE_CHECKING:
    from .vision import StrategyCandidateReading


Badge = Literal["unknown", "none", "gold", "color"]
UNFINISHED = frozenset(("none", "gold"))


def _classify(corner: np.ndarray) -> Badge:
    # The rainbow emblem has a mint crown, a blue right rim and a pale lower
    # left star. Neither a cyan selection bracket nor a bright portrait is one.
    # Normalize the *whole* corner once. Account for a few pixels' variance in
    # the portrait centre without running template matching on the entire image.
    patch = cv2.resize(corner, (30, 30), interpolation=cv2.INTER_AREA)
    # A downscaled recording can wash the blue rim into the green highlight.
    # Compensate for a dim but visible emblem without amplifying dark tile art.
    level = max(cv2.mean(patch[5:25, 5:25])[:3])
    if 65 < level < 190:
        patch = cv2.convertScaleAbs(patch, alpha=min(2.1, 190 / level))
    b, g, r = cv2.split(patch.astype(np.int16))
    gold = (r > 138) & (r - g > 19) & (g > 62) & (g - b > 32)
    if gold[5:25, 5:25].mean() >= .38:
        return "gold"
    mint = (g > 125) & (b > 110) & (g - r > 23) & (b - r > 15) & (g - b > -19)
    blue = (b > 123) & (b - r > 24) & (b - g > 6)
    pale = (r > 132) & (g > 138) & (b > 136) & (np.maximum(g, b) - r < 43)
    if not mint.any() or not pale.any():
        return "none"
    bright = (g > 110) & (b > 120)
    possible = False
    for y in (5, 2, 8):
        for x in (5, 2, 8):
            if bright[y:y+20, x:x+20].mean() < .44:
                continue
            top = mint[y:y+9, x:x+20].mean()
            right = blue[y+9:y+20, x+11:x+20].mean()
            star = pale[y+9:y+20, x:x+12].mean()
            if top >= .28 and right >= .18 and star >= .20:
                return "color"
            if (top >= .15 and right >= .10 and star >= .10) or (top >= .45 and star >= .38):
                possible = True
    return "unknown" if possible else "none"


def read_badge(image: np.ndarray, cx: float, cy: float, pitch: float, *, grid_top: int) -> Badge:
    """A clipped corner is not evidence of a missing badge."""
    height, width = image.shape[:2]
    if pitch < 36 or not (grid_top < cy < height * .94):
        return "unknown"
    # The badge is inset from the upper-right corner of a square tile. The
    # observed horizontal pitch also works on the first/last partial row.
    x, y = cx + .32 * pitch, cy - .32 * pitch
    half = .154 * pitch
    left, right = round(x - half), round(x + half)
    top, bottom = round(y - half), round(y + half)
    if top < grid_top or bottom > height or left < 0 or right > width:
        return "unknown"
    return _classify(image[top:bottom, left:right])


@dataclass
class BadgeScan:
    """The current picker is authoritative. Never carry a badge list to a different account."""

    preferred: tuple[str, ...] = ()
    allowed: set[str] | None = None
    full: dict[str, str] = field(default_factory=dict)

    def restrict(self, ids: Iterable[str]) -> None:
        self.allowed = set(ids) if self.allowed is None else self.allowed.intersection(ids)

    def observe(self, cards: list[StrategyCandidateReading]) -> None:
        # A later cropped row, glow animation or a moved selection border must
        # not restore a card we have already seen with a rainbow badge.
        for card in cards:
            if getattr(card, "badge", "unknown") == "color":
                self.full[card.strategy_id] = card.initiator or card.name

    def eligible(self, card: StrategyCandidateReading) -> bool:
        return (
            card.source == "portrait"
            and not card.taken
            and card.strategy_id not in self.full
            and (self.allowed is None or card.strategy_id in self.allowed)
            and getattr(card, "badge", "unknown") in UNFINISHED
        )

    def can_finish_scan(
        self, cards: Iterable[StrategyCandidateReading], unavailable: set[str], *, urgent: bool,
    ) -> bool:
        available = {c.strategy_id for c in cards if c.strategy_id not in unavailable and self.eligible(c)}
        if not available:
            return False
        if urgent:
            return True
        for sid in self.preferred:
            if sid in self.full or sid in unavailable or (self.allowed is not None and sid not in self.allowed):
                continue
            return sid in available
        return True

    def summary(self) -> str:
        if not self.full:
            return "本次扫描未见彩标"
        names = "、".join(list(self.full.values())[:6])
        return f"排除 {len(self.full)} 个彩标策略（{names}{'等' if len(self.full) > 6 else ''}）"
