from dataclasses import dataclass
from typing import List, Optional, Tuple
from app.domain.contracts import ClassProbs, YawnEvent


@dataclass
class AlertState:
    smoothed_probs: ClassProbs
    predicted_class: str
    is_alert_active: bool


class TemporalAlertStateMachine:
    """
    Deep Module for temporal probability smoothing and yawn alert/event detection.
    Encapsulates EMA smoothing, alert hold hysteresis, minimum event duration, and gap merging.
    """

    def __init__(
        self,
        ema_alpha: float = 0.25,
        yawn_prob_threshold: float = 0.7,
        alert_hold_s: float = 1.0,
        min_event_s: float = 1.5,
        merge_gap_s: float = 1.0,
        min_sustained_s: float = 1.0,
    ) -> None:
        self.ema_alpha = ema_alpha
        self.yawn_prob_threshold = yawn_prob_threshold
        self.alert_hold_s = alert_hold_s
        self.min_event_s = min_event_s
        self.merge_gap_s = merge_gap_s
        self.min_sustained_s = min_sustained_s

        self._ema: Optional[Tuple[float, float, float]] = None
        self._yawn_start_ts: Optional[float] = None
        self._last_above_ts: Optional[float] = None
        self._history: List[Tuple[float, float]] = []  # (timestamp_s, smoothed_yawn_prob)

    def reset(self) -> None:
        self._ema = None
        self._yawn_start_ts = None
        self._last_above_ts = None
        self._history.clear()

    def update(
        self,
        raw_probs: ClassProbs,
        timestamp_s: float,
        threshold_override: Optional[float] = None,
        ema_alpha_override: Optional[float] = None,
    ) -> AlertState:
        """Update EMA state with new frame probabilities and compute alert status."""
        alpha = ema_alpha_override if ema_alpha_override is not None else self.ema_alpha
        thr = threshold_override if threshold_override is not None else self.yawn_prob_threshold

        cur = (raw_probs.Normal, raw_probs.Talking, raw_probs.Yawning)
        if self._ema is None:
            self._ema = cur
        else:
            self._ema = tuple(alpha * c + (1.0 - alpha) * p for c, p in zip(cur, self._ema))  # type: ignore

        s_norm, s_talk, s_yawn = self._ema
        smoothed = ClassProbs(Normal=s_norm, Talking=s_talk, Yawning=s_yawn)
        self._history.append((timestamp_s, s_yawn))

        sustained_yawn = False
        if s_yawn >= thr:
            if self._yawn_start_ts is None:
                self._yawn_start_ts = timestamp_s
            if (timestamp_s - self._yawn_start_ts) >= self.min_sustained_s:
                sustained_yawn = True
                self._last_above_ts = timestamp_s
                is_alert = True
            else:
                is_alert = self._last_above_ts is not None and (timestamp_s - self._last_above_ts) <= self.alert_hold_s
        else:
            self._yawn_start_ts = None
            is_alert = self._last_above_ts is not None and (timestamp_s - self._last_above_ts) <= self.alert_hold_s

        if sustained_yawn:
            pred = "Yawning"
        elif s_talk >= s_norm or s_yawn >= thr:
            # Brief mouth opening (< min_sustained_s) is treated as Talking, not Yawning
            pred = "Talking"
        else:
            pred = "Normal"

        return AlertState(smoothed_probs=smoothed, predicted_class=pred, is_alert_active=is_alert)

    def extract_events(self, dt_s: float = 0.2) -> List[YawnEvent]:
        """
        Aggregate frame-level smoothed yawn probabilities into discrete YawnEvent segments,
        merging gaps <= merge_gap_s and filtering out segments < min_event_s.
        """
        if not self._history:
            return []

        raw_segs: List[Tuple[float, float, float]] = []
        start: Optional[float] = None
        peak = 0.0
        prev_t = self._history[0][0]

        for t, p in self._history:
            if p >= self.yawn_prob_threshold:
                if start is None:
                    start = t
                    peak = p
                else:
                    peak = max(peak, p)
            elif start is not None:
                raw_segs.append((start, prev_t + dt_s, peak))
                start = None
                peak = 0.0
            prev_t = t

        if start is not None:
            raw_segs.append((start, prev_t + dt_s, peak))

        if not raw_segs:
            return []

        # Merge segments separated by <= merge_gap_s
        merged: List[Tuple[float, float, float]] = [raw_segs[0]]
        for s, e, pk in raw_segs[1:]:
            ps, pe, ppk = merged[-1]
            if (s - pe) <= self.merge_gap_s:
                merged[-1] = (ps, e, max(ppk, pk))
            else:
                merged.append((s, e, pk))

        events: List[YawnEvent] = []
        for s, e, pk in merged:
            dur = round(e - s, 3)
            if dur >= self.min_event_s:
                events.append(YawnEvent(start_s=round(s, 3), end_s=round(e, 3), duration_s=dur, peak_prob=round(pk, 4)))
        return events
