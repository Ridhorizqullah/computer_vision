from app.domain.contracts import ClassProbs
from app.domain.temporal_state import TemporalAlertStateMachine


def test_ema_smoothing_and_alert_hold():
    sm = TemporalAlertStateMachine(
        ema_alpha=0.5,
        yawn_prob_threshold=0.5,
        alert_hold_s=1.0,
        min_event_s=1.0,
        merge_gap_s=1.0,
    )
    # Initial frame above threshold -> alert active
    s1 = sm.update(ClassProbs(Normal=0.1, Talking=0.1, Yawning=0.8), timestamp_s=0.0)
    assert s1.predicted_class == "Yawning"
    assert s1.is_alert_active is True

    # Drops below threshold at t=0.5, still within alert_hold_s=1.0
    s2 = sm.update(ClassProbs(Normal=0.8, Talking=0.1, Yawning=0.1), timestamp_s=0.5)
    assert s2.smoothed_probs.Yawning == 0.45
    assert s2.is_alert_active is True

    # At t=1.2, beyond alert_hold_s=1.0 -> alert clears
    s3 = sm.update(ClassProbs(Normal=0.9, Talking=0.1, Yawning=0.0), timestamp_s=1.2)
    assert s3.is_alert_active is False


def test_extract_events_merges_gaps_and_filters_short():
    sm = TemporalAlertStateMachine(
        ema_alpha=1.0,
        yawn_prob_threshold=0.5,
        min_event_s=1.5,
        merge_gap_s=1.0,
    )
    # Event 1: t=0.0 .. 0.8 (len 1.0s with dt=0.2), gap 0.4s, Event 2: t=1.4 .. 2.2 (len 1.0s)
    # Merged: 0.0 .. 2.4 -> duration 2.4s >= 1.5s
    for t in [0.0, 0.2, 0.4, 0.6, 0.8]:
        sm.update(ClassProbs(Normal=0.1, Talking=0.1, Yawning=0.8), timestamp_s=t)
    for t in [1.0, 1.2]:
        sm.update(ClassProbs(Normal=0.8, Talking=0.1, Yawning=0.1), timestamp_s=t)
    for t in [1.4, 1.6, 1.8, 2.0, 2.2]:
        sm.update(ClassProbs(Normal=0.1, Talking=0.0, Yawning=0.9), timestamp_s=t)
    sm.update(ClassProbs(Normal=0.9, Talking=0.0, Yawning=0.1), timestamp_s=2.4)

    # Short isolated spike at t=5.0 (0.2s < min_event_s=1.5) -> ignored
    sm.update(ClassProbs(Normal=0.1, Talking=0.0, Yawning=0.9), timestamp_s=5.0)
    sm.update(ClassProbs(Normal=0.9, Talking=0.0, Yawning=0.1), timestamp_s=5.2)

    events = sm.extract_events(dt_s=0.2)
    assert len(events) == 1
    assert events[0].start_s == 0.0
    assert events[0].end_s == 2.4
    assert events[0].peak_prob == 0.9
