import numpy as np
from scipy.ndimage import median_filter
from sculptor.action_segmentation.config.settings import Config

def runs(a):
    a = np.asarray(a)
    if not len(a):
        return []
    cuts = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1, len(a)]
    return [(int(s), int(e), a[s].item() if hasattr(a[s], 'item') else a[s]) for s, e in zip(cuts[:-1], cuts[1:])]

def smooth(p, fps, cfg):
    k = max(1, round(cfg.smooth_seconds * fps))
    k += 1 - k % 2
    return median_filter(np.asarray(p, float), size=k, mode='nearest')

def plateau_reference(p, on, fps, cfg):
    """Require stable, ordered high and low plateaus within one suction run."""
    w = max(2, round(cfg.plateau_seconds * fps))
    refs = []
    for s, e, v in runs(on):
        if v != 1 or e - s < 2 * w:
            continue
        candidates = []
        for i in range(s, e - w + 1, max(1, w // 2)):
            a = p[i:i + w]
            if not np.isfinite(a).all():
                continue
            m = float(np.median(a))
            mad = float(np.median(abs(a - m)))
            if mad <= cfg.max_plateau_mad:
                candidates.append((i, m))
        if not candidates:
            continue
        hi = candidates[0]
        best = None
        for lo in candidates[1:]:
            if hi[0] + w <= lo[0] and hi[1] - lo[1] >= cfg.min_pressure_gap:
                gap = hi[1] - lo[1]
                if best is None or gap > best[0]:
                    best = (gap, hi, lo)
            if lo[1] > hi[1]:
                hi = lo
        if best:
            refs.append({'high': best[1][1], 'low': best[2][1], 'start': s, 'end': e})
    return refs

def classify(pressure, command, times, fps=30, cfg=None, fallback=None):
    cfg = cfg or Config()
    p = np.asarray(pressure, float)
    u = np.asarray(command, float)
    t = np.asarray(times, float)
    n = len(p)
    if not len(u) == len(t) == n:
        raise ValueError('length mismatch')
    if n == 0:
        return ({'segments': [], 'events': [], 'references': [], 'flags': ['empty_episode']}, p)
    valid = np.isfinite(p) & np.isfinite(u) & np.isfinite(t) & np.isin(u, [0, 1])
    discontinuity = np.r_[False, (np.diff(t) <= 0) | (np.diff(t) > cfg.max_gap_seconds)]
    valid &= ~discontinuity
    on = np.where(valid, u, -1)
    q = p.copy()
    for s, e, v in runs(valid):
        if v:
            q[s:e] = smooth(p[s:e], fps, cfg)
    refs = plateau_reference(q, on, fps, cfg)
    labels = np.full(n, 'unknown', dtype=object)
    sources = np.full(n, 'none', dtype=object)
    flags = []
    events = []
    w = max(2, round(cfg.plateau_seconds * fps))
    for s, e, v in runs(on):
        if v == 0:
            labels[s:e] = 'release'
            sources[s:e] = 'command'
            continue
        if v != 1:
            continue
        local = [r for r in refs if r['start'] == s and r['end'] == e]
        if local:
            ref = local[0]
            source = 'own_interval'
        elif refs:
            ref = min(refs, key=lambda r: abs((r['start'] + r['end']) / 2 - (s + e) / 2))
            source = 'episode_reference'
        elif fallback:
            ref = fallback
            source = 'dataset_reference'
        else:
            flags.append({'start': s, 'end': e, 'reason': 'no_reliable_platform_reference'})
            continue
        high, low = (ref['high'], ref['low'])
        gap = high - low
        if gap < cfg.min_pressure_gap:
            continue
        band = max(cfg.band_fraction * gap, 0.25)
        x = q[s:e]
        state = np.full(e - s, 'unknown', dtype=object)
        for name, mask in [('approach', abs(x - high) <= band), ('transport', abs(x - low) <= band)]:
            for a, b, yes in runs(mask):
                if yes and b - a >= w and (np.median(abs(x[a:b] - np.median(x[a:b]))) <= cfg.max_plateau_mad):
                    state[a:b] = name
        # A bounded suction-start dip that recovers to the high plateau is approach.
        # Require an observed 0->1 edge; never apply this to a censored episode start.
        if s > 0 and on[s - 1] == 0:
            approaches = [(a, b) for a, b, phase in runs(state) if phase == 'approach']
            if approaches:
                recovery = approaches[0][0]
                if 2 <= recovery <= round(3.0 * fps):
                    nadir = int(np.argmin(x[:recovery + 1]))
                    tail = x[nadir:recovery + 1]
                    if (0 < nadir <= round(1.0 * fps)
                            and x[0] - x[nadir] >= cfg.min_pressure_gap
                            and high - x[nadir] >= cfg.min_pressure_gap
                            and x[recovery] - x[nadir] >= cfg.min_pressure_gap
                            and len(tail) >= 2
                            and np.mean(np.diff(tail) >= -band * 0.15) >= 0.8):
                        state[:recovery] = 'approach'
                        events.append({'frame': s, 'end_frame': s + recovery,
                                       'event': 'suction_start_transient_merged_into_approach'})
        known = [r for r in runs(state) if r[2] != 'unknown']
        for left, right in zip(known[:-1], known[1:]):
            a, b = (left[1], right[0])
            if a >= b:
                continue
            if left[2] == 'approach' and right[2] == 'transport':
                bridge = x[a:b]
                if len(bridge) < 2 or np.mean(np.diff(bridge) <= band * 0.15) >= 0.65:
                    state[a:b] = 'adsorption'
                    events.append({'frame': s + a, 'event': 'adsorption_start'})
                    events.append({'frame': s + b, 'event': 'adsorption_stable'})
            elif left[2] == 'transport' and right[2] == 'approach':
                flags.append({'start': s + a, 'end': s + b, 'reason': 'possible_loss_of_suction'})
        if known:
            a = known[0][0]
            b = known[-1][1]
            if s == 0 and a >= 2 and (known[0][2] == 'transport') and (x[0] - x[a] >= gap * 0.25) and (np.mean(np.diff(x[:a + 1]) <= band * 0.15) >= 0.65):
                state[:a] = 'adsorption'
            if e == n and e - s - b >= 2 and (known[-1][2] == 'approach') and (x[b - 1] - x[-1] >= gap * 0.25) and (np.mean(np.diff(x[b - 1:]) <= band * 0.15) >= 0.65):
                state[b:] = 'adsorption'
        labels[s:e] = state
        sources[s:e] = source
        if 'transport' not in state:
            flags.append({'start': s, 'end': e, 'reason': 'no_confirmed_transport'})
        if sum((v == 'transport' for _, _, v in runs(state))) > 1:
            flags.append({'start': s, 'end': e, 'reason': 'multiple_attempts_or_interruptions'})
    for i in range(1, n):
        if valid[i - 1] and valid[i] and (u[i - 1] == 1) and (u[i] == 0):
            events.append({'frame': i, 'event': 'release_command'})
    if not valid.all():
        flags.append({'reason': 'invalid_samples_or_time_discontinuity', 'count': int((~valid).sum())})
    segments = []
    cycle = np.zeros(n, int)
    cid = 0
    for s, e, v in runs(on):
        cycle[s:e] = cid
        if v == 0:
            cid += 1
    keys = [f'{labels[i]}|{sources[i]}|{cycle[i]}' for i in range(n)]
    for s, e, key in runs(keys):
        phase, source, cid = key.split('|')
        segments.append({'phase': phase, 'start_frame': s, 'end_frame': e, 'start_time': float(t[s]) if np.isfinite(t[s]) else None, 'end_time': float(t[e]) if e < n and np.isfinite(t[e]) else float(t[e - 1] + 1 / fps) if np.isfinite(t[e - 1]) else None, 'cycle_id': int(cid), 'reference_source': source, 'left_censored': s == 0, 'right_censored': e == n, 'needs_review': phase == 'unknown' or source == 'dataset_reference'})
    return ({'segments': segments, 'events': sorted(events, key=lambda x: x['frame']), 'references': refs, 'flags': flags}, q)
