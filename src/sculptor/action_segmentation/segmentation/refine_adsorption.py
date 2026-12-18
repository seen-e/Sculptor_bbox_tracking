"""Split v7 combined actions without moving any existing external boundary."""
from copy import deepcopy
import numpy as np


def split_actions(segments, pressure, fps, stable_seconds=.4,
                  band_fraction=.15, minimum_band=.35, max_mad=1.5):
    output, diagnostics = [], []
    p = np.asarray(pressure, dtype=float)
    for original in segments:
        if original['phase'] != 'grasp_transport':
            output.append(deepcopy(original))
            continue
        a, b = original['start_frame'], original['end_frame']
        x = p[a:b].copy()
        w = max(3, round(stable_seconds * fps))
        diag = dict(start_frame=a, end_frame=b, method='sustained_low_pressure_plateau')
        boundary = None
        reason = 'insufficient_stable_pressure_evidence'
        if len(x) >= w and np.isfinite(x).all():
            smooth = max(1, round(.1 * fps))
            if smooth % 2 == 0:
                smooth += 1
            x = np.median(np.lib.stride_tricks.sliding_window_view(
                np.pad(x, smooth//2, mode='edge'), smooth), axis=1)
            windows = np.lib.stride_tricks.sliding_window_view(x, w)
            levels = np.median(windows, axis=1)
            mads = np.median(abs(windows-levels[:, None]), axis=1)
            tail = np.arange(len(levels)) >= len(levels)//2
            stable = (mads <= max_mad) & tail
            if np.any(stable):
                low = float(np.median(levels[stable]))
                noise = float(np.median(mads[stable]))
                high = float(np.percentile(x[:max(w, len(x)//3)], 90))
                gap = max(0., high-low)
                band = max(minimum_band, band_fraction*gap, 3*noise)
                good = (np.mean(abs(windows-low) <= band, axis=1) >= .9) & (mads <= max_mad)
                candidates = np.flatnonzero(good)
                diag.update(low_pressure=low, pressure_gap=gap, stability_band=band, plateau_mad=noise)
                if len(candidates):
                    k = int(candidates[0])
                    if k == 0:
                        reason = 'already_stable_at_interval_start'
                    elif high-low >= max(minimum_band*2, 4*noise) and np.median(x[:k]) > low+band:
                        boundary = a+k
                        reason = 'pressure_transition_to_stable_plateau'
        diag.update(split_frame=boundary, reason=reason,
                    confidence='supported' if boundary is not None or reason == 'already_stable_at_interval_start' else 'low')
        ranges = [('adsorption', a, boundary), ('transport', boundary, b)] if boundary is not None else [('transport', a, b)]
        for phase, start, end in ranges:
            item = deepcopy(original)
            item.pop('components', None)
            item.update(phase=phase, start_frame=start, end_frame=end,
                        start_time=original.get('start_time') if start == a else start/fps,
                        end_time=original.get('end_time') if end == b else end/fps,
                        source_start_frame=original.get('source_start_frame', a)+start-a,
                        source_last_frame=original.get('source_start_frame', a)+end-a-1,
                        pressure_split=deepcopy(diag),
                        parent_phase='grasp_transport', parent_start_frame=a, parent_end_frame=b)
            if start != a:
                item['left_censored'] = False
            if end != b:
                item['right_censored'] = False
            output.append(item)
        diagnostics.append(diag)
    return output, diagnostics
