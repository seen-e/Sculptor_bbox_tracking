from dataclasses import dataclass

@dataclass
class Config:
    smooth_seconds: float = 0.17
    plateau_seconds: float = 0.5
    min_pressure_gap: float = 3.0
    max_plateau_mad: float = 1.5
    band_fraction: float = 0.18
    max_gap_seconds: float = 0.15
