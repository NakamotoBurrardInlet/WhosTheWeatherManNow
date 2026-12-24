"""
================================================================================
POLAR-AERO OMEGA v8 — SYNOPTIC GRAPHICS, DOPPLER SKYVIEW, MULTI-HORIZON
(1D / 3D / 1W / 1M) FORECASTING & GEMINI AI TELEMETRY WORKBENCH (polar_omega_v8.py)

Key Modules:
  - AtmosphericPhysics: Magnus vapor/dewpoint, VPD, mixing ratio, virtual temp/
    density, Bolton (1980) LCL, theta/theta_e, Env Canada wind chill, Coriolis,
    Beer-Lambert cloud optical depth, Marshall-Palmer Z-R, FSPL, Level 0-5
    severity classifier, hydrostatic vertical sounding, & Marching Squares.
  - WeatherFeedWorker (QThread): Live Open-Meteo surface + hourly cloud decks
    (low/mid/high) + 100 m wind shear + 7-day daily summary with TTL cache.
  - DopplerSkyViewWorker (QThread): NASA GIBS Blue Marble / Dark OSM / Grid +
    RainViewer Universal Blue past-2h frames (z <= 7) + coverage blind-spot mask.
  - PersistenceWorker (QThread): SQLite WAL batch writer, JSONL, rotating log,
    and UDP JSON broadcast socket.
  - AIAnalystWorker (QThread): Gemini Interactions API (google-genai >= 2.3.0)
    with flat Pydantic schema for 1D/3D/1W/1M narrative predictions, Level 0-5
    warnings, dial-sensitivity theory, scenario recipes, & interactive Q&A.
  - SimulationEngine (QThread): Skyfield WGS84 propagation, Doppler/FSPL,
    21-channel DSP synthesis, SOS Butterworth filtering, Welch PSD, and
    multi-horizon projection engine (0..720h).
  - Scientific Canvases: SkyViewCanvas, SynopticWeatherRenderer,
    AtmosphericSoundingCanvas, & WarningGaugeWidget.

Boundary Notice:
  Weather observations, Doppler radar frames, basemaps, and satellite tracks
  use real feeds/propagation. "Cold-As-Ice Emitter" dials model numerical
  simulation biases only; software cannot physically change real weather.
================================================================================
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import astuple, dataclass, fields
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import queue
import socket
import sqlite3
import sys
import threading
import time
from typing import Callable, Optional
import urllib.error
import urllib.request

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDial,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
import pyqtgraph as pg
from scipy import signal
from skyfield.api import EarthSatellite, load, wgs84

# Optional Google GenAI + Pydantic integration (rich local engine runs offline)
try:
    from google import genai
    from pydantic import BaseModel

    class TelemetryAdvice(BaseModel):
        """Flat primitive-only Pydantic schema for reliable constrained JSON decoding."""

        summary: str
        warning_level: int
        warning_label: str
        warning_triggers: str
        synoptic_analysis: str
        pred_1d_summary: str
        pred_3d_summary: str
        pred_1w_summary: str
        pred_1m_summary: str
        pred_1d_wc_delta_c: float
        pred_3d_wc_delta_c: float
        pred_1w_wc_delta_c: float
        pred_1m_wc_delta_c: float
        forecast_trend: str
        duty_shift: float
        dial_theory_analysis: str
        dial_scenario_recipe: str
        recommended_action: str

    GENAI_AVAILABLE = True
except Exception:  # pragma: no cover
    genai = None
    TelemetryAdvice = None
    GENAI_AVAILABLE = False


# ==============================================================================
# 1. CONSTANTS, 42 GLOBAL CITIES, WARNING SCALE, PRESETS & THEME ENGINE
# ==============================================================================

APP_USER_AGENT = "PolarAeroOmegaWorkbench/8.0 (academic atmospheric telemetry simulator)"
CACHE_DIR = Path.home() / ".polar_omega_v8_cache"

DEFAULT_DB_PATH = "polar_arctic_omega_telemetry_v8.db"
DEFAULT_LOG_PATH = "polar_omega_communicator_v8.log"
DEFAULT_JSONL_PATH = "polar_omega_stream_v8.jsonl"
DEFAULT_UDP_HOST = "127.0.0.1"
DEFAULT_UDP_PORT = 50505
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

SUPPORTED_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-helium",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-neon",
)

RAINVIEWER_MANIFEST_URL = "https://api.rainviewer.com/public/weather-maps.json"
RAINVIEWER_COLOR_UNIVERSAL_BLUE = 2
RAINVIEWER_OPTIONS = "1_1"  # Smoothed (1) + snow band separation (1)
RAINVIEWER_MAX_ZOOM = 7

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
NASA_GIBS_BLUEMARBLE_TMPL = (
    "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/"
    "BlueMarble_NextGeneration/default/GoogleMapsCompatible_Level8/{z}/{y}/{x}.jpeg"
)
OSM_TILE_TMPL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"

# Universal Physical Constants (SI)
SPEED_OF_LIGHT_M_S = 299_792_458.0
EARTH_OMEGA_RAD_S = 7.292115e-5
GRAVITY_M_S2 = 9.80665
R_DRY_AIR = 287.058
KAPPA_DRY = R_DRY_AIR / 1004.7
EPSILON_MOLAR = 0.62198

SFREQ = 500.0
N_CHANNELS = 21
CHUNK_DURATION_S = 1.5
BATCH_SIZE = 10
HISTORY_LEN = 240
AI_EVAL_INTERVAL = 5

PROFILE_TAGS: tuple[str, ...] = (
    "ROUTE_ALPHA_01",
    "ROUTE_BETA_02",
    "ROUTE_GAMMA_03",
    "ROUTE_DELTA_04",
    "ROUTE_LOCAL_00",
)
ANTENNA_PULSE_SEQ: tuple[str, ...] = ("IN", "OUT", "OUT", "IN")

# Level 0-5 Tiered Warning Specification: (label, hex_color, description)
WARNING_LEVELS: dict[int, tuple[str, str, str]] = {
    0: ("NOMINAL", "#45ff9e", "Background conditions within normal range"),
    1: ("ADVISORY", "#5ee2ff", "Minor thermal, wind, opacity, or radar shift"),
    2: ("WATCH", "#ffd166", "Developing cold-air, wind, or moisture anomaly"),
    3: ("WARNING", "#ff9248", "Significant wind-chill, gale, or radar echo"),
    4: ("CRITICAL", "#ff4d6d", "Severe cold exposure, deep low, or heavy precip"),
    5: ("EXTREME", "#e056fd", "Extreme modeled wind-chill or storm core"),
}

# 42 Preloaded Cities & Polar Stations: name -> (lat, lon, region)
GLOBAL_NODES: dict[str, tuple[float, float, str]] = {
    # Canada West & Pacific
    "VANCOUVER_BC": (49.2827, -123.1207, "CANADA_WEST"),
    "BURNABY_BC": (49.2488, -122.9805, "CANADA_WEST"),
    "PORT_MOODY_BC": (49.2849, -122.8677, "CANADA_WEST"),
    "VICTORIA_BC": (48.4284, -123.3656, "CANADA_WEST"),
    "KELOWNA_BC": (49.8880, -119.4960, "CANADA_WEST"),
    "PRINCE_GEORGE_BC": (53.9171, -122.7497, "CANADA_WEST"),
    "SMITHERS_BC": (54.7804, -127.1743, "CANADA_WEST"),
    "CALGARY_AB": (51.0447, -114.0719, "CANADA_WEST"),
    "EDMONTON_AB": (53.5461, -113.4938, "CANADA_WEST"),
    "WHITEHORSE_YT": (60.7212, -135.0568, "CANADA_WEST"),
    # Canada Arctic
    "ARCTIC_INUVIK_NT": (68.3607, -133.5238, "CANADA_ARCTIC"),
    "YELLOWKNIFE_NT": (62.4540, -114.3718, "CANADA_ARCTIC"),
    "IQALUIT_NU": (63.7467, -68.5170, "CANADA_ARCTIC"),
    "RESOLUTE_NU": (74.6973, -94.8297, "CANADA_ARCTIC"),
    "ARCTIC_ALERT_NU": (82.5018, -62.3481, "CANADA_ARCTIC"),
    # Canada Central & East
    "WINNIPEG_MB": (49.8951, -97.1384, "CANADA_EAST"),
    "TORONTO_ON": (43.6532, -79.3832, "CANADA_EAST"),
    "SCARBOROUGH_ON": (43.7764, -79.2318, "CANADA_EAST"),
    "OTTAWA_ON": (45.4215, -75.6972, "CANADA_EAST"),
    "MONTREAL_QC": (45.5017, -73.5673, "CANADA_EAST"),
    "HALIFAX_NS": (44.6488, -63.5752, "CANADA_EAST"),
    "ST_JOHNS_NL": (47.5615, -52.7126, "CANADA_EAST"),
    # United States
    "SEATTLE_WA": (47.6062, -122.3321, "USA"),
    "ANCHORAGE_AK": (61.2181, -149.9003, "USA"),
    "FAIRBANKS_AK": (64.8378, -147.7164, "USA"),
    "MINNEAPOLIS_MN": (44.9778, -93.2650, "USA"),
    "CHICAGO_IL": (41.8781, -87.6298, "USA"),
    "DENVER_CO": (39.7392, -104.9903, "USA"),
    "NEW_YORK_NY": (40.7128, -74.0060, "USA"),
    # Europe & North Atlantic
    "REYKJAVIK_IS": (64.1466, -21.9426, "EUROPE_ATLANTIC"),
    "NUUK_GL": (64.1814, -51.6941, "EUROPE_ATLANTIC"),
    "THULE_GL": (76.5312, -68.7032, "EUROPE_ATLANTIC"),
    "SVALBARD_NO": (78.2232, 15.6267, "EUROPE_ATLANTIC"),
    "TROMSO_NO": (69.6492, 18.9553, "EUROPE_ATLANTIC"),
    "OSLO_NO": (59.9139, 10.7522, "EUROPE_ATLANTIC"),
    "LONDON_UK": (51.5072, -0.1276, "EUROPE_ATLANTIC"),
    "HELSINKI_FI": (60.1699, 24.9384, "EUROPE_ATLANTIC"),
    # Asia & Antarctic
    "YAKUTSK_RU": (62.0397, 129.7422, "ASIA_POLAR"),
    "SAPPORO_JP": (43.0618, 141.3545, "ASIA_POLAR"),
    "TOKYO_JP": (35.6762, 139.6503, "ASIA_POLAR"),
    "MCMURDO_AQ": (-77.8419, 166.6863, "ASIA_POLAR"),
    "VOSTOK_AQ": (-78.4645, 106.8373, "ASIA_POLAR"),
}

# Tuple: (cold_bias, temp_off, sim_wind, grey_bias, rh_bias, press_d, gain_x10, harm_hz, gate_hz)
DIAL_PRESETS: dict[str, tuple[int, int, int, int, int, int, int, int, int]] = {
    "Custom / Manual": (0, 0, 28, 0, 0, 0, 16, 12, 10),
    "Neutral Live Obs (Zero Bias)": (0, 0, 20, 0, 0, 0, 12, 10, 8),
    "Cold-Air Advection (-14°C)": (-14, -4, 42, 15, 10, 12, 22, 16, 14),
    "Radiative Grey Overcast": (-6, -2, 14, 38, 28, -8, 18, 12, 10),
    "Polar Blizzard / Gale Force": (-18, -6, 78, 35, 25, -28, 30, 24, 20),
    "Deep Cryo Extreme Study (-34°C)": (-34, -8, 62, 42, 18, -18, 36, 32, 26),
}

DEFAULT_TLES: list[tuple[str, str, str]] = [
    (
        "ISS (ZARYA)",
        "1 25544U 98067A   26085.51234567  .00016717  00000-0  10270-3 0  9993",
        "2 25544  51.6416  30.2981 0005423 147.2351 213.0882 15.49415352445121",
    ),
    (
        "NOAA-19 (REF)",
        "1 33591U 09005A   26085.50000000  .00000056  00000-0  34125-4 0  9992",
        "2 33591  99.1456 120.4567 0014234  45.1234 315.1234 14.12345678912345",
    ),
    (
        "METOP-B (REF)",
        "1 38771U 12049A   26085.40000000  .00000045  00000-0  28143-4 0  9990",
        "2 38771  98.7123  45.1234 0001234 120.1234 240.1234 14.21345678912345",
    ),
]

WMO_CODES: dict[int, str] = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Moderate drizzle",
    55: "Dense drizzle", 56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain", 71: "Slight snow",
    73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Storm w/ slight hail", 99: "Storm w/ heavy hail",
}

THEMES: dict[str, dict[str, str]] = {
    "Cosmic Cyan": {"accent": "#32dcff", "accent2": "#45ff9e", "bg": "#060b12", "card": "#0d1622", "border": "#1b3147", "text": "#d8e7f5", "sub": "#8aa7c0"},
    "Neon Blacklight": {"accent": "#ff4fd8", "accent2": "#6aff3c", "bg": "#06040f", "card": "#110a22", "border": "#301d5c", "text": "#f0e8ff", "sub": "#a394c8"},
    "Arctic Emerald": {"accent": "#3ef2a8", "accent2": "#5ce1e6", "bg": "#050d0c", "card": "#0b1a17", "border": "#1a3b34", "text": "#dcfff2", "sub": "#81b5a7"},
    "Light Lab": {"accent": "#0077b6", "accent2": "#0b875b", "bg": "#f2f5f9", "card": "#ffffff", "border": "#c5d3e0", "text": "#182433", "sub": "#4a6178"},
}


def build_qss(theme_name: str = "Cosmic Cyan") -> str:
    t = THEMES.get(theme_name, THEMES["Cosmic Cyan"])
    is_light = theme_name == "Light Lab"
    input_bg = "#f8fafc" if is_light else "#09121b"
    btn_bg = "#e6eef6" if is_light else "#132131"
    btn_hover = "#d0e4f5" if is_light else "#1c3148"
    return f"""
QMainWindow, QWidget {{
    background-color: {t["bg"]};
    color: {t["text"]};
    font-family: "Segoe UI", "Inter", "Consolas", sans-serif;
    font-size: 11px;
}}
QGroupBox {{
    border: 1px solid {t["border"]};
    border-radius: 7px;
    margin-top: 9px;
    padding: 9px 7px 7px 7px;
    font-weight: 700;
    color: {t["accent"]};
    background-color: {t["card"]};
}}
QGroupBox#ApiBox {{ border: 1px solid {t["accent"]}; }}
QGroupBox#LiveBox {{ border: 1px solid {t["accent2"]}; color: {t["accent2"]}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 5px; }}
QFrame#KpiCard {{
    background-color: {t["card"]};
    border: 1px solid {t["border"]};
    border-left: 3px solid {t["accent"]};
    border-radius: 6px;
}}
QFrame#HorizonCard {{
    background-color: {t["card"]};
    border: 1px solid {t["border"]};
    border-top: 3px solid {t["accent"]};
    border-radius: 7px;
}}
QFrame#AlertBanner {{
    background-color: {t["card"]};
    border: 1px solid {t["border"]};
    border-radius: 6px;
}}
QFrame#DialCard {{
    background-color: {input_bg};
    border: 1px solid {t["border"]};
    border-radius: 6px;
}}
QPushButton {{
    background-color: {btn_bg};
    border: 1px solid {t["border"]};
    border-radius: 5px;
    padding: 5px 8px;
    color: {t["text"]};
    font-weight: 600;
}}
QPushButton:hover {{ background-color: {btn_hover}; border-color: {t["accent"]}; }}
QPushButton:checked {{ background-color: {t["accent"]}; color: #050a10; border-color: {t["accent"]}; }}
QPushButton#MasterRunBtn:checked {{ background-color: {t["accent2"]}; color: #05110b; border-color: {t["accent2"]}; }}
QPushButton#ConnectBtn {{ border-color: {t["accent"]}; }}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    background-color: {input_bg};
    border: 1px solid {t["border"]};
    border-radius: 4px;
    padding: 4px 6px;
    color: {t["text"]};
}}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {t["accent"]}; }}
QPlainTextEdit, QTableWidget {{
    background-color: {input_bg};
    border: 1px solid {t["border"]};
    border-radius: 5px;
    gridline-color: {t["border"]};
    color: {t["text"]};
}}
QHeaderView::section {{
    background-color: {btn_bg};
    color: {t["accent"]};
    border: 1px solid {t["border"]};
    padding: 4px;
    font-weight: 700;
}}
QTabWidget::pane {{ border: 1px solid {t["border"]}; border-radius: 5px; background-color: {t["bg"]}; }}
QTabBar::tab {{
    background-color: {btn_bg};
    color: {t["sub"]};
    padding: 7px 11px;
    border: 1px solid {t["border"]};
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    margin-right: 2px;
    font-weight: 600;
}}
QTabBar::tab:selected {{ background-color: {t["card"]}; color: {t["accent"]}; border-bottom: 2px solid {t["accent"]}; }}
QScrollBar:vertical {{ background: {t["bg"]}; width: 8px; border-radius: 4px; }}
QScrollBar::handle:vertical {{ background: {t["border"]}; border-radius: 4px; min-height: 24px; }}
QStatusBar {{ background-color: {t["card"]}; border-top: 1px solid {t["border"]}; color: {t["sub"]}; }}
"""


# ==============================================================================
# 2. DATA CONTRACTS & SQLITE SCHEMA
# ==============================================================================

@dataclass(frozen=True)
class EmitterControls:
    node_name: str = "VANCOUVER_BC"
    satellite_mode: str = "AUTO_MAX_EL"
    auto_cycle_nodes: bool = False
    use_live_weather: bool = True
    pulse_mode: str = "AUTO"
    filter_enabled: bool = True
    filter_low_hz: float = 0.8
    filter_high_hz: float = 48.0
    temp_offset_c: float = 0.0
    cold_emitter_bias_c: float = -6.0
    wind_speed_kmh: float = 28.0
    grey_opacity_bias_pct: float = 0.0
    moisture_bias_pct: float = 0.0
    pressure_anomaly_hpa: float = 0.0
    carrier_offset_mhz: float = 0.0
    manual_duty_override: bool = False
    manual_duty_ratio: float = 0.50
    max_duty_slew: float = 0.04
    polar_gain: float = 1.6
    harmonic_freq_hz: float = 12.0
    gate_freq_hz: float = 10.0
    cadence_ms: int = 1000
    forecast_horizon_h: int = 168
    ai_enabled: bool = True
    ai_stateful: bool = True
    ai_interval: int = AI_EVAL_INTERVAL
    udp_enabled: bool = True
    recording_enabled: bool = True


@dataclass(frozen=True)
class LiveWeatherObs:
    node_name: str
    lat: float
    lon: float
    fetched_utc: str
    temp_c: float
    apparent_c: float
    dew_point_c: float
    rh_pct: float
    pressure_msl_hpa: float
    surface_pressure_hpa: float
    cloud_cover_pct: float
    cloud_low_pct: float
    cloud_mid_pct: float
    cloud_high_pct: float
    wind_speed_kmh: float
    wind_dir_deg: float
    wind_speed_100m_kmh: float
    wind_dir_100m_deg: float
    wind_gusts_kmh: float
    precip_mm: float
    rain_mm: float
    snowfall_cm: float
    shortwave_wm2: float
    weather_code: int
    hourly_hours: np.ndarray
    hourly_wc_c: np.ndarray
    hourly_cloud_pct: np.ndarray
    daily_summary: str


@dataclass(frozen=True)
class VerticalProfile:
    pressure_hpa: np.ndarray
    altitude_km: np.ndarray
    temp_c: np.ndarray
    dew_point_c: np.ndarray
    wind_speed_kmh: np.ndarray
    wind_dir_deg: np.ndarray
    lcl_pressure_hpa: float
    lcl_altitude_km: float
    lcl_temp_c: float
    freezing_alt_km: Optional[float]
    low_cloud_pct: float
    mid_cloud_pct: float
    high_cloud_pct: float


@dataclass(frozen=True)
class AIAdviceBundle:
    summary: str
    warning_level: int
    warning_label: str
    warning_triggers: str
    synoptic_analysis: str
    pred_1d_summary: str
    pred_3d_summary: str
    pred_1w_summary: str
    pred_1m_summary: str
    pred_1d_wc_delta_c: float
    pred_3d_wc_delta_c: float
    pred_1w_wc_delta_c: float
    pred_1m_wc_delta_c: float
    trend: str
    duty_shift: float
    dial_theory_analysis: str
    dial_scenario_recipe: str
    recommended_action: str
    mode_badge: str
    interaction_id: str
    generated_utc: str


@dataclass(frozen=True)
class TelemetryPacket:
    utc_timestamp: str
    node_location: str
    region_group: str
    gps_lat: float
    gps_lon: float
    data_source_mode: str
    antenna_pulse_state: str
    profile_tag: str
    satellite_identifier: str
    sub_satellite_latitude: float
    sub_satellite_longitude: float
    topocentric_elevation: float
    topocentric_azimuth: float
    orbital_range_km: float
    doppler_shift_khz: float
    ambient_temp_c: float
    arctic_wind_chill_c: float
    dew_point_c: float
    vapor_pressure_hpa: float
    vpd_hpa: float
    mixing_ratio_g_kg: float
    air_density_kg_m3: float
    theta_k: float
    theta_e_k: float
    lcl_altitude_m: float
    coriolis_f_s1: float
    sky_grey_opacity_pct: float
    cloud_optical_depth: float
    solar_transmittance: float
    atmospheric_moisture_rh: float
    barometric_pressure_hpa: float
    wind_speed_kmh: float
    wind_dir_deg: float
    radar_frame_utc: str
    radar_dbz_est: float
    rain_rate_mm_h: float
    carrier_freq_mhz: float
    wavelength_m: float
    fspl_db: float
    transistor_duty_ratio: float
    spectral_peak_hz: float
    e21_spatial_energy: float
    x3_spectral_moment: float
    bc2x_coupling_coeff: float
    bd_dynamics_peak: float
    omega_acid_complexity: float
    algo_132_em_yy_4dd: float
    forecast_1d_wc_c: float
    forecast_3d_wc_c: float
    forecast_1w_wc_c: float
    forecast_1m_wc_c: float
    warning_level_num: int
    warning_level_label: str
    ai_trend: str
    ai_learning_summary: str
    ai_recommended_duty_shift: float


PACKET_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(TelemetryPacket))
INSERT_SQL = (
    f"INSERT INTO polar_telemetry_stream ({', '.join(PACKET_FIELDS)}) "
    f"VALUES ({', '.join('?' for _ in PACKET_FIELDS)})"
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS polar_telemetry_stream (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    utc_timestamp TEXT NOT NULL, node_location TEXT NOT NULL, region_group TEXT NOT NULL,
    gps_lat REAL, gps_lon REAL, data_source_mode TEXT NOT NULL, antenna_pulse_state TEXT NOT NULL,
    profile_tag TEXT NOT NULL, satellite_identifier TEXT NOT NULL,
    sub_satellite_latitude REAL, sub_satellite_longitude REAL, topocentric_elevation REAL,
    topocentric_azimuth REAL, orbital_range_km REAL, doppler_shift_khz REAL,
    ambient_temp_c REAL, arctic_wind_chill_c REAL, dew_point_c REAL, vapor_pressure_hpa REAL,
    vpd_hpa REAL, mixing_ratio_g_kg REAL, air_density_kg_m3 REAL, theta_k REAL, theta_e_k REAL,
    lcl_altitude_m REAL, coriolis_f_s1 REAL, sky_grey_opacity_pct REAL, cloud_optical_depth REAL,
    solar_transmittance REAL, atmospheric_moisture_rh REAL, barometric_pressure_hpa REAL,
    wind_speed_kmh REAL, wind_dir_deg REAL, radar_frame_utc TEXT, radar_dbz_est REAL,
    rain_rate_mm_h REAL, carrier_freq_mhz REAL, wavelength_m REAL, fspl_db REAL,
    transistor_duty_ratio REAL, spectral_peak_hz REAL, e21_spatial_energy REAL,
    x3_spectral_moment REAL, bc2x_coupling_coeff REAL, bd_dynamics_peak REAL,
    omega_acid_complexity REAL, algo_132_em_yy_4dd REAL, forecast_1d_wc_c REAL,
    forecast_3d_wc_c REAL, forecast_1w_wc_c REAL, forecast_1m_wc_c REAL,
    warning_level_num INTEGER, warning_level_label TEXT, ai_trend TEXT,
    ai_learning_summary TEXT, ai_recommended_duty_shift REAL
);
CREATE INDEX IF NOT EXISTS idx_polar_v8_ts_node ON polar_telemetry_stream(utc_timestamp, node_location);
"""


@dataclass(frozen=True)
class SatelliteSnapshot:
    name: str
    sub_lat: float
    sub_lon: float
    alt_deg: float
    az_deg: float
    range_km: float
    doppler_khz: float
    fspl_db: float
    track_lons: np.ndarray
    track_lats: np.ndarray


@dataclass(frozen=True)
class ForecastBundle:
    hours: np.ndarray
    wc_median: np.ndarray
    wc_low: np.ndarray
    wc_high: np.ndarray
    grey_proj: np.ndarray
    omega_proj: np.ndarray
    live_hours: np.ndarray
    live_wc: np.ndarray
    fc_1d_wc: float
    fc_3d_wc: float
    fc_1w_wc: float
    fc_1m_wc: float


@dataclass(frozen=True)
class SkyViewBundle:
    node_name: str
    lat: float
    lon: float
    zoom: int
    basemap_kind: str
    basemap_img: Optional[QImage]
    coverage_mask: Optional[QImage]
    radar_frames: list[tuple[str, QImage]]
    status_text: str


@dataclass(frozen=True)
class CycleBundle:
    cycle: int
    packet: TelemetryPacket
    t_axis: np.ndarray
    ch_preview: np.ndarray
    gate_wave: np.ndarray
    freqs: np.ndarray
    psd_db: np.ndarray
    ch_rms: np.ndarray
    sat_snapshots: list[SatelliteSnapshot]
    forecast: ForecastBundle
    vertical_profile: VerticalProfile
    live_obs: Optional[LiveWeatherObs]
    ai_advice: AIAdviceBundle


# ==============================================================================
# 3. ATMOSPHERIC PHYSICS, NUMERICAL METHODS & HELPERS
# ==============================================================================

class AtmosphericPhysics:
    @staticmethod
    def saturation_vapor_pressure_hpa(temp_c: float) -> float:
        return 6.1094 * math.exp((17.625 * temp_c) / (temp_c + 243.04))

    @classmethod
    def dew_point_and_vp(cls, temp_c: float, rh_pct: float) -> tuple[float, float, float]:
        rh = max(1.0, min(100.0, rh_pct))
        e_s = cls.saturation_vapor_pressure_hpa(temp_c)
        e_act = e_s * (rh / 100.0)
        gamma = math.log(rh / 100.0) + ((17.625 * temp_c) / (243.04 + temp_c))
        td = (243.04 * gamma) / max(17.625 - gamma, 1e-6)
        return td, e_act, max(0.0, e_s - e_act)

    @staticmethod
    def mixing_ratio_and_q(pressure_hpa: float, vp_hpa: float) -> tuple[float, float]:
        w = EPSILON_MOLAR * (vp_hpa / max(10.0, pressure_hpa - vp_hpa))
        return w * 1000.0, w / (1.0 + w)

    @staticmethod
    def virtual_temp_and_density(temp_c: float, pressure_hpa: float, q_kg_kg: float) -> tuple[float, float]:
        tv_k = (temp_c + 273.15) * (1.0 + 0.61 * q_kg_kg)
        return tv_k, (pressure_hpa * 100.0) / max(1.0, R_DRY_AIR * tv_k)

    @staticmethod
    def lcl_bolton_1980(temp_c: float, rh_pct: float) -> tuple[float, float]:
        t_k = temp_c + 273.15
        rh = max(1.0, min(100.0, rh_pct))
        denom = (1.0 / max(t_k - 55.0, 50.0)) - (math.log(rh / 100.0) / 2840.0)
        t_lcl_c = min(temp_c, (1.0 / max(denom, 1e-6)) + 55.0 - 273.15)
        return t_lcl_c, max(0.0, (temp_c - t_lcl_c) * 125.0)

    @staticmethod
    def potential_temperatures(temp_c: float, pressure_hpa: float, w_kg_kg: float, t_lcl_c: float) -> tuple[float, float]:
        theta = (temp_c + 273.15) * ((1000.0 / max(100.0, pressure_hpa)) ** KAPPA_DRY)
        w_g = w_kg_kg * 1000.0
        exp_t = ((3.376 / max(150.0, t_lcl_c + 273.15)) - 0.00254) * w_g * (1.0 + 0.00081 * w_g)
        return theta, theta * math.exp(max(-1.0, min(2.0, exp_t)))

    @staticmethod
    def wind_chill_c(temp_c: float, wind_kmh: float) -> float:
        if temp_c > 10.0 or wind_kmh < 4.8:
            return temp_c
        v016 = max(0.0, wind_kmh) ** 0.16
        return 13.12 + (0.6215 * temp_c) - (11.37 * v016) + (0.3965 * temp_c * v016)

    @staticmethod
    def wind_uv_from_met(speed_kmh: float, dir_deg: float) -> tuple[float, float]:
        s_ms, rad = speed_kmh / 3.6, math.radians(dir_deg)
        return -s_ms * math.sin(rad), -s_ms * math.cos(rad)

    @staticmethod
    def coriolis_parameter(lat_deg: float) -> float:
        return 2.0 * EARTH_OMEGA_RAD_S * math.sin(math.radians(lat_deg))

    @staticmethod
    def cloud_optical_depth_and_transmittance(cloud_pct: float, zenith_deg: float = 68.0) -> tuple[float, float]:
        tau = max(0.05, -math.log(max(1.0 - max(0.01, min(0.998, cloud_pct / 100.0)), 0.01)) * 0.45)
        return tau, math.exp(-tau / max(0.15, math.cos(math.radians(zenith_deg))))

    @staticmethod
    def marshall_palmer_rain_rate(dbz: float, a: float = 200.0, b: float = 1.6) -> float:
        return 0.0 if dbz < 12.0 else float(((10.0 ** (dbz / 10.0)) / a) ** (1.0 / b))

    @staticmethod
    def fspl_db(range_km: float, freq_mhz: float) -> float:
        return 20.0 * math.log10(max(0.01, range_km)) + 20.0 * math.log10(max(1.0, freq_mhz)) + 32.44

    @staticmethod
    def evaluate_warning_level(
        wc_c: float, wind_kmh: float, pressure_hpa: float, radar_dbz: float, opacity_pct: float, cold_bias_c: float
    ) -> tuple[int, str, str]:
        score = 0
        trig: list[str] = []
        for thr, lv, txt in ((-45, 5, "Extreme chill"), (-34, 4, "Severe chill"), (-22, 3, "Deep-freeze chill"), (-10, 2, "Sub-freezing"), (0, 1, "Frost line")):
            if wc_c <= thr:
                score = max(score, lv); trig.append(f"{txt} ({wc_c:.1f}°C)"); break
        for thr, lv, txt in ((52, 5, "Violent radar core"), (42, 4, "Heavy radar echo"), (30, 3, "Moderate precip cell"), (18, 1, "Light precip return")):
            if radar_dbz >= thr:
                score = max(score, lv); trig.append(f"{txt} ({radar_dbz:.0f} dBZ)"); break
        for thr, lv, txt in ((85, 5, "Storm-force wind"), (62, 4, "Gale-force wind"), (42, 3, "Strong sustained wind"), (28, 1, "Brisk wind")):
            if wind_kmh >= thr:
                score = max(score, lv); trig.append(f"{txt} ({wind_kmh:.0f} km/h)"); break
        if pressure_hpa <= 968.0:
            score = max(score, 4); trig.append(f"Deep cyclone ({pressure_hpa:.0f} hPa)")
        elif pressure_hpa <= 988.0:
            score = max(score, 2); trig.append(f"Low trough ({pressure_hpa:.0f} hPa)")
        if opacity_pct >= 90.0:
            score = max(score, 1); trig.append(f"Dense overcast ({opacity_pct:.0f}%)")
        if abs(cold_bias_c) >= 12.0:
            trig.append(f"Modeled cryo bias ({cold_bias_c:+.0f}°C)")
        return score, WARNING_LEVELS[score][0], ("; ".join(trig) if trig else "All metrics nominal")

    @classmethod
    def hypsometric_profile(
        cls, sfc_temp_c: float, sfc_rh_pct: float, sfc_press_hpa: float,
        low_cloud_pct: float, mid_cloud_pct: float, high_cloud_pct: float,
        wind10_kmh: float, wind10_dir_deg: float, wind100_kmh: float, wind100_dir_deg: float,
    ) -> VerticalProfile:
        p_sfc = max(350.0, sfc_press_hpa)
        p_levels = np.array([1000, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400, 350, 300, 250, 200], dtype=np.float64)
        t_lcl_c, z_lcl_m = cls.lcl_bolton_1980(sfc_temp_c, sfc_rh_pct)
        z_lcl_km = z_lcl_m / 1000.0
        scale_h = (R_DRY_AIR * max(200.0, sfc_temp_c + 273.15) / GRAVITY_M_S2) / 1000.0
        p_lcl = p_sfc * math.exp(-z_lcl_km / max(6.0, scale_h))
        td_sfc, _, _ = cls.dew_point_and_vp(sfc_temp_c, sfc_rh_pct)

        temps, dew_pts, alts_km, w_spd, w_dir = (np.empty_like(p_levels) for _ in range(5))
        for i, p in enumerate(p_levels):
            z = max(0.0, scale_h * math.log(p_sfc / p))
            alts_km[i] = z
            if z <= z_lcl_km:
                t_z, td_z = sfc_temp_c - 9.4 * z, td_sfc - 1.8 * z
            else:
                inv = 3.2 * math.exp(-((z - 0.6) ** 2) / 0.25) if sfc_temp_c < -15.0 else 0.0
                t_z = (sfc_temp_c - 9.4 * z_lcl_km) - 6.2 * (z - z_lcl_km) + inv
                deck = low_cloud_pct if z < 2.2 else (mid_cloud_pct if z < 6.2 else high_cloud_pct)
                td_z = t_z - max(0.6, (100.0 - deck) * 0.14 + (z * 0.4))
            temps[i] = max(-78.0, t_z)
            dew_pts[i] = min(temps[i], max(-88.0, td_z))
            if z <= 0.12:
                w_spd[i], w_dir[i] = wind10_kmh, wind10_dir_deg
            elif z <= 0.9:
                w_spd[i], w_dir[i] = wind100_kmh + (z - 0.12) * 18.0, (wind100_dir_deg + z * 12.0) % 360.0
            else:
                w_spd[i] = wind100_kmh + 14.0 + 78.0 * math.exp(-((z - 9.2) ** 2) / 14.0)
                w_dir[i] = (wind100_dir_deg + min(55.0, z * 6.0)) % 360.0

        freezing_alt: Optional[float] = None
        for i in range(len(temps) - 1):
            if temps[i] >= 0.0 >= temps[i + 1]:
                d = temps[i] - temps[i + 1]
                freezing_alt = float(alts_km[i] + (0.0 if abs(d) < 1e-6 else temps[i] / d) * (alts_km[i + 1] - alts_km[i]))
                break

        return VerticalProfile(p_levels, alts_km, temps, dew_pts, w_spd, w_dir, float(p_lcl), float(z_lcl_km), float(t_lcl_c), freezing_alt, low_cloud_pct, mid_cloud_pct, high_cloud_pct)


def marching_squares_isolines(field: np.ndarray, levels: list[float], xs: np.ndarray, ys: np.ndarray) -> list[tuple[float, list[tuple[float, float, float, float]]]]:
    ny, nx = field.shape
    edges_map = {
        0: [], 1: [(3, 0)], 2: [(0, 1)], 3: [(3, 1)], 4: [(1, 2)], 5: [(3, 2), (0, 1)],
        6: [(0, 2)], 7: [(3, 2)], 8: [(3, 2)], 9: [(0, 2)], 10: [(3, 0), (1, 2)],
        11: [(1, 2)], 12: [(3, 1)], 13: [(0, 1)], 14: [(3, 0)], 15: [],
    }
    def ip(a: float, b: float, va: float, vb: float, lv: float) -> float:
        d = vb - va
        return a + (0.5 if abs(d) < 1e-12 else max(0.0, min(1.0, (lv - va) / d))) * (b - a)
    out = []
    for lv in levels:
        segs = []
        for j in range(ny - 1):
            y0, y1 = float(ys[j]), float(ys[j + 1])
            for i in range(nx - 1):
                v00, v10, v11, v01 = float(field[j, i]), float(field[j, i + 1]), float(field[j + 1, i + 1]), float(field[j + 1, i])
                idx = (1 if v00 >= lv else 0) | (2 if v10 >= lv else 0) | (4 if v11 >= lv else 0) | (8 if v01 >= lv else 0)
                es = edges_map[idx]
                if not es:
                    continue
                x0, x1 = float(xs[i]), float(xs[i + 1])
                pts = {0: (ip(x0, x1, v00, v10, lv), y0), 1: (x1, ip(y0, y1, v10, v11, lv)), 2: (ip(x0, x1, v01, v11, lv), y1), 3: (x0, ip(y0, y1, v00, v01, lv))}
                for ea, eb in es:
                    segs.append((pts[ea][0], pts[ea][1], pts[eb][0], pts[eb][1]))
        out.append((lv, segs))
    return out


def split_antimeridian(lons: np.ndarray, lats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if lons.size < 2:
        return lons, lats
    jumps = np.where(np.abs(np.diff(lons)) > 180.0)[0] + 1
    return (lons, lats) if jumps.size == 0 else (np.insert(lons, jumps, np.nan), np.insert(lats, jumps, np.nan))


def latlon_to_tile_float(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    n = 2**zoom
    lat_c = max(-85.05112878, min(85.05112878, lat))
    return ((lon + 180.0) / 360.0) * n, (1.0 - math.asinh(math.tan(math.radians(lat_c))) / math.pi) * 0.5 * n


def safe_float(val: object, fallback: float) -> float:
    try:
        return fallback if val is None else float(val)
    except (TypeError, ValueError):
        return fallback


def fetch_url_cached(url: str, ttl_seconds: float, timeout: float = 10.0) -> bytes:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cp = CACHE_DIR / f"{hashlib.sha256(url.encode('utf-8')).hexdigest()[:24]}.bin"
    if cp.exists() and (time.time() - cp.stat().st_mtime) <= ttl_seconds:
        return cp.read_bytes()
    req = urllib.request.Request(url, headers={"User-Agent": APP_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        tmp = cp.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(cp)
        return data
    except Exception:
        if cp.exists():
            return cp.read_bytes()
        raise


def darken_basemap(img: QImage) -> QImage:
    argb = img.convertToFormat(QImage.Format.Format_ARGB32)
    ptr = argb.bits(); ptr.setsize(argb.sizeInBytes())
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((argb.height(), argb.width(), 4)).copy()
    inv = 255.0 - (0.299 * arr[:, :, 2] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 0])
    arr[:, :, 2] = np.clip(inv * 0.12 + 5.0, 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(inv * 0.22 + 10.0, 0, 255).astype(np.uint8)
    arr[:, :, 0] = np.clip(inv * 0.35 + 18.0, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    arr_c = np.ascontiguousarray(arr)
    return QImage(arr_c.data, argb.width(), argb.height(), argb.bytesPerLine(), QImage.Format.Format_ARGB32).copy()


def estimate_mean_dbz_near_center(radar_img: Optional[QImage]) -> float:
    if radar_img is None or radar_img.isNull():
        return 0.0
    img = radar_img.convertToFormat(QImage.Format.Format_ARGB32)
    w, h = img.width(), img.height()
    cx, cy, r = w // 2, h // 2, max(14, min(w, h) // 9)
    vals = [
        10.0 + ((0.30 * c.red() + 0.59 * c.green() + 0.11 * c.blue()) / 255.0) * 55.0
        for y in range(max(0, cy - r), min(h, cy + r), 3)
        for x in range(max(0, cx - r), min(w, cx + r), 3)
        if (c := img.pixelColor(x, y)).alpha() > 25
    ]
    return float(np.percentile(vals, 85)) if vals else 0.0


def compute_omega_and_132(
    tensor: np.ndarray, sfreq: float, alt_deg: float, wc_c: float, sky_op: float, rh: float, duty: float
) -> tuple[float, float, float, float, float, float, float, np.ndarray, np.ndarray]:
    clean = np.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    freqs, psd = signal.welch(clean[0], fs=sfreq, window="hann", nperseg=min(512, clean.shape[1]))
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-24))
    peak_hz = float(freqs[int(np.argmax(psd))])
    e21 = float(np.mean(clean * clean))
    q75, q25 = np.percentile(clean, [75, 25])
    x3 = float(q75 - q25)
    bc2x = float(np.std(clean) / (np.mean(np.abs(clean)) + 1e-12))
    bd = float(np.max(clean) - np.min(clean))
    pw = 1.0 + abs(wc_c) * 0.001 + 0.002 * max(0.0, alt_deg) + 0.25 * duty + 0.0015 * sky_op
    omega = float(((e21 * x3 * bc2x * pw) + (21.0 * bd * bd)) * 1e12)
    em = np.sqrt(np.mean(np.square(clean), axis=1))
    yy = np.mean(np.abs(np.gradient(clean, axis=1)), axis=1) * (1.0 + rh * 0.01)
    d4 = np.mean(np.abs(np.diff(clean, n=4, axis=1)), axis=1)
    algo_132 = float((np.mean(132.0 * (em * yy) * (4.0 * d4)) * 1e18) + (286.0 * (pw * 1e-2)) + 91.0)
    return peak_hz, e21, x3, bc2x, bd, omega, algo_132, freqs, psd_db


def compute_multi_horizon_forecast(
    wc_hist: list[float], grey_hist: list[float], omega_hist: list[float],
    horizon_h: int, ai: AIAdviceBundle, live_obs: Optional[LiveWeatherObs], cold_bias_c: float,
) -> ForecastBundle:
    full_h = np.linspace(0.0, 720.0, 241)
    if len(wc_hist) >= 6:
        y = np.asarray(wc_hist[-30:], dtype=np.float64)
        slope = float(np.polyfit(np.arange(y.size, dtype=np.float64), y, 1)[0])
        base_wc, sigma = float(y[-1]), max(1.4, float(np.std(y)))
    else:
        slope, base_wc, sigma = -0.04, (wc_hist[-1] if wc_hist else -5.0), 2.0

    ai_h = np.array([0.0, 24.0, 72.0, 168.0, 720.0])
    ai_d = np.array([0.0, ai.pred_1d_wc_delta_c, ai.pred_3d_wc_delta_c, ai.pred_1w_wc_delta_c, ai.pred_1m_wc_delta_c])
    wc_full = (
        base_wc
        + slope * 6.0 * (1.0 - np.exp(-full_h / 48.0))
        + 2.2 * np.sin(2.0 * np.pi * full_h / 24.0) * np.exp(-full_h / 500.0)
        + 3.1 * np.sin(2.0 * np.pi * full_h / 204.0)
        + np.interp(full_h, ai_h, ai_d)
    )
    spread = sigma * np.minimum(5.2, np.sqrt(1.0 + (full_h / 24.0)) * 0.85)
    base_g = grey_hist[-1] if grey_hist else 68.0
    grey_full = np.clip(base_g + 6.5 * np.cos(2.0 * np.pi * full_h / 48.0) + 4.0 * np.sin(full_h / 110.0), 5.0, 99.5)
    base_om = omega_hist[-1] if omega_hist else 12.0
    om_full = np.maximum(0.1, base_om + np.abs(wc_full - base_wc) * 0.08)

    def at_h(t_h: float) -> float:
        return float(wc_full[int(np.argmin(np.abs(full_h - t_h)))])

    m = full_h <= float(horizon_h)
    if live_obs is not None and live_obs.hourly_hours.size > 0:
        lm = live_obs.hourly_hours <= float(horizon_h)
        lh, lwc = live_obs.hourly_hours[lm], live_obs.hourly_wc_c[lm] + cold_bias_c
    else:
        lh, lwc = np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    return ForecastBundle(full_h[m], wc_full[m], (wc_full - spread)[m], (wc_full + spread)[m], grey_full[m], om_full[m], lh, lwc, at_h(24.0), at_h(72.0), at_h(168.0), at_h(720.0))


# ==============================================================================
# 4. ASYNCHRONOUS WORKERS (QTHREADS)
# ==============================================================================

class WeatherFeedWorker(QThread):
    weather_ready = pyqtSignal(object)
    status_msg = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._q: queue.Queue[tuple[str, float, float, bool]] = queue.Queue(maxsize=8)
        self._stop_evt = threading.Event()
        self._cache: dict[str, tuple[float, LiveWeatherObs]] = {}

    def request_node(self, node_name: str, lat: float, lon: float, force: bool = False) -> None:
        try:
            self._q.put_nowait((node_name, lat, lon, force))
        except queue.Full:
            try:
                self._q.get_nowait(); self._q.put_nowait((node_name, lat, lon, force))
            except queue.Empty:
                pass

    def stop(self) -> None:
        self._stop_evt.set(); self.wait(3000)

    def run(self) -> None:
        while not self._stop_evt.is_set():
            try:
                node_name, lat, lon, force = self._q.get(timeout=0.3)
            except queue.Empty:
                continue
            now = time.monotonic()
            cached = self._cache.get(node_name)
            if cached and not force and (now - cached[0]) < 180.0:
                self.weather_ready.emit(cached[1]); continue
            url = (
                f"{OPEN_METEO_URL}?latitude={lat:.4f}&longitude={lon:.4f}"
                "&current=temperature_2m,relative_humidity_2m,dew_point_2m,apparent_temperature,"
                "pressure_msl,surface_pressure,cloud_cover,wind_speed_10m,wind_direction_10m,"
                "wind_gusts_10m,precipitation,rain,snowfall,weather_code"
                "&hourly=temperature_2m,wind_speed_10m,wind_direction_10m,wind_speed_100m,"
                "wind_direction_100m,cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,shortwave_radiation"
                "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max"
                "&forecast_days=7&timezone=UTC"
            )
            try:
                data = json.loads(fetch_url_cached(url, ttl_seconds=0 if force else 180.0, timeout=10.0).decode("utf-8"))
                cur, hr, dy = data.get("current", {}) or {}, data.get("hourly", {}) or {}, data.get("daily", {}) or {}
                temps, winds, clouds = hr.get("temperature_2m", []) or [], hr.get("wind_speed_10m", []) or [], hr.get("cloud_cover", []) or []
                c_lo, c_mi, c_hi = hr.get("cloud_cover_low", []) or [], hr.get("cloud_cover_mid", []) or [], hr.get("cloud_cover_high", []) or []
                w100, wd100, swr = hr.get("wind_speed_100m", []) or [], hr.get("wind_direction_100m", []) or [], hr.get("shortwave_radiation", []) or []
                n = min(len(temps), len(winds), len(clouds))
                if n > 0:
                    h_hours = np.arange(n, dtype=np.float64)
                    h_wc = np.array([AtmosphericPhysics.wind_chill_c(safe_float(temps[i], 0.0), safe_float(winds[i], 10.0)) for i in range(n)], dtype=np.float64)
                    h_cl = np.array([safe_float(clouds[i], 50.0) for i in range(n)], dtype=np.float64)
                else:
                    h_hours, h_wc, h_cl = np.array([]), np.array([]), np.array([])
                d_max, d_min = dy.get("temperature_2m_max", []) or [], dy.get("temperature_2m_min", []) or []
                d_pcp, d_wnd = dy.get("precipitation_sum", []) or [], dy.get("wind_speed_10m_max", []) or []
                daily_str = (
                    f"7d Hi/Lo: {max(safe_float(x, 0) for x in d_max):.1f}°/{min(safe_float(x, 0) for x in d_min):.1f}°C | "
                    f"ΣPcp {sum(safe_float(x, 0) for x in d_pcp):.1f}mm | MaxW {max(safe_float(x, 0) for x in d_wnd):.0f}km/h"
                ) if d_max and d_min else "7d summary unavailable"
                idx_now = min(max(0, datetime.now(timezone.utc).hour), max(0, n - 1))
                ctot, w10, wd10 = safe_float(cur.get("cloud_cover"), 50.0), safe_float(cur.get("wind_speed_10m"), 15.0), safe_float(cur.get("wind_direction_10m"), 270.0)
                obs = LiveWeatherObs(
                    node_name=node_name, lat=lat, lon=lon,
                    fetched_utc=str(cur.get("time", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"))),
                    temp_c=safe_float(cur.get("temperature_2m"), 0.0), apparent_c=safe_float(cur.get("apparent_temperature"), -2.0),
                    dew_point_c=safe_float(cur.get("dew_point_2m"), -3.0), rh_pct=safe_float(cur.get("relative_humidity_2m"), 76.0),
                    pressure_msl_hpa=safe_float(cur.get("pressure_msl"), 1013.2), surface_pressure_hpa=safe_float(cur.get("surface_pressure"), 1008.0),
                    cloud_cover_pct=ctot,
                    cloud_low_pct=safe_float(c_lo[idx_now] if idx_now < len(c_lo) else None, ctot * 0.6),
                    cloud_mid_pct=safe_float(c_mi[idx_now] if idx_now < len(c_mi) else None, ctot * 0.4),
                    cloud_high_pct=safe_float(c_hi[idx_now] if idx_now < len(c_hi) else None, ctot * 0.3),
                    wind_speed_kmh=w10, wind_dir_deg=wd10,
                    wind_speed_100m_kmh=safe_float(w100[idx_now] if idx_now < len(w100) else None, w10 * 1.35),
                    wind_dir_100m_deg=safe_float(wd100[idx_now] if idx_now < len(wd100) else None, (wd10 + 14.0) % 360.0),
                    wind_gusts_kmh=safe_float(cur.get("wind_gusts_10m"), w10 * 1.4),
                    precip_mm=safe_float(cur.get("precipitation"), 0.0), rain_mm=safe_float(cur.get("rain"), 0.0),
                    snowfall_cm=safe_float(cur.get("snowfall"), 0.0),
                    shortwave_wm2=safe_float(swr[idx_now] if idx_now < len(swr) else None, 0.0),
                    weather_code=int(safe_float(cur.get("weather_code"), 0)),
                    hourly_hours=h_hours, hourly_wc_c=h_wc, hourly_cloud_pct=h_cl, daily_summary=daily_str,
                )
                self._cache[node_name] = (now, obs)
                self.weather_ready.emit(obs)
                self.status_msg.emit(f"Open-Meteo live obs: {node_name} (T={obs.temp_c:.1f}°C, MSL={obs.pressure_msl_hpa:.1f} hPa)")
            except Exception as exc:
                self.status_msg.emit(f"Open-Meteo error ({node_name}): {type(exc).__name__}")


class DopplerSkyViewWorker(QThread):
    skyview_ready = pyqtSignal(object)
    status_msg = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._q: queue.Queue[tuple[str, float, float, int, str, int, bool]] = queue.Queue(maxsize=4)
        self._stop_evt = threading.Event()
        self._manifest_cache: Optional[tuple[float, dict]] = None

    def request_view(self, node_name: str, lat: float, lon: float, zoom: int, basemap_kind: str, frame_count: int = 8, force: bool = False) -> None:
        item = (node_name, lat, lon, max(2, min(RAINVIEWER_MAX_ZOOM, int(zoom))), basemap_kind, max(1, min(12, frame_count)), force)
        while True:
            try:
                self._q.put_nowait(item); break
            except queue.Full:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    pass

    def stop(self) -> None:
        self._stop_evt.set(); self.wait(3000)

    def _stitch_3x3(self, lat: float, lon: float, zoom: int, fetcher: Callable[[int, int, int], Optional[QImage]], ts: int = 256, out_s: int = 512) -> QImage:
        fx, fy = latlon_to_tile_float(lat, lon, zoom)
        cx, cy = int(math.floor(fx)), int(math.floor(fy))
        sx, sy, n = (fx - cx) * ts, (fy - cy) * ts, 2**zoom
        canvas = QImage(ts * 3, ts * 3, QImage.Format.Format_ARGB32)
        canvas.fill(Qt.GlobalColor.transparent)
        painter = QPainter(canvas)
        for dy in (-1, 0, 1):
            ty = cy + dy
            if 0 <= ty < n:
                for dx in (-1, 0, 1):
                    img = fetcher(zoom, (cx + dx) % n, ty)
                    if img is not None and not img.isNull():
                        if img.width() != ts or img.height() != ts:
                            img = img.scaled(ts, ts, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
                        painter.drawImage((dx + 1) * ts, (dy + 1) * ts, img)
        painter.end()
        return canvas.copy(
            max(0, min(canvas.width() - out_s, int(round(ts + sx - out_s * 0.5)))),
            max(0, min(canvas.height() - out_s, int(round(ts + sy - out_s * 0.5)))),
            out_s, out_s,
        )

    def _load_qimg(self, url: str, ttl: float) -> Optional[QImage]:
        try:
            img = QImage()
            return img if img.loadFromData(fetch_url_cached(url, ttl_seconds=ttl, timeout=9.0)) else None
        except Exception:
            return None

    def _get_manifest(self, force: bool) -> Optional[dict]:
        now = time.monotonic()
        if not force and self._manifest_cache and (now - self._manifest_cache[0]) < 300.0:
            return self._manifest_cache[1]
        try:
            m = json.loads(fetch_url_cached(RAINVIEWER_MANIFEST_URL, ttl_seconds=0 if force else 300.0, timeout=10.0).decode("utf-8"))
            self._manifest_cache = (now, m); return m
        except Exception:
            return self._manifest_cache[1] if self._manifest_cache else None

    def run(self) -> None:
        while not self._stop_evt.is_set():
            try:
                node_name, lat, lon, zoom, bkind, fcount, force = self._q.get(timeout=0.3)
            except queue.Empty:
                continue
            self.status_msg.emit(f"Syncing SkyView ({bkind}, z={zoom}, {fcount} fr) for {node_name}...")
            base_img, bnote = None, "Grid"
            if bkind == "NASA_GIBS":
                base_img = self._stitch_3x3(lat, lon, zoom, lambda z, tx, ty: self._load_qimg(NASA_GIBS_BLUEMARBLE_TMPL.format(z=z, y=ty, x=tx), 30 * 86400))
                bnote = "NASA GIBS"
            elif bkind == "OSM_DARK":
                base_img = self._stitch_3x3(lat, lon, zoom, lambda z, tx, ty: darken_basemap(t) if (t := self._load_qimg(OSM_TILE_TMPL.format(z=z, x=tx, y=ty), 7 * 86400)) is not None else None)
                bnote = "OSM Dark"

            radar_frames: list[tuple[str, QImage]] = []
            cov_mask: Optional[QImage] = None
            manifest = self._get_manifest(force)
            if manifest and isinstance(manifest.get("radar"), dict):
                host = str(manifest.get("host", "https://tilecache.rainviewer.com")).rstrip("/")
                cov_mask = self._stitch_3x3(lat, lon, zoom, lambda z, tx, ty, h=host: self._load_qimg(f"{h}/v2/coverage/0/256/{z}/{tx}/{ty}/0/0_0.png", 7 * 86400))
                for frame in (manifest["radar"].get("past", []) or [])[-fcount:]:
                    if self._stop_evt.is_set():
                        break
                    path = str(frame.get("path", "")).strip()
                    if not path:
                        continue
                    ts_str = datetime.fromtimestamp(int(frame.get("time", 0)), tz=timezone.utc).strftime("%H:%MZ")
                    f_img = self._stitch_3x3(lat, lon, zoom, lambda z, tx, ty, p=path, h=host: self._load_qimg(f"{h}{p}/256/{z}/{tx}/{ty}/{RAINVIEWER_COLOR_UNIVERSAL_BLUE}/{RAINVIEWER_OPTIONS}.png", 600.0))
                    radar_frames.append((ts_str, f_img))
            rnote = f"{len(radar_frames)} fr ({radar_frames[0][0]}–{radar_frames[-1][0]})" if radar_frames else "No frames"
            status = f"{bnote} | RainViewer: {rnote}"
            self.skyview_ready.emit(SkyViewBundle(node_name, lat, lon, zoom, bkind, base_img, cov_mask, radar_frames, status))
            self.status_msg.emit(f"SkyView ready: {node_name} [{status}]")


class PersistenceWorker(QThread):
    status_msg = pyqtSignal(str)

    def __init__(self, db_path: str, log_path: str, jsonl_path: str, udp_host: str, udp_port: int) -> None:
        super().__init__()
        self.db_path, self.log_path, self.jsonl_path = db_path, log_path, jsonl_path
        self.udp_target = (udp_host, udp_port)
        self._q: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=256)
        self._stop_evt = threading.Event()
        self.rows_written = 0

    def enqueue_packet(self, packet: TelemetryPacket, send_udp: bool) -> None:
        try:
            self._q.put_nowait(("packet", (packet, send_udp)))
        except queue.Full:
            pass

    def request_flush(self) -> None:
        try:
            self._q.put_nowait(("flush", None))
        except queue.Full:
            pass

    def stop(self) -> None:
        self._stop_evt.set()
        try:
            self._q.put_nowait(("stop", None))
        except queue.Full:
            pass
        self.wait(3000)

    def run(self) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.executescript(SCHEMA_SQL); conn.commit()
        cur = conn.cursor()
        jfh = Path(self.jsonl_path).open("a", encoding="utf-8")
        logger = logging.getLogger("PolarOmegaV8")
        logger.setLevel(logging.INFO); logger.handlers.clear()
        handler = RotatingFileHandler(self.log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        pending: list[tuple] = []

        def flush_db() -> None:
            if pending:
                cur.executemany(INSERT_SQL, pending); conn.commit()
                self.rows_written += len(pending); pending.clear()
                self.status_msg.emit(f"SQLite WAL flushed — {self.rows_written} rows")

        try:
            while not self._stop_evt.is_set() or not self._q.empty():
                try:
                    kind, payload = self._q.get(timeout=0.25)
                except queue.Empty:
                    continue
                if kind == "stop":
                    break
                if kind == "flush":
                    flush_db(); continue
                pk, send_udp = payload  # type: ignore[misc]
                pending.append(astuple(pk))
                if len(pending) >= BATCH_SIZE:
                    flush_db()
                raw = json.dumps({f: getattr(pk, f) for f in PACKET_FIELDS}, separators=(",", ":"))
                jfh.write(raw + "\n"); jfh.flush()
                if send_udp:
                    try:
                        sock.sendto(raw.encode("utf-8"), self.udp_target)
                    except OSError:
                        pass
                logger.info("L%d-%s node=%s wc=%.1fC dbz=%.1f 1D=%.1f 3D=%.1f 1W=%.1f 1M=%.1f",
                            pk.warning_level_num, pk.warning_level_label, pk.node_location,
                            pk.arctic_wind_chill_c, pk.radar_dbz_est,
                            pk.forecast_1d_wc_c, pk.forecast_3d_wc_c, pk.forecast_1w_wc_c, pk.forecast_1m_wc_c)
        finally:
            flush_db(); conn.close(); jfh.close(); sock.close(); handler.close()


class AIAnalystWorker(QThread):
    """Gemini Interactions API multi-horizon analyst, theory advisor & Q&A console."""

    advice_ready = pyqtSignal(object)  # AIAdviceBundle
    qa_ready = pyqtSignal(str)
    auth_status = pyqtSignal(bool, str)

    def __init__(self, model_name: str, initial_key: str = "") -> None:
        super().__init__()
        self._lock = threading.Lock()
        self.model_name = model_name
        self._client = None
        self._last_interaction_id: Optional[str] = None
        self._last_node = ""
        self._q: queue.Queue[tuple[str, dict]] = queue.Queue(maxsize=4)
        self._stop_evt = threading.Event()
        key = initial_key.strip() or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        if key:
            self.configure_client_async(key, model_name, verify=False)

    def reset_context(self) -> None:
        with self._lock:
            self._last_interaction_id = None

    def configure_client_async(self, api_key: str, model_name: str, verify: bool = True) -> None:
        threading.Thread(target=self._configure_impl, args=(api_key, model_name, verify), daemon=True).start()

    def _configure_impl(self, api_key: str, model_name: str, verify: bool) -> None:
        k, m = api_key.strip(), (model_name.strip() or DEFAULT_GEMINI_MODEL)
        if not GENAI_AVAILABLE:
            with self._lock:
                self._client = None
            self.auth_status.emit(False, "google-genai / pydantic missing — local multi-horizon engine active")
            return
        if not k:
            with self._lock:
                self._client, self.model_name, self._last_interaction_id = None, m, None
            self.auth_status.emit(False, "No API key — local multi-horizon engine active")
            return
        try:
            cli = genai.Client(api_key=k)
            if verify:
                cli.interactions.create(model=m, input="Respond OK", store=False, generation_config={"max_output_tokens": 8})
            with self._lock:
                self._client, self.model_name, self._last_interaction_id = cli, m, None
            self.auth_status.emit(True, f"Connected LIVE ({m})")
        except Exception as exc:
            self.auth_status.emit(False, f"Auth/Model error: {type(exc).__name__}")

    def submit_window(self, node_name: str, lat: float, lon: float, window: list[dict[str, float]],
                      dial_state: dict[str, float], daily_summary: str, use_cloud: bool, stateful: bool) -> None:
        try:
            self._q.put_nowait(("window", {"node": node_name, "lat": lat, "lon": lon, "window": window, "dials": dial_state, "daily_summary": daily_summary, "use_cloud": use_cloud, "stateful": stateful}))
        except queue.Full:
            pass

    def submit_question(self, node_name: str, context_json: str, question: str, use_cloud: bool, stateful: bool) -> None:
        item = ("qa", {"node": node_name, "context": context_json, "question": question, "use_cloud": use_cloud, "stateful": stateful})
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait(); self._q.put_nowait(item)
            except queue.Empty:
                pass

    def stop(self) -> None:
        self._stop_evt.set(); self.wait(3000)

    @staticmethod
    def _extract_text(interaction: object) -> str:
        txt = getattr(interaction, "output_text", None)
        if isinstance(txt, str) and txt.strip():
            return txt
        for step in reversed(getattr(interaction, "steps", None) or []):
            if getattr(step, "type", "") == "model_output":
                for part in getattr(step, "content", None) or []:
                    pt = getattr(part, "text", None)
                    if isinstance(pt, str) and pt.strip():
                        return pt
        raise ValueError("Empty model_output text")

    def _local_heuristic(self, payload: dict, reason: str) -> AIAdviceBundle:
        node, lat, lon = payload["node"], payload["lat"], payload["lon"]
        win, dials, daily_sum = payload["window"], payload["dials"], payload.get("daily_summary", "")
        avg_wc = float(np.mean([h["wind_chill_c"] for h in win]))
        avg_op = float(np.mean([h["sky_opacity_pct"] for h in win]))
        avg_dbz = float(np.mean([h["radar_dbz"] for h in win]))
        avg_p = float(np.mean([h["pressure_hpa"] for h in win]))
        avg_rh = float(np.mean([h["rh_pct"] for h in win]))
        avg_w = float(np.mean([h["wind_kmh"] for h in win]))
        avg_lcl = float(np.mean([h["lcl_m"] for h in win]))
        avg_the = float(np.mean([h["theta_e_k"] for h in win]))
        cb = float(dials.get("cold_emitter_bias_c", 0.0))

        w_lvl, w_lbl, w_trig = AtmosphericPhysics.evaluate_warning_level(avg_wc, avg_w, avg_p, avg_dbz, avg_op, cb)
        d1 = float(np.clip(-0.06 * (avg_op - 60.0) + (avg_p - 1013.0) * -0.05, -7.5, 5.5))
        d3 = float(np.clip(d1 * 1.45 - 0.02 * (abs(lat) - 45.0), -11.0, 7.5))
        d1w = float(np.clip(d3 * 1.25 + math.sin(avg_p * 0.2) * 2.2, -13.5, 9.5))
        d1m = float(np.clip(d1w * 0.72 - 0.08 * max(0.0, abs(lat) - 50.0), -16.0, 11.0))
        trend = "STORMING" if (avg_dbz >= 32.0 or avg_p < 988.0) else ("COOLING" if d1 < -0.9 else ("WARMING" if d1 > 0.9 else "STABLE"))
        shift = float(np.clip(((avg_op - 75.0) * 0.002) - ((avg_wc + 35.0) * 0.001), -0.10, 0.10))
        hemi = "North" if lat >= 0 else "South"

        return AIAdviceBundle(
            summary=f"[{reason}] {node} ({lat:.2f}°, {lon:.2f}°): WC {avg_wc:.1f}°C · {avg_p:.0f} hPa · {avg_op:.0f}% cloud · {avg_dbz:.1f} dBZ.",
            warning_level=w_lvl, warning_label=w_lbl, warning_triggers=w_trig,
            synoptic_analysis=f"MSL pressure averages {avg_p:.1f} hPa with {avg_w:.0f} km/h wind, {avg_rh:.0f}% RH, LCL ~{avg_lcl:.0f} m, and θ_e={avg_the:.0f} K. {daily_sum}",
            pred_1d_summary=f"24h Outlook: Wind chill near {avg_wc + d1:.1f}°C ({d1:+.1f}°C). {'Thick cloud deck damps diurnal swings; track radar echoes.' if avg_op >= 70 else 'Clearer air favors steeper overnight radiative cooling.'}",
            pred_3d_summary=f"3-Day Outlook: Thermal drift toward ~{avg_wc + d3:.1f}°C ({d3:+.1f}°C). {'Trough pattern elevates wind & precip potential.' if avg_p < 1005 else 'High-pressure ridge stabilizes layering.'}",
            pred_1w_summary=f"1-Week Regime: Projected envelope around {avg_wc + d1w:.1f}°C ({d1w:+.1f}°C). Compare against Open-Meteo's dashed 7-day curve in the 1D–1M Forecast tab.",
            pred_1m_summary=f"1-Month Climatological Range (low skill): Central drift ~{avg_wc + d1m:.1f}°C ({d1m:+.1f}°C) with Rossby-wave swings of ±6–12°C. Use for broad regime planning only.",
            pred_1d_wc_delta_c=round(d1, 2), pred_3d_wc_delta_c=round(d3, 2),
            pred_1w_wc_delta_c=round(d1w, 2), pred_1m_wc_delta_c=round(d1m, 2),
            trend=trend, duty_shift=round(shift, 4),
            dial_theory_analysis=(
                f"Active Dial Theory (software simulation model only — cannot change real weather): "
                f"Cryo Bias={cb:+.0f}°C shifts T directly, lowering saturation vapor pressure e_s(T) and raising density ρ; "
                f"Grey Bias={dials.get('grey_opacity_bias_pct', 0):+.0f}% scales Beer-Lambert optical depth τ & shortwave damping; "
                f"RH Bias={dials.get('moisture_bias_pct', 0):+.0f}% lowers Bolton LCL cloud base (~{avg_lcl:.0f} m); "
                f"Press Δ={dials.get('pressure_anomaly_hpa', 0):+.0f} hPa alters θ_e ({avg_the:.0f} K) and the 2D Synoptic isobar dipole."
            ),
            dial_scenario_recipe=(
                f"Simulated cold-pool recipe for {node} ({lat:.2f}°, {lon:.2f}° {hemi}): "
                f"apply preset 'Cold-Air Advection (-14°C)' or set Cryo Bias=-14 to -22°C, Press Δ=+10 to +16 hPa (anticyclonic dome) "
                f"or -22 hPa (storm trough), Grey Bias=+20 to +35%, RH Bias=+15%, and Polar Gain=2.4x. "
                f"For real-atmosphere baseline reading, select 'Neutral Live Obs (Zero Bias)'."
            ),
            recommended_action=("Prepare for severe cold exposure & track live radar warnings." if w_lvl >= 4 else "Monitor Doppler precipitation motion & 24h pressure tendency."),
            mode_badge="LOCAL", interaction_id="", generated_utc=datetime.now(timezone.utc).strftime("%H:%M:%SZ"),
        )

    def _handle_qa(self, client: object, model: str, prev_id: Optional[str], payload: dict) -> None:
        node, q = str(payload["node"]), str(payload["question"]).strip()
        if not payload.get("use_cloud", True) or client is None:
            self.qa_ready.emit(
                f"[Offline Local Analyst · {node}]\nQ: {q}\n\n"
                "Connect a GEMINI_API_KEY in the sidebar for live Gemini Interactions API answers. Local reference:\n"
                "• Cryo Bias (-40..+20°C): shifts ambient temperature in Wind Chill, Dew Point, density ρ & LCL formulas.\n"
                "• Grey Bias (-50..+50%): adjusts Beer-Lambert cloud optical depth τ and radiative transmittance.\n"
                "• Press Δ (-40..+40 hPa): alters MSL barometric field & steepens the Synoptic Marching-Squares isobars.\n"
                "• Important: These dials adjust the numerical simulation only; software cannot physically modify real weather."
            )
            return

        stateful = bool(payload.get("stateful", True))
        prompt = (
            f"You are an expert meteorologist inside the POLAR-AERO OMEGA v8 simulator. "
            f"Active station: {node}. Live telemetry & dial state JSON: {payload['context']}. "
            "Important factual boundary: 'Cold-As-Ice Emitter' dials are software-only simulation parameters "
            "and cannot physically alter real-world weather. Explain atmospheric physics, forecasting, and "
            "how to configure the simulator dials for realistic what-if modeling accurately and concisely.\n\n"
            f"User question: {q}"
        )
        try:
            kwargs: dict[str, object] = {"model": model, "input": prompt, "store": stateful}
            if stateful and prev_id:
                kwargs["previous_interaction_id"] = prev_id
            inter = client.interactions.create(**kwargs)
            inter_id = str(getattr(inter, "id", "") or "")
            if stateful and inter_id:
                with self._lock:
                    self._last_interaction_id = inter_id
            self.qa_ready.emit(f"[LIVE:{model} · {node}]\nQ: {q}\n\n{self._extract_text(inter)}")
        except Exception as exc:
            self.qa_ready.emit(f"[Q&A Error: {type(exc).__name__}] Verify API key, model ID, and network connection.")

    def run(self) -> None:
        while not self._stop_evt.is_set():
            try:
                job_kind, payload = self._q.get(timeout=0.25)
            except queue.Empty:
                continue
            with self._lock:
                client, model = self._client, self.model_name
                node_name = str(payload["node"])
                if node_name != self._last_node:
                    self._last_interaction_id = None; self._last_node = node_name
                prev_id = self._last_interaction_id if payload.get("stateful", True) else None

            if job_kind == "qa":
                self._handle_qa(client, model, prev_id, payload); continue
            if not payload.get("use_cloud", True) or client is None:
                self.advice_ready.emit(self._local_heuristic(payload, "Heuristic" if client is None else "AI paused")); continue

            stateful = bool(payload.get("stateful", True))
            prompt = (
                "You are an elite synoptic meteorologist, atmospheric physicist, and radar analyst. "
                f"Station: {node_name} (Lat {payload['lat']:.4f}, Lon {payload['lon']:.4f}). "
                f"Open-Meteo 7d context: {payload.get('daily_summary', 'N/A')}. "
                f"Rolling observations JSON: {json.dumps(payload['window'])}. "
                f"Simulator dials (NUMERICAL SIMULATION BIASES ONLY — software cannot physically change real weather; "
                f"frame dial advice strictly as theoretical modeling experiments): {json.dumps(payload['dials'])}. "
                "Return strict JSON matching the schema: "
                "summary (1 sentence real-time telemetry state), "
                "warning_level (0=NOMINAL..5=EXTREME), warning_label (exact word), warning_triggers (semicolon list), "
                "synoptic_analysis (2 sentences on pressure, clouds, moisture, theta_e, radar), "
                "pred_1d_summary, pred_3d_summary, pred_1w_summary, pred_1m_summary (note low skill on 1m), "
                "pred_1d_wc_delta_c, pred_3d_wc_delta_c, pred_1w_wc_delta_c, pred_1m_wc_delta_c (floats), "
                "forecast_trend (COOLING|STABLE|WARMING|STORMING), duty_shift ([-0.10, 0.10]), "
                "dial_theory_analysis (atmospheric physics modeled by active dials), "
                "dial_scenario_recipe (simulation-only dial settings to study a cold regime at this GPS zone), "
                "recommended_action."
            )
            try:
                kwargs: dict[str, object] = {
                    "model": model, "input": prompt, "store": stateful,
                    "response_format": {"type": "text", "mime_type": "application/json", "schema": TelemetryAdvice.model_json_schema()},
                }
                if stateful and prev_id:
                    kwargs["previous_interaction_id"] = prev_id
                inter = client.interactions.create(**kwargs)
                parsed = TelemetryAdvice.model_validate_json(self._extract_text(inter))
                inter_id = str(getattr(inter, "id", "") or "")
                if stateful and inter_id:
                    with self._lock:
                        self._last_interaction_id = inter_id
                wl = int(np.clip(parsed.warning_level, 0, 5))
                tr = parsed.forecast_trend.strip().upper()
                self.advice_ready.emit(AIAdviceBundle(
                    summary=parsed.summary.strip(), warning_level=wl, warning_label=WARNING_LEVELS[wl][0],
                    warning_triggers=parsed.warning_triggers.strip(), synoptic_analysis=parsed.synoptic_analysis.strip(),
                    pred_1d_summary=parsed.pred_1d_summary.strip(), pred_3d_summary=parsed.pred_3d_summary.strip(),
                    pred_1w_summary=parsed.pred_1w_summary.strip(), pred_1m_summary=parsed.pred_1m_summary.strip(),
                    pred_1d_wc_delta_c=round(float(np.clip(parsed.pred_1d_wc_delta_c, -15.0, 12.0)), 2),
                    pred_3d_wc_delta_c=round(float(np.clip(parsed.pred_3d_wc_delta_c, -20.0, 15.0)), 2),
                    pred_1w_wc_delta_c=round(float(np.clip(parsed.pred_1w_wc_delta_c, -25.0, 20.0)), 2),
                    pred_1m_wc_delta_c=round(float(np.clip(parsed.pred_1m_wc_delta_c, -30.0, 25.0)), 2),
                    trend=(tr if tr in ("COOLING", "STABLE", "WARMING", "STORMING") else "STABLE"),
                    duty_shift=round(float(np.clip(parsed.duty_shift, -0.10, 0.10)), 4),
                    dial_theory_analysis=parsed.dial_theory_analysis.strip(),
                    dial_scenario_recipe=parsed.dial_scenario_recipe.strip(),
                    recommended_action=parsed.recommended_action.strip(),
                    mode_badge=f"LIVE:{model}", interaction_id=inter_id,
                    generated_utc=datetime.now(timezone.utc).strftime("%H:%M:%SZ"),
                ))
            except Exception as exc:
                self.advice_ready.emit(self._local_heuristic(payload, f"Fallback:{type(exc).__name__}"))


class SimulationEngine(QThread):
    cycle_ready = pyqtSignal(object)
    log_event = pyqtSignal(str)

    def __init__(self, initial_controls: EmitterControls, ai_worker: AIAnalystWorker, persister: PersistenceWorker) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._controls = initial_controls
        self._ai_worker, self._persister = ai_worker, persister
        self._stop_evt, self._wake_evt = threading.Event(), threading.Event()
        self._paused = False
        self._rng = np.random.default_rng()
        self._ai_history: deque[dict[str, float]] = deque(maxlen=16)
        self._wc_hist: list[float] = []
        self._grey_hist: list[float] = []
        self._omega_hist: list[float] = []
        self._live_map: dict[str, LiveWeatherObs] = {}
        self._radar_ts, self._radar_dbz = "N/A", 0.0
        self._prev_duty = 0.50
        self._ai_advice = AIAdviceBundle(
            summary="Analyst ready — connect Gemini key or run local heuristic engine.",
            warning_level=0, warning_label="NOMINAL", warning_triggers="Initializing live station",
            synoptic_analysis="Awaiting initial atmospheric observation window.",
            pred_1d_summary="Pending cycle…", pred_3d_summary="Pending cycle…",
            pred_1w_summary="Pending cycle…", pred_1m_summary="Pending cycle…",
            pred_1d_wc_delta_c=0.0, pred_3d_wc_delta_c=0.0, pred_1w_wc_delta_c=0.0, pred_1m_wc_delta_c=0.0,
            trend="STABLE", duty_shift=0.0,
            dial_theory_analysis="Adjust dials to inspect thermodynamic sensitivity in real time.",
            dial_scenario_recipe="Select a preset or lock GPS coordinates to initialize recommendations.",
            recommended_action="Select any city or enter GPS coordinates.",
            mode_badge="LOCAL", interaction_id="", generated_utc="--",
        )
        self._ts = load.timescale(builtin=True)
        self._satellites = [EarthSatellite(l1, l2, n, self._ts) for n, l1, l2 in DEFAULT_TLES]
        self._t_vec = np.linspace(0.0, CHUNK_DURATION_S, int(SFREQ * CHUNK_DURATION_S), endpoint=False)
        self._filter_cfg = (0.0, 0.0)
        self._sos: Optional[np.ndarray] = None
        self._zi: Optional[np.ndarray] = None
        self._rebuild_filter(initial_controls.filter_low_hz, initial_controls.filter_high_hz)
        self._node_keys = list(GLOBAL_NODES.keys())
        self._cycle, self._track_cycle, self._track_node = 0, -999, ""
        self._cached_tracks: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def update_controls(self, ctrl: EmitterControls) -> None:
        with self._lock:
            self._controls = ctrl

    def set_live_weather(self, obs: LiveWeatherObs) -> None:
        with self._lock:
            self._live_map[obs.node_name] = obs

    def set_radar_meta(self, frame_utc: str, dbz: float) -> None:
        with self._lock:
            self._radar_ts, self._radar_dbz = frame_utc, dbz

    def set_ai_advice(self, bundle: AIAdviceBundle) -> None:
        with self._lock:
            self._ai_advice = bundle

    def register_custom_node(self, name: str, lat: float, lon: float, region: str = "CUSTOM") -> None:
        GLOBAL_NODES[name] = (lat, lon, region)
        with self._lock:
            if name not in self._node_keys:
                self._node_keys.append(name)

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused
        self._wake_evt.set()

    def _dial_dict(self, c: EmitterControls) -> dict[str, float]:
        return {
            "cold_emitter_bias_c": c.cold_emitter_bias_c, "temp_offset_c": c.temp_offset_c,
            "sim_wind_kmh": c.wind_speed_kmh, "grey_opacity_bias_pct": c.grey_opacity_bias_pct,
            "moisture_bias_pct": c.moisture_bias_pct, "pressure_anomaly_hpa": c.pressure_anomaly_hpa,
            "polar_gain": c.polar_gain, "harmonic_freq_hz": c.harmonic_freq_hz, "gate_freq_hz": c.gate_freq_hz,
        }

    def trigger_ai_now(self) -> None:
        with self._lock:
            c, win = self._controls, list(self._ai_history)
            obs = self._live_map.get(c.node_name)
        lat, lon, _ = GLOBAL_NODES.get(c.node_name, (49.2827, -123.1207, "CUSTOM"))
        if win:
            self._ai_worker.submit_window(c.node_name, lat, lon, win, self._dial_dict(c), obs.daily_summary if obs else "", c.ai_enabled, c.ai_stateful)
            self.log_event.emit(f"AI briefing queued for {c.node_name}")

    def replace_satellites(self, triplets: list[tuple[str, str, str]]) -> list[str]:
        sats = [EarthSatellite(l1, l2, n, self._ts) for n, l1, l2 in triplets]
        with self._lock:
            self._satellites, self._track_cycle = sats, -999
        return [s.name for s in sats]

    def get_satellite_names(self) -> list[str]:
        with self._lock:
            return [s.name for s in self._satellites]

    def stop(self) -> None:
        self._stop_evt.set(); self._wake_evt.set(); self.wait(3000)

    def _rebuild_filter(self, lo_hz: float, hi_hz: float) -> None:
        nyq = SFREQ * 0.5
        lo = max(0.2, min(lo_hz, nyq - 2.0))
        hi = max(lo + 1.0, min(hi_hz, nyq - 0.5))
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=SFREQ, output="sos")
        self._sos, self._zi, self._filter_cfg = sos, np.zeros((sos.shape[0], N_CHANNELS, 2), dtype=np.float64), (lo_hz, hi_hz)

    def _sat_snapshots(self, sats: list[EarthSatellite], lat: float, lon: float, dt: datetime, node: str, carrier_mhz: float) -> list[SatelliteSnapshot]:
        t, obs = self._ts.from_datetime(dt), wgs84.latlon(lat, lon)
        if self._track_node != node or (self._cycle - self._track_cycle) >= 12:
            t_arr = self._ts.from_datetimes([dt + timedelta(minutes=m) for m in range(0, 96, 3)])
            self._cached_tracks = {
                s.name: split_antimeridian(np.asarray((sp := wgs84.subpoint_of(s.at(t_arr))).longitude.degrees), np.asarray(sp.latitude.degrees))
                for s in sats
            }
            self._track_cycle, self._track_node = self._cycle, node
        snaps = []
        for s in sats:
            topo = (s - obs).at(t)
            alt, az, dist = topo.altaz()
            sp = wgs84.subpoint_of(s.at(t))
            pos, vel = topo.xyz.km, topo.velocity.km_per_s
            rr = float(np.dot(pos, vel) / (np.linalg.norm(pos) + 1e-12))
            dop = -(rr * 1000.0 / SPEED_OF_LIGHT_M_S) * carrier_mhz * 1000.0
            rk = float(dist.km)
            tl, ta = self._cached_tracks.get(s.name, (np.array([]), np.array([])))
            snaps.append(SatelliteSnapshot(s.name, float(sp.latitude.degrees), float(sp.longitude.degrees), float(alt.degrees), float(az.degrees), rk, dop, AtmosphericPhysics.fspl_db(rk, carrier_mhz), tl, ta))
        return snaps

    def run(self) -> None:
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            with self._lock:
                paused, ctrl, sats, ai_b = self._paused, self._controls, list(self._satellites), self._ai_advice
                live_map, r_ts, r_dbz = dict(self._live_map), self._radar_ts, self._radar_dbz
            if paused:
                self._wake_evt.wait(0.15); self._wake_evt.clear(); continue

            self._cycle += 1
            dt = datetime.now(tz=timezone.utc)
            node = self._node_keys[self._cycle % len(self._node_keys)] if ctrl.auto_cycle_nodes else ctrl.node_name
            lat, lon, region = GLOBAL_NODES.get(node, (49.2827, -123.1207, "CUSTOM"))
            carrier_mhz = 137.5 + ctrl.carrier_offset_mhz
            snaps = self._sat_snapshots(sats, lat, lon, dt, node, carrier_mhz)
            act_sat = max(snaps, key=lambda s: s.alt_deg) if ctrl.satellite_mode == "AUTO_MAX_EL" else next((s for s in snaps if s.name == ctrl.satellite_mode), snaps[0])
            pulse = ANTENNA_PULSE_SEQ[(self._cycle - 1) % len(ANTENNA_PULSE_SEQ)] if ctrl.pulse_mode == "AUTO" else ctrl.pulse_mode
            obs = live_map.get(node) if ctrl.use_live_weather else None

            if obs is not None:
                mode = "LIVE_OM+BIAS"
                bt, ew, wd = obs.temp_c, max(0.0, obs.wind_speed_kmh), obs.wind_dir_deg
                w100, wd100 = obs.wind_speed_100m_kmh, obs.wind_dir_100m_deg
                brh, bcl, clo, cmi, chi = obs.rh_pct, obs.cloud_cover_pct, obs.cloud_low_pct, obs.cloud_mid_pct, obs.cloud_high_pct
                bp, sp_p, d_sum = obs.pressure_msl_hpa, obs.surface_pressure_hpa, obs.daily_summary
            else:
                mode = "SYNTHETIC"
                lf = abs(lat) / 90.0
                bt = (-38.0 * lf) + 8.0 + 3.2 * math.sin(2.0 * math.pi * (dt.hour + dt.minute / 60.0) / 24.0) + float(self._rng.normal(0.0, 0.35))
                ew, wd = max(0.0, ctrl.wind_speed_kmh + float(self._rng.normal(0.0, 1.2))), (self._cycle * 4.5 + abs(lon)) % 360.0
                w100, wd100 = ew * 1.35, (wd + 15.0) % 360.0
                brh, bcl = 72.0 + 18.0 * lf + float(self._rng.normal(0.0, 1.2)), 62.0 + 24.0 * math.sin(self._cycle * 0.09)
                clo, cmi, chi = bcl * 0.85, bcl * 0.60, bcl * 0.45
                bp, sp_p, d_sum = 1009.0 + 9.0 * math.cos(self._cycle * 0.05), 1005.0, "Synthetic climatology baseline"

            amb_t = bt + ctrl.temp_offset_c + ctrl.cold_emitter_bias_c
            wc = AtmosphericPhysics.wind_chill_c(amb_t, ew)
            rh = float(np.clip(brh + ctrl.moisture_bias_pct, 5.0, 100.0))
            td, vp, vpd = AtmosphericPhysics.dew_point_and_vp(amb_t, rh)
            p_hpa = max(880.0, bp + ctrl.pressure_anomaly_hpa)
            w_g_kg, q_kg = AtmosphericPhysics.mixing_ratio_and_q(p_hpa, vp)
            _, rho = AtmosphericPhysics.virtual_temp_and_density(amb_t, p_hpa, q_kg)
            t_lcl, z_lcl = AtmosphericPhysics.lcl_bolton_1980(amb_t, rh)
            th_k, the_k = AtmosphericPhysics.potential_temperatures(amb_t, p_hpa, w_g_kg / 1000.0, t_lcl)
            cor_f = AtmosphericPhysics.coriolis_parameter(lat)
            op = float(np.clip(bcl + ctrl.grey_opacity_bias_pct, 2.0, 99.8))
            tau, tr = AtmosphericPhysics.cloud_optical_depth_and_transmittance(op)
            rain_r = AtmosphericPhysics.marshall_palmer_rain_rate(r_dbz)
            vprof = AtmosphericPhysics.hypsometric_profile(amb_t, rh, max(880.0, sp_p + ctrl.pressure_anomaly_hpa),
                float(np.clip(clo + ctrl.grey_opacity_bias_pct * 0.8, 0, 100)),
                float(np.clip(cmi + ctrl.grey_opacity_bias_pct * 0.6, 0, 100)),
                float(np.clip(chi + ctrl.grey_opacity_bias_pct * 0.4, 0, 100)), ew, wd, w100, wd100)

            tgt_d = ctrl.manual_duty_ratio if ctrl.manual_duty_override else float(np.clip(0.50 + 0.14 * ((op - 50.0) / 50.0) + ai_b.duty_shift, 0.10, 0.90))
            duty = float(np.clip(self._prev_duty + np.clip(tgt_d - self._prev_duty, -ctrl.max_duty_slew, ctrl.max_duty_slew), 0.05, 0.95))
            self._prev_duty = duty

            t = self._t_vec
            gate = (signal.square(2.0 * np.pi * ctrl.gate_freq_hz * t, duty=duty) + 1.0) * 0.5
            phases = np.arange(N_CHANNELS, dtype=np.float64)[:, None] * 0.31 + self._cycle * 0.17
            amp = ctrl.polar_gain * (1.18 if pulse == "IN" else 0.90) * (1.0 + max(0.0, -wc) * 0.015) * (1.0 + r_dbz / 120.0)
            sig = amp * (0.55 * np.sin(2.0 * np.pi * ctrl.harmonic_freq_hz * t[None, :] + phases) + 0.25 * np.sin(2.0 * np.pi * ctrl.harmonic_freq_hz * 2.15 * t[None, :] - phases * 0.5) + 0.20 * (gate[None, :] - 0.5))
            raw_t = (sig + self._rng.normal(0.0, 0.09 + op * 0.0008, size=sig.shape)) * 1e-3
            if ctrl.filter_enabled:
                if (ctrl.filter_low_hz, ctrl.filter_high_hz) != self._filter_cfg:
                    self._rebuild_filter(ctrl.filter_low_hz, ctrl.filter_high_hz)
                proc_t, self._zi = signal.sosfilt(self._sos, raw_t, axis=1, zi=self._zi)
            else:
                proc_t = raw_t

            peak_hz, e21, x3, bc2x, bd, om, a132, freqs, psd_db = compute_omega_and_132(proc_t, SFREQ, act_sat.alt_deg, wc, op, rh, duty)
            self._wc_hist = (self._wc_hist + [wc])[-HISTORY_LEN:]
            self._grey_hist = (self._grey_hist + [op])[-HISTORY_LEN:]
            self._omega_hist = (self._omega_hist + [om])[-HISTORY_LEN:]
            fc = compute_multi_horizon_forecast(self._wc_hist, self._grey_hist, self._omega_hist, ctrl.forecast_horizon_h, ai_b, obs, ctrl.cold_emitter_bias_c)

            self._ai_history.append({"wind_chill_c": round(wc, 2), "pressure_hpa": round(p_hpa, 1), "sky_opacity_pct": round(op, 1), "rh_pct": round(rh, 1), "lcl_m": round(z_lcl, 0), "theta_e_k": round(the_k, 1), "radar_dbz": round(r_dbz, 1), "wind_kmh": round(ew, 1), "omega": round(om, 2)})
            if ctrl.ai_enabled and (self._cycle == 1 or self._cycle % max(1, ctrl.ai_interval) == 0):
                self._ai_worker.submit_window(node, lat, lon, list(self._ai_history), self._dial_dict(ctrl), d_sum, True, ctrl.ai_stateful)

            # Live real-time deterministic warning fallback if AI hasn't escalated yet
            rt_lvl, rt_lbl, _ = AtmosphericPhysics.evaluate_warning_level(wc, ew, p_hpa, r_dbz, op, ctrl.cold_emitter_bias_c)
            eff_lvl = max(ai_b.warning_level, rt_lvl) if ai_b.mode_badge == "LOCAL" else ai_b.warning_level
            eff_lbl = WARNING_LEVELS[eff_lvl][0]

            pk = TelemetryPacket(
                utc_timestamp=dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
                node_location=node, region_group=region, gps_lat=round(lat, 4), gps_lon=round(lon, 4),
                data_source_mode=mode, antenna_pulse_state=pulse, profile_tag=PROFILE_TAGS[(self._cycle - 1) % len(PROFILE_TAGS)],
                satellite_identifier=act_sat.name, sub_satellite_latitude=round(act_sat.sub_lat, 4),
                sub_satellite_longitude=round(act_sat.sub_lon, 4), topocentric_elevation=round(act_sat.alt_deg, 2),
                topocentric_azimuth=round(act_sat.az_deg, 2), orbital_range_km=round(act_sat.range_km, 2),
                doppler_shift_khz=round(act_sat.doppler_khz, 3), ambient_temp_c=round(amb_t, 2),
                arctic_wind_chill_c=round(wc, 2), dew_point_c=round(td, 2), vapor_pressure_hpa=round(vp, 3),
                vpd_hpa=round(vpd, 3), mixing_ratio_g_kg=round(w_g_kg, 3), air_density_kg_m3=round(rho, 4),
                theta_k=round(th_k, 2), theta_e_k=round(the_k, 2), lcl_altitude_m=round(z_lcl, 1),
                coriolis_f_s1=float(f"{cor_f:.4e}"), sky_grey_opacity_pct=round(op, 2), cloud_optical_depth=round(tau, 3),
                solar_transmittance=round(tr, 4), atmospheric_moisture_rh=round(rh, 2), barometric_pressure_hpa=round(p_hpa, 2),
                wind_speed_kmh=round(ew, 2), wind_dir_deg=round(wd, 1), radar_frame_utc=r_ts, radar_dbz_est=round(r_dbz, 1),
                rain_rate_mm_h=round(rain_r, 2), carrier_freq_mhz=round(carrier_mhz, 4),
                wavelength_m=round(SPEED_OF_LIGHT_M_S / (carrier_mhz * 1e6), 4), fspl_db=round(act_sat.fspl_db, 2),
                transistor_duty_ratio=round(duty, 4), spectral_peak_hz=round(peak_hz, 2),
                e21_spatial_energy=float(f"{e21:.4e}"), x3_spectral_moment=float(f"{x3:.4e}"),
                bc2x_coupling_coeff=round(bc2x, 4), bd_dynamics_peak=float(f"{bd:.4e}"),
                omega_acid_complexity=round(om, 3), algo_132_em_yy_4dd=round(a132, 3),
                forecast_1d_wc_c=round(fc.fc_1d_wc, 2), forecast_3d_wc_c=round(fc.fc_3d_wc, 2),
                forecast_1w_wc_c=round(fc.fc_1w_wc, 2), forecast_1m_wc_c=round(fc.fc_1m_wc, 2),
                warning_level_num=eff_lvl, warning_level_label=eff_lbl,
                ai_trend=ai_b.trend, ai_learning_summary=ai_b.summary, ai_recommended_duty_shift=round(ai_b.duty_shift, 4),
            )
            if ctrl.recording_enabled:
                self._persister.enqueue_packet(pk, ctrl.udp_enabled)

            self.cycle_ready.emit(CycleBundle(self._cycle, pk, t[:300], proc_t[:3, :300] * 1e3, gate[:300], freqs, psd_db, np.sqrt(np.mean(np.square(proc_t), axis=1)) * 1e3, snaps, fc, vprof, obs, ai_b))
            self._wake_evt.wait(max(0.05, (ctrl.cadence_ms - (time.monotonic() - t0) * 1000.0) / 1000.0))
            self._wake_evt.clear()


# ==============================================================================
# 5. CUSTOM SCIENTIFIC RENDERING CANVASES (QPAINTER)
# ==============================================================================

class WarningGaugeWidget(QWidget):
    """Compact glowing segmented Level 0-5 threat gauge for the top Alert Ribbon."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(210, 24)
        self._level = 0

    def set_level(self, level: int) -> None:
        self._level = max(0, min(5, int(level)))
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        seg_w = (self.width() - 20) / 6.0
        for lv in range(6):
            rx = 2 + lv * (seg_w + 3)
            rect = QRectF(rx, 3, seg_w, self.height() - 6)
            col = QColor(WARNING_LEVELS[lv][1])
            if lv <= self._level:
                p.setBrush(col)
                p.setPen(QPen(col.lighter(130), 1.0))
            else:
                p.setBrush(QColor(22, 34, 48, 180))
                p.setPen(QPen(QColor(48, 70, 92), 1.0))
            p.drawRoundedRect(rect, 3, 3)
            p.setPen(QColor("#071017") if lv <= self._level else QColor("#67829c"))
            p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"L{lv}")


class SkyViewCanvas(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 460)
        self._bundle: Optional[SkyViewBundle] = None
        self._frame_idx, self._radar_opacity = 0, 0.80
        self._show_ppi = self._show_plume = self._show_sats = self._show_cov = True
        self._sweep_deg, self._wind_dir, self._wind_spd, self._cloud, self._cold_bias, self._wc = 0.0, 270.0, 28.0, 65.0, -6.0, -5.0
        self._sat_snaps: list[SatelliteSnapshot] = []
        self._node = "VANCOUVER_BC"
        self._particles = np.random.default_rng(42).uniform(-0.9, 0.9, size=(75, 2))
        self._timer = QTimer(self); self._timer.timeout.connect(self._tick); self._timer.start(65)

    def _tick(self) -> None:
        if self._show_ppi:
            self._sweep_deg = (self._sweep_deg + 3.2) % 360.0
        u, v = AtmosphericPhysics.wind_uv_from_met(max(6.0, self._wind_spd), self._wind_dir)
        self._particles[:, 0] += u * 0.0014
        self._particles[:, 1] -= v * 0.0014
        out = (self._particles[:, 0] ** 2 + self._particles[:, 1] ** 2) > 0.96
        if np.any(out):
            rng = np.random.default_rng()
            ang = math.atan2(-v, u) + rng.normal(0.0, 1.1, size=int(np.sum(out)))
            rad = rng.uniform(0.65, 0.95, size=int(np.sum(out)))
            self._particles[out, 0], self._particles[out, 1] = -np.cos(ang) * rad, np.sin(ang) * rad
        self.update()

    def set_bundle(self, bundle: SkyViewBundle) -> None:
        self._bundle, self._frame_idx = bundle, max(0, len(bundle.radar_frames) - 1)
        self.update()

    def set_frame_index(self, idx: int) -> None:
        if self._bundle and self._bundle.radar_frames:
            self._frame_idx = idx % len(self._bundle.radar_frames)
            self.update()

    def current_frame_info(self) -> tuple[str, float]:
        if self._bundle and self._bundle.radar_frames:
            ts, img = self._bundle.radar_frames[self._frame_idx]
            return ts, estimate_mean_dbz_near_center(img)
        return "NO_RADAR", 0.0

    def update_live(self, node: str, wc: float, wd: float, ws: float, cl: float, cb: float, sats: list[SatelliteSnapshot]) -> None:
        self._node, self._wc, self._wind_dir, self._wind_spd, self._cloud, self._cold_bias, self._sat_snaps = node, wc, wd, ws, cl, cb, sats

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        w, h = self.width(), self.height()
        side = min(w, h) - 18
        ox, oy, cx, cy, rad = (w - side) * 0.5, (h - side) * 0.5, w * 0.5, h * 0.5, side * 0.5
        rect = QRectF(ox, oy, side, side)
        p.fillRect(self.rect(), QColor("#060b10"))

        clip = QPainterPath(); clip.addEllipse(rect)
        p.save(); p.setClipPath(clip)
        p.fillRect(rect, QColor("#0c1824"))
        if self._bundle and self._bundle.basemap_img is not None:
            p.drawImage(rect, self._bundle.basemap_img)
        if self._show_cov and self._bundle and self._bundle.coverage_mask is not None:
            p.save(); p.setOpacity(0.28); p.drawImage(rect, self._bundle.coverage_mask); p.restore()
        fts = "Offline / No Coverage"
        if self._bundle and self._bundle.radar_frames:
            fts, r_img = self._bundle.radar_frames[self._frame_idx]
            p.save(); p.setOpacity(self._radar_opacity); p.drawImage(rect, r_img); p.restore()
        if self._show_plume:
            inten = max(0.08, min(0.75, (self._cloud / 130.0) + max(0.0, -self._cold_bias) * 0.015))
            dw = math.radians((self._wind_dir + 180.0) % 360.0)
            px, py = cx + math.sin(dw) * rad * 0.16, cy - math.cos(dw) * rad * 0.16
            g = QRadialGradient(px, py, rad * (0.45 + 0.35 * inten))
            g.setColorAt(0.0, QColor(140, 236, 255, int(105 * inten)))
            g.setColorAt(0.45, QColor(42, 155, 240, int(70 * inten)))
            g.setColorAt(1.0, QColor(12, 60, 130, 0))
            p.setBrush(QBrush(g)); p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(px, py), rad * 0.80, rad * 0.80)
        u, v = AtmosphericPhysics.wind_uv_from_met(self._wind_spd, self._wind_dir)
        p.setPen(QPen(QColor(175, 240, 255, 115), 1.2))
        for nx, ny in self._particles:
            sx, sy = cx + nx * rad, cy + ny * rad
            p.drawLine(QPointF(sx, sy), QPointF(sx - u * 0.8, sy + v * 0.8))
        if self._show_ppi:
            sw = math.radians(self._sweep_deg)
            path = QPainterPath(); path.moveTo(cx, cy); path.arcTo(rect, 90.0 - self._sweep_deg, 28.0); path.closeSubpath()
            sg = QRadialGradient(cx, cy, rad)
            sg.setColorAt(0.0, QColor(54, 242, 198, 90)); sg.setColorAt(1.0, QColor(54, 214, 245, 10))
            p.fillPath(path, QBrush(sg))
            p.setPen(QPen(QColor(110, 255, 224, 200), 1.6))
            p.drawLine(QPointF(cx, cy), QPointF(cx + math.sin(sw) * rad, cy - math.cos(sw) * rad))

        rp = QPen(QColor(110, 200, 235, 100), 1.0, Qt.PenStyle.DashLine)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for frac, lbl in ((0.33, "100 km"), (0.66, "200 km"), (0.99, "300 km")):
            p.setPen(rp); p.drawEllipse(QPointF(cx, cy), rad * frac, rad * frac)
            p.setPen(QColor(150, 220, 245, 170)); p.setFont(QFont("Consolas", 8))
            p.drawText(QPointF(cx + 5, cy - rad * frac + 12), lbl)
        p.setPen(rp)
        for d in (0, 45, 90, 135):
            rr = math.radians(d)
            p.drawLine(QPointF(cx - math.sin(rr) * rad, cy + math.cos(rr) * rad), QPointF(cx + math.sin(rr) * rad, cy - math.cos(rr) * rad))
        wr = math.radians(self._wind_dir)
        wl = min(rad * 0.42, max(24.0, self._wind_spd * 1.4))
        wx, wy = cx + math.sin(wr) * wl, cy - math.cos(wr) * wl
        p.setPen(QPen(QColor("#ffbe4f"), 2.2)); p.drawLine(QPointF(cx, cy), QPointF(wx, wy))
        p.setBrush(QColor("#ffbe4f")); p.drawEllipse(QPointF(wx, wy), 3.5, 3.5)

        if self._show_sats:
            for s in self._sat_snaps:
                sr = math.radians(s.az_deg)
                rf = (90.0 - max(0.0, s.alt_deg)) / 90.0 * 0.92
                sx, sy = cx + math.sin(sr) * rad * rf, cy - math.cos(sr) * rad * rf
                col = QColor("#45ff9e") if s.alt_deg >= 0.0 else QColor("#ff7b7b")
                p.setPen(QPen(col, 1.4)); p.setBrush(col); p.drawEllipse(QPointF(sx, sy), 4.5, 4.5)
                p.setFont(QFont("Consolas", 8, QFont.Weight.Bold)); p.drawText(QPointF(sx + 7, sy - 3), f"{s.name[:8]} {s.alt_deg:+.0f}°")
                p.setFont(QFont("Consolas", 7)); p.drawText(QPointF(sx + 7, sy + 7), f"Δf {s.doppler_khz:+.2f}kHz")
        p.setPen(QPen(QColor("#5ee2ff"), 2.0)); p.setBrush(QColor("#0a141d")); p.drawEllipse(QPointF(cx, cy), 5.0, 5.0)
        p.restore()

        p.setPen(QPen(QColor("#2c5a78"), 2.4)); p.setBrush(Qt.BrushStyle.NoBrush); p.drawEllipse(rect)
        p.setPen(QColor("#80dcff")); p.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
        p.drawText(QPointF(cx - 5, oy + 14), "N"); p.drawText(QPointF(cx - 5, oy + side - 5), "S")
        p.drawText(QPointF(ox + 6, cy + 4), "W"); p.drawText(QPointF(ox + side - 16, cy + 4), "E")
        p.setFont(QFont("Consolas", 9, QFont.Weight.Bold)); p.setPen(QColor("#a6ecff"))
        p.drawText(10, 18, f"DOPPLER SKYVIEW · {self._node}")
        p.setFont(QFont("Consolas", 8)); p.setPen(QColor("#8db8cf"))
        p.drawText(10, 32, f"Frame: {fts} | WC: {self._wc:.1f}°C | Wind: {self._wind_spd:.0f} km/h @ {self._wind_dir:.0f}°")
        gl = QLinearGradient(12, h - 30, 172, h - 30)
        for pos, hx in ((0.0, "#2b6cb0"), (0.35, "#4fd1c5"), (0.65, "#f6e05e"), (0.85, "#ed8936"), (1.0, "#f56565")):
            gl.addColorStop(pos, QColor(hx))
        p.fillRect(QRectF(12, h - 30, 160, 10), gl)
        p.setPen(QColor("#9fc5dc")); p.setFont(QFont("Consolas", 7))
        p.drawText(12, h - 8, "10 dBZ       Snow/Mod      60+ dBZ")
        p.drawText(max(190, w - 285), h - 8, "Radar: RainViewer | Open-Meteo | NASA/OSM")


class SynopticWeatherRenderer(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(620, 440)
        self._nx, self._ny = 56, 40
        self._xs, self._ys = np.linspace(-400.0, 400.0, 56), np.linspace(-300.0, 300.0, 40)
        self._xg, self._yg = np.meshgrid(self._xs, self._ys)
        self._pk: Optional[TelemetryPacket] = None
        self._ai: Optional[AIAdviceBundle] = None
        self._cb, self._phase = -6.0, 0.0
        self._t_img: Optional[QImage] = None
        self._isobars: list[tuple[float, list[tuple[float, float, float, float]]]] = []
        self._u = np.zeros((40, 56)); self._v = np.zeros((40, 56))
        self._low_xy, self._high_xy = (-120.0, -75.0), (160.0, 85.0)
        rng = np.random.default_rng(7)
        self._seeds = np.column_stack([rng.uniform(-380, 380, 140), rng.uniform(-280, 280, 140)])
        self._timer = QTimer(self); self._timer.timeout.connect(self._anim); self._timer.start(85)

    def update_state(self, pk: TelemetryPacket, ai: AIAdviceBundle, cold_bias_c: float) -> None:
        self._pk, self._ai, self._cb = pk, ai, cold_bias_c
        self._recompute(); self.update()

    def _sample(self, px: np.ndarray, py: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ix = np.clip(((px + 400.0) / 800.0 * (self._nx - 1)).astype(int), 0, self._nx - 1)
        iy = np.clip(((py + 300.0) / 600.0 * (self._ny - 1)).astype(int), 0, self._ny - 1)
        return self._u[iy, ix], self._v[iy, ix]

    def _anim(self) -> None:
        self._phase = (self._phase + 0.025) % (2.0 * math.pi)
        if self._pk is not None:
            u1, v1 = self._sample(self._seeds[:, 0], self._seeds[:, 1])
            u2, v2 = self._sample(self._seeds[:, 0] + 0.45 * u1, self._seeds[:, 1] + 0.45 * v1)
            self._seeds[:, 0] += 0.9 * u2; self._seeds[:, 1] += 0.9 * v2
            oob = (np.abs(self._seeds[:, 0]) > 395.0) | (np.abs(self._seeds[:, 1]) > 295.0)
            if np.any(oob):
                rng = np.random.default_rng(); k = int(np.sum(oob))
                self._seeds[oob, 0], self._seeds[oob, 1] = rng.uniform(-380, 380, k), rng.uniform(-280, 280, k)
        self.update()

    def _recompute(self) -> None:
        pk = self._pk
        if pk is None:
            return
        xg, yg = self._xg, self._yg
        u0, v0 = AtmosphericPhysics.wind_uv_from_met(pk.wind_speed_kmh, pk.wind_dir_deg)
        mag = max(1.0, math.hypot(u0, v0))
        nxp, nyp = -v0 / mag, u0 / mag
        lx, ly = nxp * 155.0 + 30.0 * math.cos(self._phase), nyp * 110.0 + 20.0 * math.sin(self._phase)
        hx, hy = -nxp * 175.0, -nyp * 115.0
        self._low_xy, self._high_xy = (lx, ly), (hx, hy)
        da = 6.0 + pk.wind_speed_kmh * 0.14
        pf = pk.barometric_pressure_hpa - da * np.exp(-((xg - lx) ** 2 + (yg - ly) ** 2) / (2.0 * 175.0**2)) + (da * 0.72) * np.exp(-((xg - hx) ** 2 + (yg - hy) ** 2) / (2.0 * 210.0**2))
        dp_dy, dp_dx = np.gradient(pf, 600.0 / 39.0, 800.0 / 55.0)
        hs = 1.0 if pk.coriolis_f_s1 >= 0.0 else -1.0
        self._u = np.clip(u0 * 1.15 - hs * dp_dy * 130.0 - dp_dx * 28.0, -18.0, 18.0)
        self._v = np.clip(v0 * 1.15 + hs * dp_dx * 130.0 - dp_dy * 28.0, -18.0, 18.0)
        tf = pk.ambient_temp_c - hs * (yg / 300.0) * 9.5 + (self._cb * 0.35) * np.exp(-(xg**2 + yg**2) / (2.0 * 125.0**2)) + 3.0 * np.exp(-((xg - hx) ** 2 + (yg - hy) ** 2) / (2.0 * 180.0**2))
        norm = np.clip((tf + 52.0) / 68.0, 0.0, 1.0)
        rgba = np.zeros((40, 56, 4), dtype=np.uint8)
        rgba[:, :, 2] = np.interp(norm, [0.0, 0.35, 0.65, 1.0], [18, 22, 65, 225]).astype(np.uint8)
        rgba[:, :, 1] = np.interp(norm, [0.0, 0.35, 0.65, 1.0], [32, 92, 168, 150]).astype(np.uint8)
        rgba[:, :, 0] = np.interp(norm, [0.0, 0.35, 0.65, 1.0], [88, 178, 195, 78]).astype(np.uint8)
        rgba[:, :, 3] = 225
        flip = np.ascontiguousarray(rgba[::-1, :, :])
        self._t_img = QImage(flip.data, 56, 40, 56 * 4, QImage.Format.Format_ARGB32).copy()
        lvs = [float(lv) for lv in range(math.floor(float(np.min(pf)) / 2.0) * 2, math.ceil(float(np.max(pf)) / 2.0) * 2 + 2, 2)]
        self._isobars = marching_squares_isolines(pf, lvs, self._xs, self._ys)

    def _scr(self, xk: float, yk: float, r: QRectF) -> QPointF:
        return QPointF(r.left() + ((xk + 400.0) / 800.0) * r.width(), r.bottom() - ((yk + 300.0) / 600.0) * r.height())

    def _draw_front(self, p: QPainter, pts: list[QPointF], col: QColor, cold: bool) -> None:
        if len(pts) < 2:
            return
        path = QPainterPath(); path.moveTo(pts[0])
        for pt in pts[1:]:
            path.lineTo(pt)
        p.setPen(QPen(col, 2.4)); p.setBrush(Qt.BrushStyle.NoBrush); p.drawPath(path)
        p.setBrush(col)
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            dx, dy = b.x() - a.x(), b.y() - a.y()
            sl = math.hypot(dx, dy)
            if sl < 12.0:
                continue
            tx, ty = dx / sl, dy / sl
            nx, ny = -ty, tx
            mid = QPointF((a.x() + b.x()) * 0.5, (a.y() + b.y()) * 0.5)
            if cold:
                p.drawPolygon(QPolygonF([QPointF(mid.x() - tx * 6, mid.y() - ty * 6), QPointF(mid.x() + tx * 6, mid.y() + ty * 6), QPointF(mid.x() + nx * 11, mid.y() + ny * 11)]))
            else:
                p.drawEllipse(QPointF(mid.x() - nx * 5, mid.y() - ny * 5), 5.0, 5.0)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#080d13"))
        pr = QRectF(52, 46, max(100, w - 76), max(100, h - 114))
        if self._t_img is not None:
            p.drawImage(pr, self._t_img)
        p.setClipRect(pr)
        p.setPen(QPen(QColor(220, 240, 255, 38), 1.0, Qt.PenStyle.DotLine))
        for gx in range(-300, 400, 100):
            p.drawLine(self._scr(gx, -300, pr), self._scr(gx, 300, pr))
        for gy in range(-200, 300, 100):
            p.drawLine(self._scr(-400, gy, pr), self._scr(400, gy, pr))
        ua, va = self._sample(self._seeds[:, 0], self._seeds[:, 1])
        p.setPen(QPen(QColor(215, 248, 255, 130), 1.2))
        for i in range(len(self._seeds)):
            sx, sy = self._seeds[i]
            p.drawLine(self._scr(sx, sy, pr), self._scr(sx - ua[i] * 2.2, sy - va[i] * 2.2, pr))
        lc = 0
        for lv, segs in self._isobars:
            maj = int(round(lv)) % 4 == 0
            p.setPen(QPen(QColor(235, 248, 255, 195 if maj else 110), 1.6 if maj else 1.0))
            for x1, y1, x2, y2 in segs:
                p.drawLine(self._scr(x1, y1, pr), self._scr(x2, y2, pr))
            if maj and segs and lc < 10:
                lp = self._scr(segs[len(segs) // 2][0], segs[len(segs) // 2][1], pr)
                p.setFont(QFont("Consolas", 8, QFont.Weight.Bold)); p.setPen(QColor("#e8f8ff")); p.drawText(lp, f"{int(round(lv))}"); lc += 1
        lx, ly = self._low_xy
        self._draw_front(p, [self._scr(lx - i * 48, ly - i * 32 + 18 * math.sin(i * 0.7), pr) for i in range(6)], QColor("#3fb8ff"), True)
        self._draw_front(p, [self._scr(lx + i * 45, ly + i * 12 - 15 * math.sin(i * 0.6), pr) for i in range(5)], QColor("#ff5c74"), False)
        p.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
        lp_s, hp_s = self._scr(lx, ly, pr), self._scr(*self._high_xy, pr)
        p.setPen(QColor("#ff6b81")); p.drawText(QPointF(lp_s.x() - 7, lp_s.y() + 7), "L")
        p.setPen(QColor("#62e0ff")); p.drawText(QPointF(hp_s.x() - 8, hp_s.y() + 7), "H")
        ctr = self._scr(0, 0, pr)
        p.setPen(QPen(QColor("#ffffff"), 2.0)); p.setBrush(QColor("#112131")); p.drawEllipse(ctr, 6.0, 6.0)
        if self._pk is not None:
            p.setFont(QFont("Consolas", 8, QFont.Weight.Bold)); p.setPen(QColor("#ffffff"))
            p.drawText(QPointF(ctr.x() + 9, ctr.y() - 5), f"{self._pk.node_location[:18]} · {self._pk.ambient_temp_c:.1f}°C")
            p.drawText(QPointF(ctr.x() + 9, ctr.y() + 8), f"MSL {self._pk.barometric_pressure_hpa:.1f} hPa · θe {self._pk.theta_e_k:.0f} K")
        p.setClipping(False)
        p.setPen(QPen(QColor("#2c4a64"), 1.5)); p.setBrush(Qt.BrushStyle.NoBrush); p.drawRect(pr)
        p.setFont(QFont("Consolas", 8)); p.setPen(QColor("#8cb3ce"))
        for gx in (-300, -150, 0, 150, 300):
            p.drawText(QPointF(self._scr(gx, -300, pr).x() - 18, pr.bottom() + 14), f"{gx:+d} km")
        for gy in (-200, 0, 200):
            p.drawText(QPointF(6, self._scr(-400, gy, pr).y() + 4), f"{gy:+d}")
        p.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold)); p.setPen(QColor("#92e6ff"))
        p.drawText(52, 22, "MESOSCALE SYNOPTIC WEATHER SYSTEM (THERMAL · ISOBARS · FRONTS · RK2 FLOW)")
        p.setFont(QFont("Consolas", 8)); p.setPen(QColor("#7ea5bf"))
        p.drawText(52, 37, "Simulated baroclinic dipole anchored to live Open-Meteo MSL pressure, wind & temperature")

        br = QRectF(52, h - 50, max(200, w - 76), 44)
        p.fillRect(br, QColor("#0d1a26"))
        lv = self._pk.warning_level_num if self._pk else 0
        lbl, hx, _ = WARNING_LEVELS[lv]
        rc = QColor(hx)
        p.setPen(QPen(rc, 1.5)); p.drawRoundedRect(br, 4, 4)
        badge = QRectF(br.left() + 8, br.top() + 8, 108, 28)
        p.fillRect(badge, rc); p.setPen(QColor("#071017")); p.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
        p.drawText(badge, Qt.AlignmentFlag.AlignCenter, f"L{lv} · {lbl}")
        if self._ai is not None:
            p.setPen(QColor("#e4f5ff")); p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            p.drawText(int(badge.right() + 12), int(br.top() + 18), f"[{self._ai.mode_badge} · {self._ai.trend}]  {self._ai.summary[:105]}")
            p.setPen(QColor("#9bc2d9")); p.setFont(QFont("Segoe UI", 8))
            p.drawText(int(badge.right() + 12), int(br.top() + 34), f"1D {self._ai.pred_1d_wc_delta_c:+.1f}° | 3D {self._ai.pred_3d_wc_delta_c:+.1f}° | 1W {self._ai.pred_1w_wc_delta_c:+.1f}° | 1M {self._ai.pred_1m_wc_delta_c:+.1f}°  →  {self._ai.recommended_action[:70]}")


class AtmosphericSoundingCanvas(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(600, 420)
        self._profile: Optional[VerticalProfile] = None
        self._node = "VANCOUVER_BC"

    def set_profile(self, node: str, profile: VerticalProfile) -> None:
        self._node, self._profile = node, profile
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#080d13"))
        if self._profile is None:
            p.setPen(QColor("#8cb3ce")); p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Awaiting vertical sounding…"); return
        prof = self._profile
        lr = QRectF(62, 46, (w - 130) * 0.68, h - 88)
        rr = QRectF(lr.right() + 32, 46, (w - 130) * 0.32, h - 88)
        ltop, lbot = math.log(200.0), math.log(1020.0)
        def yp(pv: float) -> float: return lr.top() + ((math.log(max(200.0, min(1020.0, pv))) - ltop) / (lbot - ltop)) * lr.height()
        def xt(tv: float) -> float: return lr.left() + ((tv + 80.0) / 100.0) * lr.width()

        p.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold)); p.setPen(QColor("#8be3ff"))
        p.drawText(62, 22, f"VERTICAL ATMOSPHERIC SOUNDING & WIND-SHEAR · {self._node}")
        p.setFont(QFont("Consolas", 8)); p.setPen(QColor("#88b0c9"))
        p.drawText(62, 37, f"LCL: {prof.lcl_altitude_km:.2f} km ({prof.lcl_pressure_hpa:.0f} hPa, {prof.lcl_temp_c:.1f}°C) | Decks L/M/H: {prof.low_cloud_pct:.0f}%/{prof.mid_cloud_pct:.0f}%/{prof.high_cloud_pct:.0f}%")

        for p1, p2, pct, lbl in ((1000, 790, prof.low_cloud_pct, "LOW DECK"), (790, 470, prof.mid_cloud_pct, "MID DECK"), (470, 210, prof.high_cloud_pct, "HIGH DECK")):
            if pct > 5.0:
                y1, y2 = yp(p2), yp(p1)
                p.fillRect(QRectF(lr.left(), y1, lr.width(), y2 - y1), QColor(145, 195, 225, int(min(72, pct * 0.72))))
                p.setPen(QColor(190, 225, 245, 150)); p.setFont(QFont("Consolas", 7)); p.drawText(QPointF(lr.left() + 6, y1 + 12), f"{lbl} ({pct:.0f}%)")
        for pl in (1000, 850, 700, 500, 400, 300, 250, 200):
            yy = yp(pl)
            p.setPen(QPen(QColor(95, 140, 175, 70), 1.0, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(lr.left(), yy), QPointF(lr.right(), yy)); p.drawLine(QPointF(rr.left(), yy), QPointF(rr.right(), yy))
            p.setPen(QColor("#8cb3ce")); p.setFont(QFont("Consolas", 8)); p.drawText(QPointF(8, yy + 4), f"{pl:4d} hPa")
        for tl in range(-70, 21, 10):
            xx = xt(tl)
            p.setPen(QPen(QColor("#5ee2ff") if tl == 0 else QColor(95, 140, 175, 55), 1.4 if tl == 0 else 1.0, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(xx, lr.top()), QPointF(xx, lr.bottom()))
            p.setPen(QColor("#67e8ff") if tl == 0 else QColor("#8cb3ce")); p.drawText(QPointF(xx - 10, lr.bottom() + 15), f"{tl}°")

        pts_t = [QPointF(xt(float(prof.temp_c[i])), yp(float(prof.pressure_hpa[i]))) for i in range(len(prof.pressure_hpa))]
        pts_td = [QPointF(xt(float(prof.dew_point_c[i])), yp(float(prof.pressure_hpa[i]))) for i in range(len(prof.pressure_hpa))]
        bp = QPainterPath(); bp.moveTo(pts_t[0])
        for pt in pts_t[1:]: bp.lineTo(pt)
        for pt in reversed(pts_td): bp.lineTo(pt)
        bp.closeSubpath(); p.fillPath(bp, QColor(45, 195, 220, 42))
        p.setPen(QPen(QColor("#ff6b6b"), 2.4))
        for i in range(len(pts_t) - 1): p.drawLine(pts_t[i], pts_t[i + 1])
        p.setPen(QPen(QColor("#38e8c6"), 2.2))
        for i in range(len(pts_td) - 1): p.drawLine(pts_td[i], pts_td[i + 1])

        yl = yp(prof.lcl_pressure_hpa)
        p.setPen(QPen(QColor("#ffd166"), 1.6, Qt.PenStyle.DashDotLine)); p.drawLine(QPointF(lr.left(), yl), QPointF(lr.right(), yl))
        p.setPen(QColor("#ffd166")); p.setFont(QFont("Consolas", 8, QFont.Weight.Bold)); p.drawText(QPointF(lr.right() - 100, yl - 4), f"LCL {prof.lcl_altitude_km:.1f} km")
        if prof.freezing_alt_km is not None:
            yf = yp(float(prof.pressure_hpa[int(np.argmin(np.abs(prof.altitude_km - prof.freezing_alt_km)))]))
            p.setPen(QPen(QColor("#5ee2ff"), 1.4, Qt.PenStyle.DotLine)); p.drawLine(QPointF(lr.left(), yf), QPointF(lr.right(), yf))
            p.drawText(QPointF(lr.left() + 8, yf - 4), f"0°C ~{prof.freezing_alt_km:.1f} km")

        wmax = max(120.0, float(np.max(prof.wind_speed_kmh)) + 15.0)
        pts_w = [QPointF(rr.left() + (float(prof.wind_speed_kmh[i]) / wmax) * rr.width(), yp(float(prof.pressure_hpa[i]))) for i in range(len(prof.pressure_hpa))]
        p.setPen(QPen(QColor("#ffbe4f"), 2.2))
        for i in range(len(pts_w) - 1): p.drawLine(pts_w[i], pts_w[i + 1])
        for i in range(0, len(prof.pressure_hpa), 2):
            pt, ang = pts_w[i], math.radians(float(prof.wind_dir_deg[i]) + 180.0)
            p.setPen(QPen(QColor("#ffde9c"), 1.5)); p.drawLine(pt, QPointF(pt.x() + math.sin(ang) * 14, pt.y() - math.cos(ang) * 14))
            p.setBrush(QColor("#ffbe4f")); p.drawEllipse(pt, 3.0, 3.0)
        p.setPen(QColor("#8cb3ce")); p.setFont(QFont("Consolas", 8))
        p.drawText(QPointF(rr.left(), rr.bottom() + 15), "0 km/h"); p.drawText(QPointF(rr.right() - 48, rr.bottom() + 15), f"{wmax:.0f} km/h")
        p.drawText(QPointF(lr.left() + 6, lr.bottom() + 31), "■ Red: T(p)   ■ Teal: Td(p)   ■ Yellow: LCL   ■ Amber: Wind Shear")
        p.setPen(QPen(QColor("#2c4a64"), 1.5)); p.setBrush(Qt.BrushStyle.NoBrush); p.drawRect(lr); p.drawRect(rr)


# ==============================================================================
# 6. DIALOGS & UI CARD FACTORIES
# ==============================================================================

class TleLoaderDialog(QDialog):
    def __init__(self, current_tles: list[tuple[str, str, str]], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Load Custom 3-Line TLEs"); self.resize(620, 320)
        vl = QVBoxLayout(self)
        vl.addWidget(QLabel("Paste 3-line TLE sets (Name / Line 1 / Line 2):"))
        self.editor = QPlainTextEdit()
        self.editor.setPlainText("\n".join(f"{n}\n{l1}\n{l2}" for n, l1, l2 in current_tles))
        vl.addWidget(self.editor)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject); vl.addWidget(btns)

    def parsed_triplets(self) -> list[tuple[str, str, str]]:
        lines = [ln.strip() for ln in self.editor.toPlainText().splitlines() if ln.strip()]
        out, i = [], 0
        while i + 2 < len(lines):
            if lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
                out.append((lines[i], lines[i + 1], lines[i + 2])); i += 3
            else:
                i += 1
        return out


def make_kpi_card(title: str, val: str = "--", sub: str = "") -> tuple[QFrame, QLabel, QLabel]:
    card = QFrame(); card.setObjectName("KpiCard")
    vl = QVBoxLayout(card); vl.setContentsMargins(8, 5, 8, 5); vl.setSpacing(1)
    lt = QLabel(title); lt.setStyleSheet("font-size:9px; font-weight:700; opacity:0.8;")
    lv = QLabel(val); lv.setStyleSheet("font-size:14px; font-weight:700; font-family:Consolas;")
    ls = QLabel(sub); ls.setStyleSheet("font-size:9px; opacity:0.75;")
    vl.addWidget(lt); vl.addWidget(lv); vl.addWidget(ls)
    return card, lv, ls


def make_horizon_card(title: str, color_hex: str) -> tuple[QFrame, QLabel, QLabel, QLabel]:
    card = QFrame(); card.setObjectName("HorizonCard")
    card.setStyleSheet(f"QFrame#HorizonCard {{ border-top: 3px solid {color_hex}; }}")
    vl = QVBoxLayout(card); vl.setContentsMargins(8, 6, 8, 6); vl.setSpacing(3)
    lt = QLabel(title); lt.setStyleSheet(f"color:{color_hex}; font-size:10px; font-weight:800;")
    lv = QLabel("-- °C"); lv.setStyleSheet("font-size:18px; font-weight:800; font-family:Consolas;")
    ld = QLabel("Δ -- °C"); ld.setStyleSheet(f"color:{color_hex}; font-size:10px; font-family:Consolas;")
    lb = QLabel("Awaiting analysis…"); lb.setWordWrap(True); lb.setStyleSheet("font-size:10px;")
    vl.addWidget(lt); vl.addWidget(lv); vl.addWidget(ld); vl.addWidget(lb, 1)
    return card, lv, ld, lb


def make_dial_card(title: str, lo: int, hi: int, init: int, scale: float, unit: str, on_change: Callable[[], None]) -> tuple[QFrame, QDial, QLabel]:
    card = QFrame(); card.setObjectName("DialCard")
    vl = QVBoxLayout(card); vl.setContentsMargins(4, 4, 4, 4); vl.setSpacing(2)
    lt = QLabel(title); lt.setAlignment(Qt.AlignmentFlag.AlignCenter); lt.setStyleSheet("font-size:9px; font-weight:700;")
    dial = QDial(); dial.setRange(lo, hi); dial.setValue(init); dial.setNotchesVisible(True); dial.setFixedSize(52, 52)
    lv = QLabel(f"{init * scale:.1f} {unit}" if scale < 1 else f"{init * scale:g} {unit}")
    lv.setAlignment(Qt.AlignmentFlag.AlignCenter); lv.setStyleSheet("font-size:10px; font-family:Consolas;")
    def _chg(v: int) -> None:
        lv.setText(f"{v * scale:.1f} {unit}" if scale < 1 else f"{v * scale:g} {unit}")
        on_change()
    dial.valueChanged.connect(_chg)
    vl.addWidget(lt); vl.addWidget(dial, alignment=Qt.AlignmentFlag.AlignCenter); vl.addWidget(lv)
    return card, dial, lv


# ==============================================================================
# 7. MAIN WORKBENCH WINDOW
# ==============================================================================

class MainWindow(QMainWindow):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.setWindowTitle("POLAR-AERO OMEGA v8 — Elite Synoptic Radar, 1D–1M Predictions & Gemini AI Workbench")
        self.resize(1620, 980)

        self._db_path = args.db
        self._current_tles = list(DEFAULT_TLES)
        self._last_bundle: Optional[CycleBundle] = None
        self._last_ai_bundle: Optional[AIAdviceBundle] = None

        self.persister = PersistenceWorker(args.db, args.log, args.jsonl, args.udp_host, args.udp_port)
        self.ai_worker = AIAnalystWorker(args.model, args.api_key or "")
        self.weather_worker = WeatherFeedWorker()
        self.skyview_worker = DopplerSkyViewWorker()
        self.engine = SimulationEngine(EmitterControls(), self.ai_worker, self.persister)

        self._build_ui()
        self._connect_signals()
        self._apply_theme("Cosmic Cyan")

        self._radar_timer = QTimer(self); self._radar_timer.timeout.connect(self._step_radar_frame)
        self._wx_timer = QTimer(self); self._wx_timer.timeout.connect(lambda: self._trigger_live_refresh(force=False)); self._wx_timer.start(300_000)

        self.persister.start(); self.ai_worker.start(); self.weather_worker.start(); self.skyview_worker.start(); self.engine.start()
        self._trigger_live_refresh(force=False); self._push_controls()

    def _build_ui(self) -> None:
        central = QWidget(); self.setCentralWidget(central)
        outer = QVBoxLayout(central); outer.setContentsMargins(6, 6, 6, 6); outer.setSpacing(6)

        # Top Mission-Control Alert Ribbon
        banner = QFrame(); banner.setObjectName("AlertBanner")
        bl = QHBoxLayout(banner); bl.setContentsMargins(10, 5, 10, 5); bl.setSpacing(10)
        self.warn_gauge = WarningGaugeWidget()
        self.warn_badge_lbl = QLabel("L0 · NOMINAL")
        self.warn_badge_lbl.setFixedWidth(116)
        self.warn_badge_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.warn_badge_lbl.setStyleSheet("background:#45ff9e; color:#05100b; border-radius:4px; padding:3px 6px; font-family:Consolas; font-weight:800;")
        self.warn_trigger_lbl = QLabel("Initializing global tracking & Open-Meteo / RainViewer feeds…")
        self.warn_trigger_lbl.setStyleSheet("font-weight:600;")
        self.ai_mode_pill = QLabel("LOCAL ENGINE")
        self.ai_mode_pill.setStyleSheet("border:1px solid #32dcff; border-radius:4px; padding:2px 7px; font-family:Consolas; font-size:10px;")
        self.theme_combo = QComboBox(); self.theme_combo.addItems(list(THEMES.keys())); self.theme_combo.setFixedWidth(130)
        bl.addWidget(self.warn_gauge); bl.addWidget(self.warn_badge_lbl); bl.addWidget(self.warn_trigger_lbl, 1)
        bl.addWidget(self.ai_mode_pill); bl.addWidget(QLabel("Theme:")); bl.addWidget(self.theme_combo)
        outer.addWidget(banner)

        splitter = QSplitter(Qt.Orientation.Horizontal); outer.addWidget(splitter, 1)

        # Left Dock
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setMinimumWidth(345); scroll.setMaximumWidth(405)
        lp = QWidget(); ll = QVBoxLayout(lp); ll.setContentsMargins(4, 4, 4, 4); ll.setSpacing(6)
        scroll.setWidget(lp); splitter.addWidget(scroll)

        # Card 1: Gemini API
        ab = QGroupBox("Gemini Interactions API (Live Analyst)"); ab.setObjectName("ApiBox")
        al = QVBoxLayout(ab)
        kr = QHBoxLayout()
        self.api_key_edit = QLineEdit(); self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password); self.api_key_edit.setPlaceholderText("GEMINI_API_KEY (blank = local engine)")
        self.api_show_btn = QPushButton("Show"); self.api_show_btn.setCheckable(True); self.api_show_btn.setFixedWidth(48)
        kr.addWidget(self.api_key_edit); kr.addWidget(self.api_show_btn); al.addLayout(kr)
        mr = QHBoxLayout()
        self.model_combo = QComboBox(); self.model_combo.setEditable(True); self.model_combo.addItems(list(SUPPORTED_GEMINI_MODELS))
        self.api_connect_btn = QPushButton("Verify & Connect"); self.api_connect_btn.setObjectName("ConnectBtn")
        mr.addWidget(self.model_combo, 1); mr.addWidget(self.api_connect_btn); al.addLayout(mr)
        self.chk_ai_stateful = QCheckBox("Stateful Context (previous_interaction_id)"); self.chk_ai_stateful.setChecked(True)
        self.api_status_lbl = QLabel("Mode: LOCAL heuristic (key unset)"); self.api_status_lbl.setStyleSheet("font-size:10px;")
        al.addWidget(self.chk_ai_stateful); al.addWidget(self.api_status_lbl); ll.addWidget(ab)

        # Card 2: 42 Cities + Inline Manual GPS Lock
        lb = QGroupBox("42 Radar Cities & Manual GPS Lock"); lb.setObjectName("LiveBox")
        lvl = QVBoxLayout(lb)
        rf = QHBoxLayout(); rf.addWidget(QLabel("Region:"))
        self.region_combo = QComboBox(); self.region_combo.addItems(["ALL", "CANADA_WEST", "CANADA_ARCTIC", "CANADA_EAST", "USA", "EUROPE_ATLANTIC", "ASIA_POLAR", "CUSTOM"])
        rf.addWidget(self.region_combo, 1); lvl.addLayout(rf)
        self.node_combo = QComboBox(); self.node_combo.setEditable(True); self._populate_cities("ALL")
        lvl.addWidget(self.node_combo)

        gps_row = QGridLayout(); gps_row.setSpacing(3)
        self.gps_name_edit = QLineEdit("MY_ZONE"); self.gps_name_edit.setPlaceholderText("Zone label")
        self.gps_lat_spin = QDoubleSpinBox(); self.gps_lat_spin.setRange(-85.0, 85.0); self.gps_lat_spin.setDecimals(4); self.gps_lat_spin.setValue(49.2827); self.gps_lat_spin.setPrefix("Lat ")
        self.gps_lon_spin = QDoubleSpinBox(); self.gps_lon_spin.setRange(-180.0, 180.0); self.gps_lon_spin.setDecimals(4); self.gps_lon_spin.setValue(-123.1207); self.gps_lon_spin.setPrefix("Lon ")
        self.btn_lock_gps = QPushButton("Lock GPS")
        gps_row.addWidget(self.gps_name_edit, 0, 0); gps_row.addWidget(self.btn_lock_gps, 0, 1)
        gps_row.addWidget(self.gps_lat_spin, 1, 0); gps_row.addWidget(self.gps_lon_spin, 1, 1)
        lvl.addLayout(gps_row)

        cr = QHBoxLayout()
        self.chk_live_wx = QCheckBox("Live Open-Meteo"); self.chk_live_wx.setChecked(True)
        self.chk_auto_cycle = QCheckBox("Auto-Cycle Cities")
        cr.addWidget(self.chk_live_wx); cr.addWidget(self.chk_auto_cycle); lvl.addLayout(cr)
        fr = QHBoxLayout()
        self.btn_refresh_live = QPushButton("Refresh Live Feeds")
        self.btn_load_tle = QPushButton("TLEs"); self.btn_load_tle.setFixedWidth(52)
        fr.addWidget(self.btn_refresh_live, 1); fr.addWidget(self.btn_load_tle); lvl.addLayout(fr)
        sr = QHBoxLayout(); sr.addWidget(QLabel("Sat:"))
        self.sat_combo = QComboBox(); self.sat_combo.addItem("AUTO_MAX_EL"); self.sat_combo.addItems(self.engine.get_satellite_names())
        sr.addWidget(self.sat_combo, 1); lvl.addLayout(sr); ll.addWidget(lb)

        # Card 3: Cold-As-Ice Simulation Bias Dials + Scenario Presets
        db = QGroupBox("Cold-As-Ice Emitter Dials (Simulation Bias)")
        dv = QVBoxLayout(db)
        self.preset_combo = QComboBox(); self.preset_combo.addItems(list(DIAL_PRESETS.keys()))
        dv.addWidget(QLabel("Scenario Modeling Preset:")); dv.addWidget(self.preset_combo)
        dg = QGridLayout(); dg.setSpacing(4)
        self.dials: list[QDial] = []
        for idx, (t, lo, hi, init, sc, unit) in enumerate((
            ("Cryo Bias", -40, 20, -6, 1.0, "°C"), ("Temp Off", -20, 20, 0, 1.0, "°C"), ("Sim Wind", 0, 120, 28, 1.0, "km/h"),
            ("Grey Bias", -50, 50, 0, 1.0, "%"), ("RH Bias", -40, 40, 0, 1.0, "%"), ("Press Δ", -40, 40, 0, 1.0, "hPa"),
            ("Polar Gain", 2, 40, 16, 0.1, "x"), ("Harmonic", 2, 45, 12, 1.0, "Hz"), ("Gate Freq", 1, 40, 10, 1.0, "Hz"),
        )):
            card, dial, _ = make_dial_card(t, lo, hi, init, sc, unit, self._push_controls)
            dg.addWidget(card, idx // 3, idx % 3); self.dials.append(dial)
        (self.dial_cold_bias, self.dial_temp_off, self.dial_wind, self.dial_grey, self.dial_moist,
         self.dial_press, self.dial_gain, self.dial_harm, self.dial_gate) = self.dials
        dv.addLayout(dg); ll.addWidget(db)

        # Card 4: DSP & Forecast
        dsp_b = QGroupBox("DSP / Duty / Forecast Horizon"); df = QFormLayout(dsp_b)
        self.chk_filter = QCheckBox("SOS Bandpass Enabled"); self.chk_filter.setChecked(True)
        self.spin_lo = QDoubleSpinBox(); self.spin_lo.setRange(0.2, 100.0); self.spin_lo.setValue(0.8)
        self.spin_hi = QDoubleSpinBox(); self.spin_hi.setRange(2.0, 240.0); self.spin_hi.setValue(48.0)
        pb = QHBoxLayout(); pb.addWidget(self.spin_lo); pb.addWidget(QLabel("–")); pb.addWidget(self.spin_hi)
        df.addRow(self.chk_filter); df.addRow("Passband (Hz):", pb)
        self.pulse_combo = QComboBox(); self.pulse_combo.addItems(["AUTO", "IN", "OUT"]); df.addRow("Pulse Mode:", self.pulse_combo)
        self.chk_manual_duty = QCheckBox("Manual Duty")
        self.spin_duty = QDoubleSpinBox(); self.spin_duty.setRange(0.05, 0.95); self.spin_duty.setSingleStep(0.05); self.spin_duty.setValue(0.50)
        df.addRow(self.chk_manual_duty, self.spin_duty)
        self.spin_carrier_off = QDoubleSpinBox(); self.spin_carrier_off.setRange(-20.0, 20.0); df.addRow("Carrier Δ (MHz):", self.spin_carrier_off)
        self.horizon_combo = QComboBox(); self.horizon_combo.addItems(["1 Day (24h)", "3 Days (72h)", "1 Week (168h)", "1 Month (720h)"]); self.horizon_combo.setCurrentIndex(2)
        df.addRow("Chart Horizon:", self.horizon_combo)
        self.spin_cadence = QSpinBox(); self.spin_cadence.setRange(250, 5000); self.spin_cadence.setSingleStep(100); self.spin_cadence.setValue(1000)
        df.addRow("Cadence (ms):", self.spin_cadence); ll.addWidget(dsp_b)

        # Card 5: Session & Exports
        sb = QGroupBox("Session & Persistence"); sl = QVBoxLayout(sb)
        self.btn_run = QPushButton("RUNNING (Click to Pause)"); self.btn_run.setObjectName("MasterRunBtn"); self.btn_run.setCheckable(True); self.btn_run.setChecked(True)
        sl.addWidget(self.btn_run)
        br = QHBoxLayout()
        self.btn_ai_now = QPushButton("Briefing Now"); self.btn_flush = QPushButton("Flush DB"); self.btn_csv = QPushButton("CSV"); self.btn_md = QPushButton("AI .md")
        for w in (self.btn_ai_now, self.btn_flush, self.btn_csv, self.btn_md): br.addWidget(w)
        sl.addLayout(br)
        tr = QHBoxLayout()
        self.chk_ai = QCheckBox("AI Eval"); self.chk_ai.setChecked(True)
        self.chk_udp = QCheckBox("UDP"); self.chk_udp.setChecked(True)
        self.chk_rec = QCheckBox("SQLite"); self.chk_rec.setChecked(True)
        for w in (self.chk_ai, self.chk_udp, self.chk_rec): tr.addWidget(w)
        sl.addLayout(tr); ll.addWidget(sb); ll.addStretch(1)

        # Right Workspace
        rp = QWidget(); rl = QVBoxLayout(rp); rl.setContentsMargins(2, 2, 2, 2); rl.setSpacing(6)
        splitter.addWidget(rp); splitter.setStretchFactor(1, 1)

        kpi_row = QHBoxLayout(); kpi_row.setSpacing(5)
        self.kpi_labels: list[tuple[QLabel, QLabel]] = []
        for title, val, sub in (
            ("WIND CHILL", "-- °C", "Ambient"), ("THERMO / LCL", "-- m", "θe -- K"),
            ("OPACITY / τ", "-- %", "Tr --"), ("DOPPLER / M-P", "-- dBZ", "R -- mm/h"),
            ("ACTIVE SAT", "--", "El --° | Δf --"), ("OMEGA / 132", "--", "Duty --"),
            ("WARNING / TREND", "--", "1D / 1M --"),
        ):
            f, lv, ls = make_kpi_card(title, val, sub); kpi_row.addWidget(f, 1); self.kpi_labels.append((lv, ls))
        rl.addLayout(kpi_row)

        self.tabs = QTabWidget(); rl.addWidget(self.tabs, 1)
        self._build_skyview_tab()
        self._build_ai_tab()
        self._build_synoptic_tab()
        self._build_sounding_tab()
        self._build_forecast_tab()
        self._build_dsp_tab()
        self._build_orbit_tab()
        self._build_log_tab()
        self.statusBar().showMessage("Booting live Open-Meteo, RainViewer, Skyfield & Gemini multi-horizon workbench…")

    def _populate_cities(self, region: str) -> None:
        self.node_combo.blockSignals(True)
        cur = self.node_combo.currentText()
        items = [k for k, (_, _, r) in GLOBAL_NODES.items() if region == "ALL" or r == region]
        self.node_combo.clear(); self.node_combo.addItems(items)
        comp = QCompleter(items, self.node_combo); comp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive); comp.setFilterMode(Qt.MatchFlag.MatchContains)
        self.node_combo.setCompleter(comp)
        if cur in items:
            self.node_combo.setCurrentText(cur)
        self.node_combo.blockSignals(False)

    def _build_skyview_tab(self) -> None:
        tab = QWidget(); hl = QHBoxLayout(tab); col = QVBoxLayout()
        self.skyview_canvas = SkyViewCanvas(); col.addWidget(self.skyview_canvas, 1)

        scrub_row = QHBoxLayout()
        self.btn_radar_play = QPushButton("Play Loop"); self.btn_radar_play.setCheckable(True)
        self.btn_radar_step = QPushButton("Next")
        self.radar_scrubber = QSlider(Qt.Orientation.Horizontal); self.radar_scrubber.setRange(0, 0)
        self.radar_frame_lbl = QLabel("Frame: --")
        scrub_row.addWidget(self.btn_radar_play); scrub_row.addWidget(self.btn_radar_step)
        scrub_row.addWidget(self.radar_scrubber, 1); scrub_row.addWidget(self.radar_frame_lbl)
        col.addLayout(scrub_row)

        bar = QHBoxLayout()
        self.basemap_combo = QComboBox()
        self.basemap_combo.addItem("NASA GIBS Blue Marble", "NASA_GIBS")
        self.basemap_combo.addItem("OpenStreetMap (Dark)", "OSM_DARK")
        self.basemap_combo.addItem("Grid Only (Offline)", "GRID")
        self.zoom_spin = QSpinBox(); self.zoom_spin.setRange(2, RAINVIEWER_MAX_ZOOM); self.zoom_spin.setValue(5); self.zoom_spin.setPrefix("z")
        self.frames_spin = QSpinBox(); self.frames_spin.setRange(1, 12); self.frames_spin.setValue(8); self.frames_spin.setSuffix(" fr")
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal); self.opacity_slider.setRange(0, 100); self.opacity_slider.setValue(80); self.opacity_slider.setFixedWidth(80)
        self.btn_save_sky = QPushButton("Save PNG")
        for w in (self.basemap_combo, self.zoom_spin, self.frames_spin, QLabel("α:"), self.opacity_slider, self.btn_save_sky): bar.addWidget(w)
        col.addLayout(bar)

        ov = QHBoxLayout()
        self.chk_ppi = QCheckBox("PPI Sweep"); self.chk_ppi.setChecked(True)
        self.chk_plume = QCheckBox("Cold Plume"); self.chk_plume.setChecked(True)
        self.chk_sats_ov = QCheckBox("Satellites"); self.chk_sats_ov.setChecked(True)
        self.chk_cov = QCheckBox("Coverage Mask"); self.chk_cov.setChecked(True)
        self.skyview_status_lbl = QLabel("Awaiting frames…")
        for w in (self.chk_ppi, self.chk_plume, self.chk_sats_ov, self.chk_cov): ov.addWidget(w)
        ov.addStretch(1); ov.addWidget(self.skyview_status_lbl); col.addLayout(ov)
        hl.addLayout(col, 3)

        side = QGroupBox("Live Surface & Layer Feed (Open-Meteo)"); side.setMinimumWidth(265); side.setMaximumWidth(325)
        sl = QVBoxLayout(side)
        self.wx_summary_lbl = QLabel("Fetching live weather…"); self.wx_summary_lbl.setWordWrap(True); self.wx_summary_lbl.setStyleSheet("font-family:Consolas; font-size:10px;")
        sl.addWidget(self.wx_summary_lbl)
        self.wx_table = QTableWidget(14, 2); self.wx_table.setHorizontalHeaderLabels(["Metric", "Value"])
        self.wx_table.verticalHeader().setVisible(False); self.wx_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.wx_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch); sl.addWidget(self.wx_table, 1)
        attr = QLabel("Radar: RainViewer · Weather: Open-Meteo (CC BY 4.0)\nBasemap: NASA GIBS / © OpenStreetMap contributors"); attr.setStyleSheet("font-size:9px; opacity:0.7;")
        sl.addWidget(attr); hl.addWidget(side, 1)
        self.tabs.addTab(tab, "Doppler SkyView")

    def _build_ai_tab(self) -> None:
        tab = QWidget(); vl = QVBoxLayout(tab); vl.setSpacing(6)
        hrow = QHBoxLayout(); hrow.setSpacing(6)
        self.h_cards = [
            make_horizon_card("1-DAY (24 HOURS)", "#32dcff"),
            make_horizon_card("3-DAY (72 HOURS)", "#45ff9e"),
            make_horizon_card("1-WEEK (168 HOURS)", "#ffd166"),
            make_horizon_card("1-MONTH (720H · RANGE)", "#c975ff"),
        ]
        for f, _, _, _ in self.h_cards: hrow.addWidget(f, 1)
        vl.addLayout(hrow)

        sp = QSplitter(Qt.Orientation.Horizontal)
        left_w = QWidget(); l_v = QVBoxLayout(left_w); l_v.setContentsMargins(0, 0, 0, 0)
        l_v.addWidget(QLabel("Real-Time AI Analyzing Summary, Warning Diagnostics & Synoptic Assessment:"))
        self.ai_summary_box = QPlainTextEdit(); self.ai_summary_box.setReadOnly(True); l_v.addWidget(self.ai_summary_box, 1)
        l_v.addWidget(QLabel("Dial Interaction Theory & Simulation Scenario Recipe (Software Modeling Only):"))
        self.ai_theory_box = QPlainTextEdit(); self.ai_theory_box.setReadOnly(True); l_v.addWidget(self.ai_theory_box, 1)
        sp.addWidget(left_w)

        qa_box = QGroupBox("Ask AI — Zone, Forecast & Dial Theory Console")
        qv = QVBoxLayout(qa_box)
        self.qa_output = QPlainTextEdit(); self.qa_output.setReadOnly(True)
        self.qa_output.setPlainText("Ask about the active city/GPS forecast, radar echoes, or how specific simulation dials shift LCL, VPD, optical depth τ, or wind chill.")
        qr = QHBoxLayout()
        self.qa_input = QLineEdit(); self.qa_input.setPlaceholderText("e.g., How should I tune dials to simulate a cold-air outbreak at this GPS zone?")
        self.qa_send_btn = QPushButton("Ask AI")
        qr.addWidget(self.qa_input, 1); qr.addWidget(self.qa_send_btn)
        qv.addWidget(self.qa_output, 1); qv.addLayout(qr)
        sp.addWidget(qa_box); sp.setStretchFactor(0, 3); sp.setStretchFactor(1, 2)
        vl.addWidget(sp, 1)
        self.tabs.addTab(tab, "AI Predictions & Theory")

    def _build_synoptic_tab(self) -> None:
        tab = QWidget(); vl = QVBoxLayout(tab)
        self.synoptic_canvas = SynopticWeatherRenderer(); vl.addWidget(self.synoptic_canvas, 1)
        bar = QHBoxLayout(); bar.addWidget(QLabel("Mesoscale Eulerian grid: Marching-Squares 2 hPa isobars, thermal gradient, fronts, RK2 flow & Warning Ribbon"))
        bar.addStretch(1); self.btn_save_syn = QPushButton("Save Synoptic PNG"); bar.addWidget(self.btn_save_syn); vl.addLayout(bar)
        self.tabs.addTab(tab, "Synoptic Graphic")

    def _build_sounding_tab(self) -> None:
        tab = QWidget(); vl = QVBoxLayout(tab)
        self.sounding_canvas = AtmosphericSoundingCanvas(); vl.addWidget(self.sounding_canvas, 1)
        bar = QHBoxLayout(); bar.addWidget(QLabel("Hydrostatic 1000–200 hPa profile fusing surface T/Td/P + Open-Meteo cloud decks & 100 m shear"))
        bar.addStretch(1); self.btn_save_snd = QPushButton("Save Sounding PNG"); bar.addWidget(self.btn_save_snd); vl.addLayout(bar)
        self.tabs.addTab(tab, "Vertical Sounding")

    def _build_forecast_tab(self) -> None:
        tab = QWidget(); vl = QVBoxLayout(tab)
        self.fc_wc_plot = pg.PlotWidget(title="1D / 3D / 1W / 1M Wind-Chill Projection (+ Open-Meteo 7d Dashed Overlay)")
        self.fc_wc_plot.showGrid(x=True, y=True, alpha=0.25)
        self.fc_low = self.fc_wc_plot.plot(pen=pg.mkPen("#2c6282", width=1.0, style=Qt.PenStyle.DotLine))
        self.fc_high = self.fc_wc_plot.plot(pen=pg.mkPen("#2c6282", width=1.0, style=Qt.PenStyle.DotLine))
        self.fc_wc_plot.addItem(pg.FillBetweenItem(self.fc_low, self.fc_high, brush=QColor(54, 180, 235, 38)))
        self.fc_med = self.fc_wc_plot.plot(pen=pg.mkPen("#32dcff", width=2.2))
        self.fc_live = self.fc_wc_plot.plot(pen=pg.mkPen("#45ff9e", width=2.0, style=Qt.PenStyle.DashLine))
        for hx, col, lbl in ((24, "#32dcff", "1D"), (72, "#45ff9e", "3D"), (168, "#ffd166", "1W"), (720, "#c975ff", "1M")):
            self.fc_wc_plot.addItem(pg.InfiniteLine(pos=hx, angle=90, pen=pg.mkPen(col, width=1.0, style=Qt.PenStyle.DashLine), label=lbl, labelOpts={"position": 0.92, "color": col}))
        vl.addWidget(self.fc_wc_plot, 2)
        sp = QSplitter(Qt.Orientation.Horizontal)
        self.fc_grey_plot = pg.PlotWidget(title="Sky Grey Opacity Projection (%)"); self.fc_grey_curve = self.fc_grey_plot.plot(pen=pg.mkPen("#a4b8c8", width=1.8)); sp.addWidget(self.fc_grey_plot)
        self.fc_om_plot = pg.PlotWidget(title="Omega Complexity Projection"); self.fc_om_curve = self.fc_om_plot.plot(pen=pg.mkPen("#ffbe4f", width=1.8)); sp.addWidget(self.fc_om_plot)
        vl.addWidget(sp, 1); self.tabs.addTab(tab, "1D–1M Forecast")

    def _build_dsp_tab(self) -> None:
        tab = QWidget(); vl = QVBoxLayout(tab); sp = QSplitter(Qt.Orientation.Horizontal)
        self.osc_plot = pg.PlotWidget(title="Oscilloscope (Ch 0–2 & Emitter Gate)"); self.osc_plot.showGrid(x=True, y=True, alpha=0.25)
        self.osc_curves = [self.osc_plot.plot(pen=pg.mkPen(c, width=1.3)) for c in ("#32dcff", "#45ff9e", "#ffbe4f")]
        self.gate_curve = self.osc_plot.plot(pen=pg.mkPen("#ff6d94", width=1.0, style=Qt.PenStyle.DashLine)); sp.addWidget(self.osc_plot)
        self.psd_plot = pg.PlotWidget(title="Hann-Windowed Welch PSD (Ch 0)"); self.psd_plot.showGrid(x=True, y=True, alpha=0.25)
        self.psd_curve = self.psd_plot.plot(pen=pg.mkPen("#62d8ff", width=1.6)); sp.addWidget(self.psd_plot); vl.addWidget(sp, 1)
        self.rms_plot = pg.PlotWidget(title="21-Channel RMS Matrix (mV)")
        self.rms_bars = pg.BarGraphItem(x=np.arange(N_CHANNELS), height=np.zeros(N_CHANNELS), width=0.65, brush="#2a8ab8")
        self.rms_plot.addItem(self.rms_bars); vl.addWidget(self.rms_plot, 1)
        self.tabs.addTab(tab, "Telemetry & DSP")

    def _build_orbit_tab(self) -> None:
        tab = QWidget(); vl = QVBoxLayout(tab); sp = QSplitter(Qt.Orientation.Horizontal)
        self.radar_plot = pg.PlotWidget(title="Topocentric Sky Radar (Az / El)"); self.radar_plot.setAspectLocked(True)
        self.radar_plot.setXRange(-96, 96); self.radar_plot.setYRange(-96, 96); self.radar_plot.hideAxis("bottom"); self.radar_plot.hideAxis("left")
        th = np.linspace(0, 2 * np.pi, 180)
        for rv in (30, 60, 90): self.radar_plot.plot(rv * np.cos(th), rv * np.sin(th), pen=pg.mkPen("#24445c", style=Qt.PenStyle.DashLine))
        self.radar_sat_scatter = pg.ScatterPlotItem(size=12, pen=pg.mkPen("#e6fbff", width=1.2)); self.radar_plot.addItem(self.radar_sat_scatter)
        self.radar_sat_labels: list[pg.TextItem] = []; sp.addWidget(self.radar_plot)

        self.map_plot = pg.PlotWidget(title="WGS84 Ground Track (42 Global Stations)")
        self.map_plot.setXRange(-180, 180); self.map_plot.setYRange(-90, 90); self.map_plot.showGrid(x=True, y=True, alpha=0.25)
        for rl in (66.56, 0.0, -66.56): self.map_plot.plot([-180, 180], [rl, rl], pen=pg.mkPen("#2c6b8c", style=Qt.PenStyle.DotLine))
        self.map_nodes = pg.ScatterPlotItem(x=[v[1] for v in GLOBAL_NODES.values()], y=[v[0] for v in GLOBAL_NODES.values()], size=7, brush="#ffbe4f", symbol="t")
        self.map_plot.addItem(self.map_nodes); self.map_tracks: dict[str, pg.PlotDataItem] = {}
        self.map_sats = pg.ScatterPlotItem(size=11, brush="#45ff9e"); self.map_plot.addItem(self.map_sats); sp.addWidget(self.map_plot)
        sp.setStretchFactor(1, 2); vl.addWidget(sp, 2)

        self.pass_table = QTableWidget(0, 8)
        self.pass_table.setHorizontalHeaderLabels(["Satellite", "Sub-Lat", "Sub-Lon", "El (°)", "Az (°)", "Range (km)", "Doppler (kHz)", "FSPL (dB)"])
        self.pass_table.verticalHeader().setVisible(False); self.pass_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.pass_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch); vl.addWidget(self.pass_table, 1)
        self.tabs.addTab(tab, "Orbit & Pass Table")

    def _build_log_tab(self) -> None:
        tab = QWidget(); vl = QVBoxLayout(tab)
        vl.addWidget(QLabel("Event & Network Diagnostics Log:"))
        self.log_view = QPlainTextEdit(); self.log_view.setReadOnly(True); self.log_view.setMaximumBlockCount(400); vl.addWidget(self.log_view, 1)
        vl.addWidget(QLabel("Latest TelemetryPacket (JSON):"))
        self.json_preview = QPlainTextEdit(); self.json_preview.setReadOnly(True); self.json_preview.setMaximumHeight(220); vl.addWidget(self.json_preview)
        self.tabs.addTab(tab, "Log & JSON")

    def _connect_signals(self) -> None:
        self.theme_combo.currentTextChanged.connect(self._apply_theme)
        self.api_show_btn.toggled.connect(lambda c: self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Normal if c else QLineEdit.EchoMode.Password))
        self.api_connect_btn.clicked.connect(lambda: (self.api_status_lbl.setText("Verifying key…"), self.ai_worker.configure_client_async(self.api_key_edit.text(), self.model_combo.currentText(), verify=True)))
        self.region_combo.currentTextChanged.connect(self._populate_cities)
        self.node_combo.currentTextChanged.connect(self._on_node_changed)
        self.btn_lock_gps.clicked.connect(self._on_lock_gps)
        self.btn_refresh_live.clicked.connect(lambda: self._trigger_live_refresh(force=True))
        self.btn_load_tle.clicked.connect(self._on_load_tles)
        self.sat_combo.currentTextChanged.connect(self._push_controls)
        self.preset_combo.currentTextChanged.connect(self._on_apply_preset)

        self.basemap_combo.currentIndexChanged.connect(lambda: self._trigger_skyview_refresh(False))
        self.zoom_spin.valueChanged.connect(lambda: self._trigger_skyview_refresh(False))
        self.frames_spin.valueChanged.connect(lambda: self._trigger_skyview_refresh(False))
        self.btn_radar_play.toggled.connect(lambda p: (self._radar_timer.start(650) if p else self._radar_timer.stop(), self.btn_radar_play.setText("Pause" if p else "Play Loop")))
        self.btn_radar_step.clicked.connect(self._step_radar_frame)
        self.radar_scrubber.valueChanged.connect(self._on_radar_scrub)
        self.opacity_slider.valueChanged.connect(lambda v: (setattr(self.skyview_canvas, "_radar_opacity", v / 100.0), self.skyview_canvas.update()))
        self.btn_save_sky.clicked.connect(lambda: self._save_png(self.skyview_canvas, "skyview_v8.png"))
        self.btn_save_syn.clicked.connect(lambda: self._save_png(self.synoptic_canvas, "synoptic_v8.png"))
        self.btn_save_snd.clicked.connect(lambda: self._save_png(self.sounding_canvas, "sounding_v8.png"))

        for chk in (self.chk_ppi, self.chk_plume, self.chk_sats_ov, self.chk_cov):
            chk.toggled.connect(lambda: (
                setattr(self.skyview_canvas, "_show_ppi", self.chk_ppi.isChecked()),
                setattr(self.skyview_canvas, "_show_plume", self.chk_plume.isChecked()),
                setattr(self.skyview_canvas, "_show_sats", self.chk_sats_ov.isChecked()),
                setattr(self.skyview_canvas, "_show_cov", self.chk_cov.isChecked()),
                self.skyview_canvas.update(),
            ))
        for w in (self.chk_live_wx, self.chk_auto_cycle, self.chk_filter, self.chk_manual_duty, self.chk_ai, self.chk_ai_stateful, self.chk_udp, self.chk_rec):
            w.toggled.connect(self._push_controls)
        for w in (self.spin_lo, self.spin_hi, self.spin_duty, self.spin_carrier_off, self.spin_cadence):
            w.valueChanged.connect(self._push_controls)
        for w in (self.pulse_combo, self.horizon_combo):
            w.currentIndexChanged.connect(self._push_controls)

        self.btn_run.toggled.connect(lambda c: (self.engine.set_paused(not c), self.btn_run.setText("RUNNING (Click to Pause)" if c else "PAUSED (Click to Resume)")))
        self.btn_ai_now.clicked.connect(self.engine.trigger_ai_now)
        self.btn_flush.clicked.connect(self.persister.request_flush)
        self.btn_csv.clicked.connect(self._on_export_csv)
        self.btn_md.clicked.connect(self._on_export_ai_md)
        self.qa_send_btn.clicked.connect(self._on_ask_ai)
        self.qa_input.returnPressed.connect(self._on_ask_ai)

        self.engine.cycle_ready.connect(self._on_cycle_ready)
        self.engine.log_event.connect(self._append_log)
        self.ai_worker.advice_ready.connect(self._on_ai_advice)
        self.ai_worker.qa_ready.connect(self._on_qa_ready)
        self.ai_worker.auth_status.connect(self._on_auth_status)
        self.persister.status_msg.connect(lambda m: self.statusBar().showMessage(m, 4000))
        self.weather_worker.weather_ready.connect(self._on_weather_ready)
        self.weather_worker.status_msg.connect(self._append_log)
        self.skyview_worker.skyview_ready.connect(self._on_skyview_ready)
        self.skyview_worker.status_msg.connect(self._append_log)

    def _apply_theme(self, name: str) -> None:
        QApplication.instance().setStyleSheet(build_qss(name))
        is_light = name == "Light Lab"
        pbg = "#ffffff" if is_light else "#091018"
        pfg = "#182433" if is_light else "#b8cde0"
        for plt in (self.fc_wc_plot, self.fc_grey_plot, self.fc_om_plot, self.osc_plot, self.psd_plot, self.rms_plot, self.radar_plot, self.map_plot):
            plt.setBackground(pbg)
            for ax in ("bottom", "left"):
                plt.getAxis(ax).setPen(pfg); plt.getAxis(ax).setTextPen(pfg)

    def _on_apply_preset(self, name: str) -> None:
        if name == "Custom / Manual" or name not in DIAL_PRESETS:
            return
        vals = DIAL_PRESETS[name]
        for dial, val in zip(self.dials, vals):
            dial.blockSignals(True); dial.setValue(val); dial.blockSignals(False)
            dial.valueChanged.emit(val)
        self._append_log(f"Applied simulation scenario preset: {name}")
        self._push_controls(); self.engine.trigger_ai_now()

    def _current_controls(self) -> EmitterControls:
        hm = {0: 24, 1: 72, 2: 168, 3: 720}
        node = self.node_combo.currentText().strip()
        if node not in GLOBAL_NODES:
            node = "VANCOUVER_BC"
        return EmitterControls(
            node_name=node, satellite_mode=self.sat_combo.currentText(), auto_cycle_nodes=self.chk_auto_cycle.isChecked(),
            use_live_weather=self.chk_live_wx.isChecked(), pulse_mode=self.pulse_combo.currentText(),
            filter_enabled=self.chk_filter.isChecked(), filter_low_hz=float(self.spin_lo.value()), filter_high_hz=float(self.spin_hi.value()),
            temp_offset_c=float(self.dial_temp_off.value()), cold_emitter_bias_c=float(self.dial_cold_bias.value()),
            wind_speed_kmh=float(self.dial_wind.value()), grey_opacity_bias_pct=float(self.dial_grey.value()),
            moisture_bias_pct=float(self.dial_moist.value()), pressure_anomaly_hpa=float(self.dial_press.value()),
            carrier_offset_mhz=float(self.spin_carrier_off.value()), manual_duty_override=self.chk_manual_duty.isChecked(),
            manual_duty_ratio=float(self.spin_duty.value()), polar_gain=float(self.dial_gain.value()) * 0.1,
            harmonic_freq_hz=float(self.dial_harm.value()), gate_freq_hz=float(self.dial_gate.value()),
            cadence_ms=int(self.spin_cadence.value()), forecast_horizon_h=hm.get(self.horizon_combo.currentIndex(), 168),
            ai_enabled=self.chk_ai.isChecked(), ai_stateful=self.chk_ai_stateful.isChecked(),
            udp_enabled=self.chk_udp.isChecked(), recording_enabled=self.chk_rec.isChecked(),
        )

    def _push_controls(self) -> None:
        self.engine.update_controls(self._current_controls())

    def _trigger_live_refresh(self, force: bool = False) -> None:
        node = self.node_combo.currentText().strip()
        lat, lon, _ = GLOBAL_NODES.get(node, (49.2827, -123.1207, "CUSTOM"))
        self.weather_worker.request_node(node, lat, lon, force=force)
        self._trigger_skyview_refresh(force=force)

    def _trigger_skyview_refresh(self, force: bool = False) -> None:
        node = self.node_combo.currentText().strip()
        lat, lon, _ = GLOBAL_NODES.get(node, (49.2827, -123.1207, "CUSTOM"))
        self.skyview_worker.request_view(node, lat, lon, self.zoom_spin.value(), str(self.basemap_combo.currentData()), self.frames_spin.value(), force)

    def _on_node_changed(self, name: str) -> None:
        if name not in GLOBAL_NODES:
            return
        lat, lon, _ = GLOBAL_NODES[name]
        self.gps_lat_spin.setValue(lat); self.gps_lon_spin.setValue(lon)
        self.ai_worker.reset_context(); self._push_controls(); self._trigger_live_refresh(force=False)

    def _on_lock_gps(self) -> None:
        name = (self.gps_name_edit.text().strip().upper().replace(" ", "_") or f"GPS_{self.gps_lat_spin.value():.2f}_{self.gps_lon_spin.value():.2f}")
        lat, lon = self.gps_lat_spin.value(), self.gps_lon_spin.value()
        self.engine.register_custom_node(name, lat, lon, "CUSTOM")
        self.region_combo.setCurrentText("ALL"); self._populate_cities("ALL")
        self.node_combo.setCurrentText(name)
        self.map_nodes.setData(x=[v[1] for v in GLOBAL_NODES.values()], y=[v[0] for v in GLOBAL_NODES.values()])
        self._append_log(f"Locked custom GPS zone {name} ({lat:.4f}, {lon:.4f})")

    def _on_load_tles(self) -> None:
        dlg = TleLoaderDialog(self._current_tles, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            parsed = dlg.parsed_triplets()
            if not parsed:
                QMessageBox.warning(self, "Invalid TLEs", "No valid 3-line TLE sets found."); return
            self._current_tles = parsed; names = self.engine.replace_satellites(parsed)
            self.sat_combo.blockSignals(True); self.sat_combo.clear(); self.sat_combo.addItem("AUTO_MAX_EL"); self.sat_combo.addItems(names); self.sat_combo.blockSignals(False)
            self._push_controls()

    def _step_radar_frame(self) -> None:
        if self.skyview_canvas._bundle and self.skyview_canvas._bundle.radar_frames:
            n = len(self.skyview_canvas._bundle.radar_frames)
            nxt = (self.skyview_canvas._frame_idx + 1) % n
            self.radar_scrubber.setValue(nxt)

    def _on_radar_scrub(self, idx: int) -> None:
        if self.skyview_canvas._bundle and self.skyview_canvas._bundle.radar_frames:
            self.skyview_canvas.set_frame_index(idx)
            ts, dbz = self.skyview_canvas.current_frame_info()
            self.radar_frame_lbl.setText(f"Frame {idx + 1}/{len(self.skyview_canvas._bundle.radar_frames)} ({ts})")
            self.engine.set_radar_meta(ts, dbz)

    def _on_ask_ai(self) -> None:
        q = self.qa_input.text().strip()
        if not q:
            return
        self.qa_input.clear()
        node = self.node_combo.currentText().strip()
        ctx = json.dumps({"node": node, "dials": self.engine._dial_dict(self._current_controls()),
                          "wc_c": self._last_bundle.packet.arctic_wind_chill_c if self._last_bundle else None,
                          "pressure_hpa": self._last_bundle.packet.barometric_pressure_hpa if self._last_bundle else None})
        self.qa_output.appendPlainText(f"\n— Query sent for {node}…")
        self.ai_worker.submit_question(node, ctx, q, self.chk_ai.isChecked(), self.chk_ai_stateful.isChecked())

    def _save_png(self, widget: QWidget, default_name: str) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Graphic PNG", default_name, "PNG Files (*.png)")
        if path and widget.grab().save(path, "PNG"):
            self._append_log(f"Saved graphic PNG → {path}")

    def _on_export_csv(self) -> None:
        self.persister.request_flush()
        out, _ = QFileDialog.getSaveFileName(self, "Export CSV", "polar_omega_v8_export.csv", "CSV Files (*.csv)")
        if not out:
            return
        try:
            conn = sqlite3.connect(self._db_path)
            rows = conn.execute(f"SELECT {', '.join(PACKET_FIELDS)} FROM polar_telemetry_stream ORDER BY id ASC").fetchall()
            conn.close()
            with Path(out).open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh); w.writerow(PACKET_FIELDS); w.writerows(rows)
            self._append_log(f"Exported {len(rows)} rows → {out}")
        except Exception as exc:
            QMessageBox.warning(self, "Export Failed", str(exc))

    def _on_export_ai_md(self) -> None:
        if self._last_ai_bundle is None or self._last_bundle is None:
            QMessageBox.information(self, "No Report Yet", "Wait for the first telemetry cycle before exporting."); return
        out, _ = QFileDialog.getSaveFileName(self, "Export AI Report (.md)", "polar_omega_v8_briefing.md", "Markdown (*.md)")
        if not out:
            return
        pk, ai = self._last_bundle.packet, self._last_ai_bundle
        md = (
            f"# POLAR-AERO OMEGA v8 — AI Weather & Simulation Briefing\n\n"
            f"- **Station:** {pk.node_location} ({pk.gps_lat:.4f}, {pk.gps_lon:.4f})\n"
            f"- **Timestamp:** {pk.utc_timestamp} | **AI Mode:** {ai.mode_badge}\n"
            f"- **Warning Level:** **L{pk.warning_level_num} · {pk.warning_level_label}** — {ai.warning_triggers}\n\n"
            f"## Real-Time Analysis\n{ai.summary}\n\n{ai.synoptic_analysis}\n\n"
            f"## Multi-Horizon Predictions\n"
            f"- **1-Day (24h):** {pk.forecast_1d_wc_c:.1f}°C ({ai.pred_1d_wc_delta_c:+.1f}°C) — {ai.pred_1d_summary}\n"
            f"- **3-Day (72h):** {pk.forecast_3d_wc_c:.1f}°C ({ai.pred_3d_wc_delta_c:+.1f}°C) — {ai.pred_3d_summary}\n"
            f"- **1-Week (168h):** {pk.forecast_1w_wc_c:.1f}°C ({ai.pred_1w_wc_delta_c:+.1f}°C) — {ai.pred_1w_summary}\n"
            f"- **1-Month (720h, low-skill):** {pk.forecast_1m_wc_c:.1f}°C ({ai.pred_1m_wc_delta_c:+.1f}°C) — {ai.pred_1m_summary}\n\n"
            f"## Dial Theory & Scenario Recipe (Simulation Only)\n{ai.dial_theory_analysis}\n\n{ai.dial_scenario_recipe}\n\n"
            f"## Recommended Action\n{ai.recommended_action}\n"
        )
        Path(out).write_text(md, encoding="utf-8")
        self._append_log(f"Exported AI Markdown briefing → {out}")

    @pyqtSlot(bool, str)
    def _on_auth_status(self, ok: bool, msg: str) -> None:
        self.api_status_lbl.setStyleSheet(f"color:{'#45ff9e' if ok else '#ffad60'}; font-size:10px;")
        self.api_status_lbl.setText(msg)
        self.ai_mode_pill.setText("GEMINI LIVE" if ok else "LOCAL ENGINE")
        self._append_log(f"[AI Auth] {msg}")

    @pyqtSlot(str)
    def _on_qa_ready(self, text: str) -> None:
        self.qa_output.appendPlainText(f"\n{text}\n")

    @pyqtSlot(object)
    def _on_ai_advice(self, b: AIAdviceBundle) -> None:
        self._last_ai_bundle = b
        self.engine.set_ai_advice(b)
        self.ai_mode_pill.setText(b.mode_badge)
        self.ai_summary_box.setPlainText(
            f"[{b.mode_badge} @ {b.generated_utc}]  WARNING L{b.warning_level} · {b.warning_label}  |  TREND: {b.trend}  |  DUTY SHIFT: {b.duty_shift:+.4f}\n"
            f"Triggers: {b.warning_triggers}\n\nSummary:\n{b.summary}\n\nSynoptic Analysis:\n{b.synoptic_analysis}\n\nRecommended Action:\n{b.recommended_action}"
            + (f"\n\nInteraction ID: {b.interaction_id}" if b.interaction_id else "")
        )
        self.ai_theory_box.setPlainText(f"THEORY ANALYSIS:\n{b.dial_theory_analysis}\n\nSCENARIO DIAL RECIPE (SIMULATION ONLY):\n{b.dial_scenario_recipe}")
        self.h_cards[0][3].setText(b.pred_1d_summary); self.h_cards[1][3].setText(b.pred_3d_summary)
        self.h_cards[2][3].setText(b.pred_1w_summary); self.h_cards[3][3].setText(b.pred_1m_summary)
        self._append_log(f"[{b.mode_badge}] L{b.warning_level} {b.warning_label} / {b.trend} | {b.summary[:90]}")

    @pyqtSlot(object)
    def _on_weather_ready(self, obs: LiveWeatherObs) -> None:
        self.engine.set_live_weather(obs)
        self.wx_summary_lbl.setText(f"{obs.node_name} ({obs.lat:.3f}, {obs.lon:.3f})\n{WMO_CODES.get(obs.weather_code, f'WMO {obs.weather_code}')} · {obs.fetched_utc}\n{obs.daily_summary}")
        rows = [
            ("Temp (2m)", f"{obs.temp_c:.1f} °C"), ("Apparent", f"{obs.apparent_c:.1f} °C"), ("Dew Point", f"{obs.dew_point_c:.1f} °C"),
            ("Rel. Humidity", f"{obs.rh_pct:.0f} %"), ("Pressure MSL", f"{obs.pressure_msl_hpa:.1f} hPa"), ("Surface Press", f"{obs.surface_pressure_hpa:.1f} hPa"),
            ("Cloud L/M/H", f"{obs.cloud_low_pct:.0f}/{obs.cloud_mid_pct:.0f}/{obs.cloud_high_pct:.0f}%"),
            ("Wind 10m", f"{obs.wind_speed_kmh:.1f} km/h @ {obs.wind_dir_deg:.0f}°"),
            ("Wind 100m", f"{obs.wind_speed_100m_kmh:.1f} km/h @ {obs.wind_dir_100m_deg:.0f}°"),
            ("Gusts 10m", f"{obs.wind_gusts_kmh:.1f} km/h"), ("Precip / Rain", f"{obs.precip_mm:.2f} / {obs.rain_mm:.2f} mm"),
            ("Snowfall", f"{obs.snowfall_cm:.2f} cm"), ("Shortwave Rad", f"{obs.shortwave_wm2:.0f} W/m²"),
            ("Daily Range", obs.daily_summary[:30]),
        ]
        for r, (k, v) in enumerate(rows):
            self.wx_table.setItem(r, 0, QTableWidgetItem(k)); self.wx_table.setItem(r, 1, QTableWidgetItem(v))

    @pyqtSlot(object)
    def _on_skyview_ready(self, bundle: SkyViewBundle) -> None:
        self.skyview_canvas.set_bundle(bundle)
        self.skyview_status_lbl.setText(bundle.status_text)
        n = len(bundle.radar_frames)
        self.radar_scrubber.blockSignals(True)
        self.radar_scrubber.setRange(0, max(0, n - 1))
        self.radar_scrubber.setValue(max(0, n - 1))
        self.radar_scrubber.blockSignals(False)
        ts, dbz = self.skyview_canvas.current_frame_info()
        self.radar_frame_lbl.setText(f"Frame {n}/{n} ({ts})" if n else "Frame: Offline")
        self.engine.set_radar_meta(ts, dbz)

    @pyqtSlot(str)
    def _append_log(self, msg: str) -> None:
        self.log_view.appendPlainText(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}Z] {msg}")

    @pyqtSlot(object)
    def _on_cycle_ready(self, b: CycleBundle) -> None:
        self._last_bundle = b
        pk, ai = b.packet, b.ai_advice
        w_lbl, w_hex, _ = WARNING_LEVELS[pk.warning_level_num]

        # Top Alert Ribbon
        self.warn_gauge.set_level(pk.warning_level_num)
        self.warn_badge_lbl.setText(f"L{pk.warning_level_num} · {w_lbl}")
        self.warn_badge_lbl.setStyleSheet(f"background:{w_hex}; color:#071017; border-radius:4px; padding:3px 6px; font-family:Consolas; font-weight:800;")
        self.warn_trigger_lbl.setText(f"{pk.node_location} ({pk.gps_lat:.2f}°, {pk.gps_lon:.2f}°) | {ai.warning_triggers}")

        # KPI Row
        self.kpi_labels[0][0].setText(f"{pk.arctic_wind_chill_c:.1f} °C"); self.kpi_labels[0][1].setText(f"Amb {pk.ambient_temp_c:.1f}°C | {pk.data_source_mode}")
        self.kpi_labels[1][0].setText(f"LCL {pk.lcl_altitude_m:.0f} m"); self.kpi_labels[1][1].setText(f"Td {pk.dew_point_c:.1f}°C | θe {pk.theta_e_k:.0f}K | ρ {pk.air_density_kg_m3:.2f}")
        self.kpi_labels[2][0].setText(f"{pk.sky_grey_opacity_pct:.1f} %"); self.kpi_labels[2][1].setText(f"τ {pk.cloud_optical_depth:.2f} | Tr {pk.solar_transmittance:.2f}")
        self.kpi_labels[3][0].setText(f"{pk.radar_dbz_est:.1f} dBZ"); self.kpi_labels[3][1].setText(f"R {pk.rain_rate_mm_h:.2f} mm/h | {pk.radar_frame_utc}")
        self.kpi_labels[4][0].setText(pk.satellite_identifier[:13]); self.kpi_labels[4][1].setText(f"El {pk.topocentric_elevation:+.1f}° | Δf {pk.doppler_shift_khz:+.2f} kHz")
        self.kpi_labels[5][0].setText(f"Ω {pk.omega_acid_complexity:.1f}"); self.kpi_labels[5][1].setText(f"132={pk.algo_132_em_yy_4dd:.1f} | D={pk.transistor_duty_ratio:.3f}")
        self.kpi_labels[6][0].setStyleSheet(f"color:{w_hex}; font-size:14px; font-weight:700; font-family:Consolas;")
        self.kpi_labels[6][0].setText(f"L{pk.warning_level_num} · {ai.trend}"); self.kpi_labels[6][1].setText(f"1D {pk.forecast_1d_wc_c:.1f}° | 1M {pk.forecast_1m_wc_c:.1f}°")

        # Horizon Cards
        for i, (val, dlt) in enumerate(((pk.forecast_1d_wc_c, ai.pred_1d_wc_delta_c), (pk.forecast_3d_wc_c, ai.pred_3d_wc_delta_c), (pk.forecast_1w_wc_c, ai.pred_1w_wc_delta_c), (pk.forecast_1m_wc_c, ai.pred_1m_wc_delta_c))):
            self.h_cards[i][1].setText(f"{val:.1f} °C"); self.h_cards[i][2].setText(f"AI Δ {dlt:+.1f} °C")

        # Graphics Canvases
        self.skyview_canvas.update_live(pk.node_location, pk.arctic_wind_chill_c, pk.wind_dir_deg, pk.wind_speed_kmh, pk.sky_grey_opacity_pct, float(self.dial_cold_bias.value()), b.sat_snapshots)
        self.synoptic_canvas.update_state(pk, ai, float(self.dial_cold_bias.value()))
        self.sounding_canvas.set_profile(pk.node_location, b.vertical_profile)

        # Plots
        for i in range(3): self.osc_curves[i].setData(b.t_axis, b.ch_preview[i])
        self.gate_curve.setData(b.t_axis, (b.gate_wave - 0.5) * 1.5); self.psd_curve.setData(b.freqs, b.psd_db); self.rms_bars.setOpts(height=b.ch_rms)

        fc = b.forecast
        self.fc_low.setData(fc.hours, fc.wc_low); self.fc_high.setData(fc.hours, fc.wc_high); self.fc_med.setData(fc.hours, fc.wc_median)
        self.fc_live.setData(fc.live_hours, fc.live_wc) if fc.live_hours.size > 0 else self.fc_live.clear()
        self.fc_grey_curve.setData(fc.hours, fc.grey_proj); self.fc_om_curve.setData(fc.hours, fc.omega_proj)

        for lbl in self.radar_sat_labels: self.radar_plot.removeItem(lbl)
        self.radar_sat_labels.clear()
        spots, slons, slats = [], [], []
        pal = ["#45ff9e", "#32dcff", "#ffbe4f", "#ff77a9", "#c975ff"]
        for i, s in enumerate(b.sat_snapshots):
            rp, ar = 90.0 - max(0.0, s.alt_deg), math.radians(s.az_deg)
            rx, ry, col = rp * math.sin(ar), rp * math.cos(ar), (pal[i % len(pal)] if s.alt_deg >= 0 else "#f56565")
            spots.append({"pos": (rx, ry), "brush": col})
            ti = pg.TextItem(f"{s.name[:8]} ({s.alt_deg:+.0f}°)", color=col, anchor=(0, 1)); ti.setPos(rx + 2, ry + 2)
            self.radar_plot.addItem(ti); self.radar_sat_labels.append(ti)
            slons.append(s.sub_lon); slats.append(s.sub_lat)
            if s.name not in self.map_tracks: self.map_tracks[s.name] = self.map_plot.plot(pen=pg.mkPen(pal[i % len(pal)], width=1.4))
            self.map_tracks[s.name].setData(s.track_lons, s.track_lats, connect="finite")
        self.radar_sat_scatter.setData(spots); self.map_sats.setData(x=slons, y=slats)

        self.pass_table.setRowCount(len(b.sat_snapshots))
        for r, s in enumerate(b.sat_snapshots):
            for c, val in enumerate((s.name, f"{s.sub_lat:.3f}", f"{s.sub_lon:.3f}", f"{s.alt_deg:+.2f}", f"{s.az_deg:.1f}", f"{s.range_km:.1f}", f"{s.doppler_khz:+.3f}", f"{s.fspl_db:.2f}")):
                it = QTableWidgetItem(val)
                if c == 3 and s.alt_deg >= 0.0: it.setForeground(QColor("#45ff9e"))
                self.pass_table.setItem(r, c, it)
        self.json_preview.setPlainText(json.dumps({f: getattr(pk, f) for f in PACKET_FIELDS}, indent=2))

    def closeEvent(self, event) -> None:
        self._radar_timer.stop(); self._wx_timer.stop()
        self.engine.stop(); self.weather_worker.stop(); self.skyview_worker.stop(); self.ai_worker.stop(); self.persister.stop()
        super().closeEvent(event)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="POLAR-AERO OMEGA v8 Atmospheric Radar & AI Workbench")
    ap.add_argument("--db", default=DEFAULT_DB_PATH)
    ap.add_argument("--log", default=DEFAULT_LOG_PATH)
    ap.add_argument("--jsonl", default=DEFAULT_JSONL_PATH)
    ap.add_argument("--udp-host", default=DEFAULT_UDP_HOST)
    ap.add_argument("--udp-port", type=int, default=DEFAULT_UDP_PORT)
    ap.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    ap.add_argument("--api-key", default="")
    return ap.parse_args()


def main() -> int:
    pg.setConfigOptions(antialias=True, background="#091018", foreground="#b8cde0")
    app = QApplication(sys.argv)
    win = MainWindow(parse_args())
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

