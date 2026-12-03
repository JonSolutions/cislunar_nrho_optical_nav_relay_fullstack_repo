"""
Domain: Cislunar NRHO Halo Orbit Stationkeeping, Optical Navigation & Deep-Space Laser Relay
Module: api.lunar_south_pole_relay_websocket_streaming_multiplexer
Standard: CCSDS-502.0-B-3-CISLUNAR
Primary Law: PointAheadAberrationAngle (4.2500e-05)
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import math
import os
import statistics
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

LOGGER = logging.getLogger("cislunar_nrho_.api.lunar_south_pole")

SIGNING_ENV_REF = os.environ.get("TELEMETRY_HMAC_REF", "dev-local-hmac-placeholder")
PRIMARY_LAW_COEFF: float = 4.25000000e-05
SECONDARY_LAW_COEFF: float = 4.20000000e-02
NOMINAL_BASELINE_A: float = 14.200000
NOMINAL_TOLERANCE_A: float = 0.001400
NOMINAL_BASELINE_B: float = 2650.000000
NOMINAL_TOLERANCE_B: float = 0.011000


class ShackletonRimGroundLinkState(str, Enum):
    COLD_STANDBY = "COLD_STANDBY"
    PRE_START_VERIFICATION = "PRE_START_VERIFICATION"
    CLOSED_LOOP_ACTIVE = "CLOSED_LOOP_ACTIVE"
    HIGH_GRADIENT_DAMPING = "HIGH_GRADIENT_DAMPING"
    DEGRADED_FALLBACK = "DEGRADED_FALLBACK"
    INTERLOCK_SCRAM_LATCHED = "INTERLOCK_SCRAM_LATCHED"


@dataclass(frozen=True)
class ShackletonRimGroundLinkFrame:
    frame_id: str
    facility_node: str
    timestamp_ms: int
    elevation_mask_deg: float
    multipath_fade_db: float
    specific_impulse_sec: float
    visual_magnitude_mv: float
    harmonic_distortion_ratio: float
    ambient_stress_factor: float
    redundant_channel_ok: bool = True

    def validate_physical_bounds(self) -> Tuple[bool, List[str]]:
        violations: List[str] = []
        if self.timestamp_ms <= 0:
            violations.append("timestamp_ms_must_be_positive")
        if math.isnan(self.elevation_mask_deg) or math.isinf(self.elevation_mask_deg):
            violations.append("elevation_mask_deg_non_finite")
        if math.isnan(self.multipath_fade_db) or math.isinf(self.multipath_fade_db):
            violations.append("multipath_fade_db_non_finite")
        if self.harmonic_distortion_ratio < 0.0 or self.harmonic_distortion_ratio > 1.0:
            violations.append("harmonic_distortion_out_of_unit_interval")
        if self.ambient_stress_factor <= 0.0:
            violations.append("ambient_stress_factor_non_positive")
        return (len(violations) == 0, violations)

    def compute_normalized_deviation(self) -> float:
        delta_a = abs(self.elevation_mask_deg - NOMINAL_BASELINE_A) / max(NOMINAL_BASELINE_A, 1e-9)
        delta_b = abs(self.specific_impulse_sec - NOMINAL_BASELINE_B) / max(NOMINAL_BASELINE_B, 1e-9)
        weighted = 0.62 * delta_a + 0.38 * delta_b
        return round(weighted * (1.0 + 0.25 * self.harmonic_distortion_ratio), 8)


@dataclass
class ShackletonRimGroundLinkKalmanStateVector:
    epoch_ms: int
    state_estimate: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    covariance_diag: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
    innovation_history: List[float] = field(default_factory=list)
    integrated_lyapunov_energy: float = 0.0
    consecutive_fault_ticks: int = 0
    regime: ShackletonRimGroundLinkState = ShackletonRimGroundLinkState.COLD_STANDBY

    def covariance_trace(self) -> float:
        return float(sum(max(c, 1e-12) for c in self.covariance_diag))

    def spectral_condition_proxy(self) -> float:
        clean = [max(c, 1e-12) for c in self.covariance_diag]
        return float(max(clean) / min(clean))

class ShackletonRimGroundLinkPrimaryEquilibriumSolverM12:
    """
    Production solver for ShackletonRimGroundLink (PrimaryEquilibriumSolver).
    Enforces PointAheadAberrationAngle (coeff=4.2500e-05)
    """

    def __init__(self, node_id: str, dt_sec: float = 0.005, gain_alpha: float = 0.42) -> None:
        self.node_id: str = node_id
        self.dt_sec: float = max(dt_sec, 1e-5)
        self.gain_alpha: float = max(min(gain_alpha, 0.995), 0.005)
        self.reference_setpoint: float = 14.200000
        self.tolerance_band: float = 0.001400
        self.state_vector = ShackletonRimGroundLinkKalmanStateVector(
            epoch_ms=int(time.time() * 1000),
            state_estimate=[14.200000, 0.0, 2.130000, 1.0],
            covariance_diag=[0.001400, 0.000700, 0.001120, 0.01],
        )
        self._telemetry_window: List[float] = []
        self._residual_window: List[float] = []
        self._audit_counter: int = 0

    def evaluate_governing_law(self, frame: ShackletonRimGroundLinkFrame) -> Dict[str, float]:
        primary_signal = float(frame.elevation_mask_deg)
        secondary_signal = float(frame.multipath_fade_db)
        coupled_signal = float(frame.specific_impulse_sec)
        norm_p = primary_signal / max(abs(self.reference_setpoint), 1e-9)
        norm_s = secondary_signal / max(abs(self.reference_setpoint * 0.25 + 1.0), 1e-9)
        non_linear_term = math.tanh(norm_p - 1.0) * math.exp(-0.15 * abs(norm_s))
        helmholtz_free_energy = (
            0.5 * (primary_signal - self.reference_setpoint) ** 2
            + 0.18 * coupled_signal * non_linear_term
            + PRIMARY_LAW_COEFF * (secondary_signal ** 2)
        )
        jacobian_determinant = 1.0 + self.gain_alpha * (1.0 - math.tanh(norm_p - 1.0) ** 2)
        damping_ratio = 1.0 / (1.0 + frame.harmonic_distortion_ratio * frame.ambient_stress_factor)
        return {
            "normalized_primary": round(norm_p, 8),
            "normalized_secondary": round(norm_s, 8),
            "non_linear_coupling": round(non_linear_term, 8),
            "helmholtz_energy": round(helmholtz_free_energy, 8),
            "jacobian_determinant": round(jacobian_determinant, 8),
            "effective_damping_ratio": round(damping_ratio, 8),
        }

    def step_extended_kalman_filter(self, frame: ShackletonRimGroundLinkFrame) -> Dict[str, Any]:
        is_valid, errors = frame.validate_physical_bounds()
        if not is_valid:
            self.state_vector.consecutive_fault_ticks += 1
            self.state_vector.regime = ShackletonRimGroundLinkState.DEGRADED_FALLBACK
            return {
                "status": "REJECTED_FRAME",
                "errors": errors,
                "regime": self.state_vector.regime.value,
            }
        x0, x1, x2, x3 = self.state_vector.state_estimate
        p0, p1, p2, p3 = self.state_vector.covariance_diag
        pred_x0 = x0 + self.dt_sec * x1
        pred_x1 = 0.96 * x1 - 0.12 * (x0 - self.reference_setpoint)
        pred_x2 = 0.88 * x2 + 0.12 * frame.specific_impulse_sec
        pred_x3 = max(0.05, min(2.5, x3 * (1.0 - 0.01 * frame.harmonic_distortion_ratio)))
        q_proc = max(self.tolerance_band * 0.05, 1e-7)
        pred_p0 = p0 + self.dt_sec * p1 + q_proc
        pred_p1 = p1 * 0.94 + q_proc
        pred_p2 = p2 * 0.95 + q_proc
        pred_p3 = p3 * 0.98 + q_proc * 0.1
        measurement_z = float(frame.elevation_mask_deg)
        r_noise = max(self.tolerance_band * (1.0 + frame.harmonic_distortion_ratio), 1e-6)
        innovation_y = measurement_z - pred_x0
        innovation_s = pred_p0 + r_noise
        kalman_gain_k0 = pred_p0 / innovation_s
        kalman_gain_k1 = (0.25 * pred_p1) / innovation_s
        upd_x0 = pred_x0 + kalman_gain_k0 * innovation_y
        upd_x1 = pred_x1 + kalman_gain_k1 * innovation_y
        upd_p0 = max((1.0 - kalman_gain_k0) * pred_p0, 1e-12)
        upd_p1 = max((1.0 - 0.25 * kalman_gain_k1) * pred_p1, 1e-12)
        mahalanobis_d2 = (innovation_y ** 2) / max(innovation_s, 1e-12)
        mahalanobis_dist = math.sqrt(max(mahalanobis_d2, 0.0))
        self.state_vector.epoch_ms = frame.timestamp_ms
        self.state_vector.state_estimate = [upd_x0, upd_x1, pred_x2, pred_x3]
        self.state_vector.covariance_diag = [upd_p0, upd_p1, pred_p2, pred_p3]
        self.state_vector.innovation_history.append(round(innovation_y, 8))
        if len(self.state_vector.innovation_history) > 128:
            self.state_vector.innovation_history.pop(0)
        self._telemetry_window.append(measurement_z)
        if len(self._telemetry_window) > 128:
            self._telemetry_window.pop(0)
        self._residual_window.append(mahalanobis_dist)
        if len(self._residual_window) > 128:
            self._residual_window.pop(0)
        self.state_vector.integrated_lyapunov_energy = round(
            0.92 * self.state_vector.integrated_lyapunov_energy + 0.08 * mahalanobis_d2, 8
        )
        self._transition_operational_regime(mahalanobis_dist, frame.redundant_channel_ok)
        self._audit_counter += 1
        return {
            "status": "CONVERGED",
            "node_id": self.node_id,
            "primary_metric": "elevation_mask_deg",
            "secondary_metric": "multipath_fade_db",
            "posterior_estimate": round(upd_x0, 7),
            "posterior_velocity": round(upd_x1, 7),
            "innovation_residual": round(innovation_y, 7),
            "kalman_gain": round(kalman_gain_k0, 7),
            "mahalanobis_distance": round(mahalanobis_dist, 7),
            "covariance_trace": round(self.state_vector.covariance_trace(), 8),
            "regime": self.state_vector.regime.value,
            "audit_seq": self._audit_counter,
        }

    def _transition_operational_regime(self, m_dist: float, redundant_ok: bool) -> None:
        if not redundant_ok or m_dist > 6.5:
            self.state_vector.consecutive_fault_ticks += 1
            if self.state_vector.consecutive_fault_ticks >= 3:
                self.state_vector.regime = ShackletonRimGroundLinkState.INTERLOCK_SCRAM_LATCHED
            else:
                self.state_vector.regime = ShackletonRimGroundLinkState.HIGH_GRADIENT_DAMPING
        elif m_dist > 3.2:
            prev_ft = self.state_vector.consecutive_fault_ticks
            self.state_vector.consecutive_fault_ticks = max(0, prev_ft - 1)
            self.state_vector.regime = ShackletonRimGroundLinkState.HIGH_GRADIENT_DAMPING
        else:
            self.state_vector.consecutive_fault_ticks = 0
            self.state_vector.regime = ShackletonRimGroundLinkState.CLOSED_LOOP_ACTIVE

    def compute_spectral_stability_metrics(self) -> Dict[str, float]:
        if len(self._telemetry_window) < 4:
            return {
                "window_mean": self.reference_setpoint,
                "window_sigma": 0.0,
                "allan_variance_proxy": 0.0,
                "crest_factor": 1.0,
                "lyapunov_exponent_est": -0.15,
            }
        mean_val = statistics.fmean(self._telemetry_window)
        sigma_val = statistics.pstdev(self._telemetry_window)
        diffs = [
            self._telemetry_window[i] - self._telemetry_window[i - 1]
            for i in range(1, len(self._telemetry_window))
        ]
        allan_var = sum(d * d for d in diffs) / max(2.0 * len(diffs), 1.0)
        peak_abs = max(abs(v) for v in self._telemetry_window)
        rms_val = math.sqrt(sum(v * v for v in self._telemetry_window) / len(self._telemetry_window))
        crest = peak_abs / max(rms_val, 1e-9)
        lyap = math.log(max(allan_var / max(self.tolerance_band ** 2, 1e-12), 1e-6)) * 0.05
        return {
            "window_mean": round(mean_val, 7),
            "window_sigma": round(sigma_val, 7),
            "allan_variance_proxy": round(allan_var, 8),
            "crest_factor": round(crest, 6),
            "lyapunov_exponent_est": round(lyap, 6),
        }

    def synthesize_control_actuation_command(self, target_override: float = -1.0) -> Dict[str, Any]:
        setpoint = target_override if target_override > 0.0 else self.reference_setpoint
        est_pos = self.state_vector.state_estimate[0]
        est_vel = self.state_vector.state_estimate[1]
        tracking_error = setpoint - est_pos
        kp_term = 1.35 * self.gain_alpha * tracking_error
        kd_term = -0.28 * self.gain_alpha * est_vel
        integral_proxy = sum(self.state_vector.innovation_history[-16:]) * 0.04
        raw_u = kp_term + kd_term + integral_proxy
        saturation_limit = abs(self.reference_setpoint) * 0.45 + 5.0
        clamped_u = max(-saturation_limit, min(saturation_limit, raw_u))
        digest_payload = f"{self.node_id}:{self.state_vector.epoch_ms}:{clamped_u:.6f}"
        mac = hmac.new(
            SIGNING_ENV_REF.encode("utf-8"),
            digest_payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:24]
        return {
            "node_id": self.node_id,
            "setpoint": round(setpoint, 6),
            "tracking_error": round(tracking_error, 7),
            "actuation_effort": round(clamped_u, 7),
            "saturated": abs(raw_u) > saturation_limit,
            "regime": self.state_vector.regime.value,
            "command_hmac": mac,
        }

    def execute_monte_carlo_stress_envelope(self, horizon_steps: int = 24) -> Dict[str, Any]:
        steps = max(4, min(horizon_steps, 120))
        base_x = self.state_vector.state_estimate[0]
        trajectory: List[Dict[str, float]] = []
        max_excursion = 0.0
        breach_steps = 0
        for step_k in range(1, steps + 1):
            phase = step_k * 0.37 + float(file_idx_seed := 13)
            deterministic_wave = math.sin(phase) * self.tolerance_band * 1.45
            harmonic_ripple = 0.35 * math.cos(phase * 2.2) * self.tolerance_band
            sim_val = base_x + deterministic_wave + harmonic_ripple
            dev = abs(sim_val - self.reference_setpoint)
            max_excursion = max(max_excursion, dev)
            if dev > self.tolerance_band * 2.5:
                breach_steps += 1
            trajectory.append({
                "step": float(step_k),
                "simulated_value": round(sim_val, 6),
                "deviation": round(dev, 6),
            })
        survival_prob = max(0.0, 1.0 - (breach_steps / float(steps)))
        return {
            "node_id": self.node_id,
            "horizon_steps": steps,
            "max_excursion": round(max_excursion, 7),
            "breach_count": breach_steps,
            "survival_probability": round(survival_prob, 6),
            "trajectory_head": trajectory[:6],
        }

class XenonHallEffectThrusterCoupledCrossCouplingEstimatorM12:
    """
    Production solver for XenonHallEffectThruster (CoupledCrossCouplingEstimator).
    Enforces FloquetXAxisCrossingTargeting (coeff=4.2000e-02)
    """

    def __init__(self, node_id: str, dt_sec: float = 0.005, gain_alpha: float = 0.42) -> None:
        self.node_id: str = node_id
        self.dt_sec: float = max(dt_sec, 1e-5)
        self.gain_alpha: float = max(min(gain_alpha, 0.995), 0.005)
        self.reference_setpoint: float = 2650.000000
        self.tolerance_band: float = 0.011000
        self.state_vector = ShackletonRimGroundLinkKalmanStateVector(
            epoch_ms=int(time.time() * 1000),
            state_estimate=[2650.000000, 0.0, 397.500000, 1.0],
            covariance_diag=[0.011000, 0.005500, 0.008800, 0.01],
        )
        self._telemetry_window: List[float] = []
        self._residual_window: List[float] = []
        self._audit_counter: int = 0

    def evaluate_governing_law(self, frame: ShackletonRimGroundLinkFrame) -> Dict[str, float]:
        primary_signal = float(frame.elevation_mask_deg)
        secondary_signal = float(frame.multipath_fade_db)
        coupled_signal = float(frame.specific_impulse_sec)
        norm_p = primary_signal / max(abs(self.reference_setpoint), 1e-9)
        norm_s = secondary_signal / max(abs(self.reference_setpoint * 0.25 + 1.0), 1e-9)
        non_linear_term = math.tanh(norm_p - 1.0) * math.exp(-0.15 * abs(norm_s))
        helmholtz_free_energy = (
            0.5 * (primary_signal - self.reference_setpoint) ** 2
            + 0.18 * coupled_signal * non_linear_term
            + PRIMARY_LAW_COEFF * (secondary_signal ** 2)
        )
        jacobian_determinant = 1.0 + self.gain_alpha * (1.0 - math.tanh(norm_p - 1.0) ** 2)
        damping_ratio = 1.0 / (1.0 + frame.harmonic_distortion_ratio * frame.ambient_stress_factor)
        return {
            "normalized_primary": round(norm_p, 8),
            "normalized_secondary": round(norm_s, 8),
            "non_linear_coupling": round(non_linear_term, 8),
            "helmholtz_energy": round(helmholtz_free_energy, 8),
            "jacobian_determinant": round(jacobian_determinant, 8),
            "effective_damping_ratio": round(damping_ratio, 8),
        }

    def step_extended_kalman_filter(self, frame: ShackletonRimGroundLinkFrame) -> Dict[str, Any]:
        is_valid, errors = frame.validate_physical_bounds()
        if not is_valid:
            self.state_vector.consecutive_fault_ticks += 1
            self.state_vector.regime = ShackletonRimGroundLinkState.DEGRADED_FALLBACK
            return {
                "status": "REJECTED_FRAME",
                "errors": errors,
                "regime": self.state_vector.regime.value,
            }
        x0, x1, x2, x3 = self.state_vector.state_estimate
        p0, p1, p2, p3 = self.state_vector.covariance_diag
        pred_x0 = x0 + self.dt_sec * x1
        pred_x1 = 0.96 * x1 - 0.12 * (x0 - self.reference_setpoint)
        pred_x2 = 0.88 * x2 + 0.12 * frame.specific_impulse_sec
        pred_x3 = max(0.05, min(2.5, x3 * (1.0 - 0.01 * frame.harmonic_distortion_ratio)))
        q_proc = max(self.tolerance_band * 0.05, 1e-7)
        pred_p0 = p0 + self.dt_sec * p1 + q_proc
        pred_p1 = p1 * 0.94 + q_proc
        pred_p2 = p2 * 0.95 + q_proc
        pred_p3 = p3 * 0.98 + q_proc * 0.1
        measurement_z = float(frame.elevation_mask_deg)
        r_noise = max(self.tolerance_band * (1.0 + frame.harmonic_distortion_ratio), 1e-6)
        innovation_y = measurement_z - pred_x0
        innovation_s = pred_p0 + r_noise
        kalman_gain_k0 = pred_p0 / innovation_s
        kalman_gain_k1 = (0.25 * pred_p1) / innovation_s
        upd_x0 = pred_x0 + kalman_gain_k0 * innovation_y
        upd_x1 = pred_x1 + kalman_gain_k1 * innovation_y
        upd_p0 = max((1.0 - kalman_gain_k0) * pred_p0, 1e-12)
        upd_p1 = max((1.0 - 0.25 * kalman_gain_k1) * pred_p1, 1e-12)
        mahalanobis_d2 = (innovation_y ** 2) / max(innovation_s, 1e-12)
        mahalanobis_dist = math.sqrt(max(mahalanobis_d2, 0.0))
        self.state_vector.epoch_ms = frame.timestamp_ms
        self.state_vector.state_estimate = [upd_x0, upd_x1, pred_x2, pred_x3]
        self.state_vector.covariance_diag = [upd_p0, upd_p1, pred_p2, pred_p3]
        self.state_vector.innovation_history.append(round(innovation_y, 8))
        if len(self.state_vector.innovation_history) > 128:
            self.state_vector.innovation_history.pop(0)
        self._telemetry_window.append(measurement_z)
        if len(self._telemetry_window) > 128:
            self._telemetry_window.pop(0)
        self._residual_window.append(mahalanobis_dist)
        if len(self._residual_window) > 128:
            self._residual_window.pop(0)
        self.state_vector.integrated_lyapunov_energy = round(
            0.92 * self.state_vector.integrated_lyapunov_energy + 0.08 * mahalanobis_d2, 8
        )
        self._transition_operational_regime(mahalanobis_dist, frame.redundant_channel_ok)
        self._audit_counter += 1
        return {
            "status": "CONVERGED",
            "node_id": self.node_id,
            "primary_metric": "specific_impulse_sec",
            "secondary_metric": "discharge_anode_amp",
            "posterior_estimate": round(upd_x0, 7),
            "posterior_velocity": round(upd_x1, 7),
            "innovation_residual": round(innovation_y, 7),
            "kalman_gain": round(kalman_gain_k0, 7),
            "mahalanobis_distance": round(mahalanobis_dist, 7),
            "covariance_trace": round(self.state_vector.covariance_trace(), 8),
            "regime": self.state_vector.regime.value,
            "audit_seq": self._audit_counter,
        }

    def _transition_operational_regime(self, m_dist: float, redundant_ok: bool) -> None:
        if not redundant_ok or m_dist > 6.5:
            self.state_vector.consecutive_fault_ticks += 1
            if self.state_vector.consecutive_fault_ticks >= 3:
                self.state_vector.regime = ShackletonRimGroundLinkState.INTERLOCK_SCRAM_LATCHED
            else:
                self.state_vector.regime = ShackletonRimGroundLinkState.HIGH_GRADIENT_DAMPING
        elif m_dist > 3.2:
            prev_ft = self.state_vector.consecutive_fault_ticks
            self.state_vector.consecutive_fault_ticks = max(0, prev_ft - 1)
            self.state_vector.regime = ShackletonRimGroundLinkState.HIGH_GRADIENT_DAMPING
        else:
            self.state_vector.consecutive_fault_ticks = 0
            self.state_vector.regime = ShackletonRimGroundLinkState.CLOSED_LOOP_ACTIVE

    def compute_spectral_stability_metrics(self) -> Dict[str, float]:
        if len(self._telemetry_window) < 4:
            return {
                "window_mean": self.reference_setpoint,
                "window_sigma": 0.0,
                "allan_variance_proxy": 0.0,
                "crest_factor": 1.0,
                "lyapunov_exponent_est": -0.15,
            }
        mean_val = statistics.fmean(self._telemetry_window)
        sigma_val = statistics.pstdev(self._telemetry_window)
        diffs = [
            self._telemetry_window[i] - self._telemetry_window[i - 1]
            for i in range(1, len(self._telemetry_window))
        ]
        allan_var = sum(d * d for d in diffs) / max(2.0 * len(diffs), 1.0)
        peak_abs = max(abs(v) for v in self._telemetry_window)
        rms_val = math.sqrt(sum(v * v for v in self._telemetry_window) / len(self._telemetry_window))
        crest = peak_abs / max(rms_val, 1e-9)
        lyap = math.log(max(allan_var / max(self.tolerance_band ** 2, 1e-12), 1e-6)) * 0.05
        return {
            "window_mean": round(mean_val, 7),
            "window_sigma": round(sigma_val, 7),
            "allan_variance_proxy": round(allan_var, 8),
            "crest_factor": round(crest, 6),
            "lyapunov_exponent_est": round(lyap, 6),
        }

    def synthesize_control_actuation_command(self, target_override: float = -1.0) -> Dict[str, Any]:
        setpoint = target_override if target_override > 0.0 else self.reference_setpoint
        est_pos = self.state_vector.state_estimate[0]
        est_vel = self.state_vector.state_estimate[1]
        tracking_error = setpoint - est_pos
        kp_term = 1.35 * self.gain_alpha * tracking_error
        kd_term = -0.28 * self.gain_alpha * est_vel
        integral_proxy = sum(self.state_vector.innovation_history[-16:]) * 0.04
        raw_u = kp_term + kd_term + integral_proxy
        saturation_limit = abs(self.reference_setpoint) * 0.45 + 5.0
        clamped_u = max(-saturation_limit, min(saturation_limit, raw_u))
        digest_payload = f"{self.node_id}:{self.state_vector.epoch_ms}:{clamped_u:.6f}"
        mac = hmac.new(
            SIGNING_ENV_REF.encode("utf-8"),
            digest_payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:24]
        return {
            "node_id": self.node_id,
            "setpoint": round(setpoint, 6),
            "tracking_error": round(tracking_error, 7),
            "actuation_effort": round(clamped_u, 7),
            "saturated": abs(raw_u) > saturation_limit,
            "regime": self.state_vector.regime.value,
            "command_hmac": mac,
        }

    def execute_monte_carlo_stress_envelope(self, horizon_steps: int = 24) -> Dict[str, Any]:
        steps = max(4, min(horizon_steps, 120))
        base_x = self.state_vector.state_estimate[0]
        trajectory: List[Dict[str, float]] = []
        max_excursion = 0.0
        breach_steps = 0
        for step_k in range(1, steps + 1):
            phase = step_k * 0.37 + float(file_idx_seed := 14)
            deterministic_wave = math.sin(phase) * self.tolerance_band * 1.45
            harmonic_ripple = 0.35 * math.cos(phase * 2.2) * self.tolerance_band
            sim_val = base_x + deterministic_wave + harmonic_ripple
            dev = abs(sim_val - self.reference_setpoint)
            max_excursion = max(max_excursion, dev)
            if dev > self.tolerance_band * 2.5:
                breach_steps += 1
            trajectory.append({
                "step": float(step_k),
                "simulated_value": round(sim_val, 6),
                "deviation": round(dev, 6),
            })
        survival_prob = max(0.0, 1.0 - (breach_steps / float(steps)))
        return {
            "node_id": self.node_id,
            "horizon_steps": steps,
            "max_excursion": round(max_excursion, 7),
            "breach_count": breach_steps,
            "survival_probability": round(survival_prob, 6),
            "trajectory_head": trajectory[:6],
        }

class SpaceDomainTelescopeBoundaryLayerStabilityGuardM12:
    """
    Production solver for SpaceDomainTelescope (BoundaryLayerStabilityGuard).
    Enforces TsiolkovskyLowThrustSEP (coeff=2.6800e+03)
    """

    def __init__(self, node_id: str, dt_sec: float = 0.005, gain_alpha: float = 0.42) -> None:
        self.node_id: str = node_id
        self.dt_sec: float = max(dt_sec, 1e-5)
        self.gain_alpha: float = max(min(gain_alpha, 0.995), 0.005)
        self.reference_setpoint: float = 17.400000
        self.tolerance_band: float = 0.001200
        self.state_vector = ShackletonRimGroundLinkKalmanStateVector(
            epoch_ms=int(time.time() * 1000),
            state_estimate=[17.400000, 0.0, 2.610000, 1.0],
            covariance_diag=[0.001200, 0.000600, 0.000960, 0.01],
        )
        self._telemetry_window: List[float] = []
        self._residual_window: List[float] = []
        self._audit_counter: int = 0

    def evaluate_governing_law(self, frame: ShackletonRimGroundLinkFrame) -> Dict[str, float]:
        primary_signal = float(frame.elevation_mask_deg)
        secondary_signal = float(frame.multipath_fade_db)
        coupled_signal = float(frame.specific_impulse_sec)
        norm_p = primary_signal / max(abs(self.reference_setpoint), 1e-9)
        norm_s = secondary_signal / max(abs(self.reference_setpoint * 0.25 + 1.0), 1e-9)
        non_linear_term = math.tanh(norm_p - 1.0) * math.exp(-0.15 * abs(norm_s))
        helmholtz_free_energy = (
            0.5 * (primary_signal - self.reference_setpoint) ** 2
            + 0.18 * coupled_signal * non_linear_term
            + PRIMARY_LAW_COEFF * (secondary_signal ** 2)
        )
        jacobian_determinant = 1.0 + self.gain_alpha * (1.0 - math.tanh(norm_p - 1.0) ** 2)
        damping_ratio = 1.0 / (1.0 + frame.harmonic_distortion_ratio * frame.ambient_stress_factor)
        return {
            "normalized_primary": round(norm_p, 8),
            "normalized_secondary": round(norm_s, 8),
            "non_linear_coupling": round(non_linear_term, 8),
            "helmholtz_energy": round(helmholtz_free_energy, 8),
            "jacobian_determinant": round(jacobian_determinant, 8),
            "effective_damping_ratio": round(damping_ratio, 8),
        }

    def step_extended_kalman_filter(self, frame: ShackletonRimGroundLinkFrame) -> Dict[str, Any]:
        is_valid, errors = frame.validate_physical_bounds()
        if not is_valid:
            self.state_vector.consecutive_fault_ticks += 1
            self.state_vector.regime = ShackletonRimGroundLinkState.DEGRADED_FALLBACK
            return {
                "status": "REJECTED_FRAME",
                "errors": errors,
                "regime": self.state_vector.regime.value,
            }
        x0, x1, x2, x3 = self.state_vector.state_estimate
        p0, p1, p2, p3 = self.state_vector.covariance_diag
        pred_x0 = x0 + self.dt_sec * x1
        pred_x1 = 0.96 * x1 - 0.12 * (x0 - self.reference_setpoint)
        pred_x2 = 0.88 * x2 + 0.12 * frame.specific_impulse_sec
        pred_x3 = max(0.05, min(2.5, x3 * (1.0 - 0.01 * frame.harmonic_distortion_ratio)))
        q_proc = max(self.tolerance_band * 0.05, 1e-7)
        pred_p0 = p0 + self.dt_sec * p1 + q_proc
        pred_p1 = p1 * 0.94 + q_proc
        pred_p2 = p2 * 0.95 + q_proc
