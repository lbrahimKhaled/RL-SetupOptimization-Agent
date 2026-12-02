"""AC's wing model (Jad's `accar.aero.AcAero`) fitted to OCD's ride-height lift polynomial, with the fit rule R4 (spec §2.4).

Rule R4: cubic (all ten terms of OCD's model), fitted at 200 km/h over a box of ride heights that travels with the static heights:
front [0, h_f + 5 mm], rear [max(0, h_r - 50 mm), h_r + 5 mm]. Reason: at speed the car runs from the static height down to the
floor, and the replica's older box (front 25-65 mm, quadratic) started above where the car drives at 60-90 m/s (+21 % too much
downforce at 90 m/s for the default setup, +72 % at the lowest front height, +85 % with both wings at 30; R4: 30 of 32 checked
points within 3 %).

The wing angles of AcAero are mutable state: `fit` sets the three setup angles (WING_1 = WING_2 front, WING_3 rear; the diffuser,
monkey-seat and the other wings keep their file angles) and restores every angle in `finally`.
"""
import numpy as np

from .sources import ensure_accar, f1modell_dir, f1modell_sha256

COEFF_TERMS = ('c0', 'c1_F', 'c1_R', 'c2_F', 'c2_R', 'c3_F', 'c3_R', 'c4', 'c5', 'c6',
               'a0', 'a1_F', 'a1_R', 'a2_F', 'a2_R', 'a3_F', 'a3_R', 'a4', 'a5', 'a6')
FRONT_WING_KEYS = ('WING_1', 'WING_2')
REAR_WING_KEYS = ('WING_3',)


def ocd_lift_unclamped(coefficients, rh_f, rh_r):
    """(front, rear) lift coefficient x area of OCD's RIDE_HEIGHT model WITHOUT the [0, 5] clamp (accar.aero.ocd_lift clamps)."""
    f, r = rh_f, rh_r
    basis = np.array([1.0, f, f ** 2, f ** 3, r, r ** 2, r ** 3, f * r, f ** 2 * r, f * r ** 2])
    front = float(basis @ np.array([coefficients[t] for t in ('c0', 'c1_F', 'c2_F', 'c3_F', 'c1_R', 'c2_R', 'c3_R', 'c4', 'c5', 'c6')]))
    rear = float(basis @ np.array([coefficients[t] for t in ('a0', 'a1_F', 'a2_F', 'a3_F', 'a1_R', 'a2_R', 'a3_R', 'a4', 'a5', 'a6')]))
    return front, rear


class AeroModel:
    """AC's wing model of the SF70H for one F1MODELL folder (built from its aero.ini and curve files; accar must be reachable)."""

    def __init__(self, folder=None):
        ensure_accar()
        from accar.ac_files import AcCar
        from accar.aero import AcAero, car_geometry
        from accar.aero_curves import find_aero_curves
        from accar.to_ocd import AIR_DENSITY
        self.folder = folder if folder is not None else f1modell_dir()
        self.sha256 = f1modell_sha256(self.folder)
        car = AcCar(str(self.folder))
        curves, _ = find_aero_curves(car)
        self.model = AcAero.from_car(car, curves, car_geometry(car, rho=AIR_DENSITY))
        self._wings = {w.key: w for w in self.model.wings}
        self._cache = {}

    def _set_angles(self, front_deg, rear_deg):
        for k in FRONT_WING_KEYS:
            self._wings[k].angle = float(front_deg)
        for k in REAR_WING_KEYS:
            self._wings[k].angle = float(rear_deg)

    def _saved(self):
        return {k: w.angle for k, w in self._wings.items()}

    def _restore(self, saved):
        for k, a in saved.items():
            self._wings[k].angle = a

    def file_angles(self):
        """{wing key: angle [deg]} as the files give them (state is always restored, so this is the current state)."""
        return self._saved()

    def evaluate(self, v_kmh, rh_f, rh_r, front_deg, rear_deg):
        """AC's own lift/drag at speed `v_kmh` and ride heights [m] for the given wing angles [deg] (dict of AcAero.evaluate)."""
        saved = self._saved()
        try:
            self._set_angles(front_deg, rear_deg)
            return self.model.evaluate(v_kmh, rh_f, rh_r)
        finally:
            self._restore(saved)

    def fit(self, front_deg, rear_deg, h_f, h_r, cfg):
        """R4 fit for wing angles [deg] and static ride heights h_f, h_r [m]: {'coefficients': {c0..a6}, 'c_d', 'errors', 'box', 'order'}. Cached
        in process by (angles, heights, rule); the same inputs give the same coefficients whatever was fitted before."""
        box_f = (0.0, h_f + cfg.aero_front_box_above_m)
        box_r = (max(h_r - cfg.aero_rear_box_below_m, 0.0), h_r + cfg.aero_rear_box_above_m)
        key = (float(front_deg), float(rear_deg), box_f, box_r, cfg.aero_fit_kmh, cfg.aero_fit_order)
        if key not in self._cache:
            saved = self._saved()
            try:
                self._set_angles(front_deg, rear_deg)
                self._cache[key] = self.model.fit_ocd(v_kmh=cfg.aero_fit_kmh, rh_f=box_f, rh_r=box_r, order=cfg.aero_fit_order)
            finally:
                self._restore(saved)
        r = self._cache[key]
        return {'coefficients': dict(r['coefficients']), 'c_d': r['c_d'], 'errors': r['errors'], 'box': r['box'], 'order': r['order']}


_MODELS = {}


def get_model(folder=None):
    """The process-wide AeroModel of an F1MODELL folder (default: `sources.f1modell_dir()`)."""
    folder = folder if folder is not None else f1modell_dir()
    if folder not in _MODELS:
        _MODELS[folder] = AeroModel(folder)
    return _MODELS[folder]
