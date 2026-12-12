"""Tools for the study (preregistration.yaml, section 'tools'). All implement glassbox.tools.base.Tool, so the verifier
treats them as black boxes: it edits the raw 24 h window and the tool re-derives its own inputs.

* XGBModeTool  - XGBoost on window features in one of three feature modes:
                 full      last, hours-since, min, max, mean, count per variable (missing values visible as NaN)
                 nomeas    last, min, max, mean only, every missing value imputed with the variable's reference value,
                           so measurement status is invisible
                 measonly  hours-since and count only (control for the diagnosticity check)
* LRTool       - L2 logistic regression on standardised window features + missing indicators; explanation = coef x z
* GRUTool      - one-layer GRU on the hourly window (values, measured mask) + context; explanation = integrated gradients
"""
from __future__ import annotations

import os

import numpy as np
import xgboost as xgb

from ..schema import CANON_VARS, N_VARS, SPEC, STATIC_VARS
from ..tools.base import N_EVIDENCE, Tool
from ..tools.features import STATS, window_features
from ..windows import CaseBatch

REF_ALL = np.array([SPEC[v].reference for v in CANON_VARS], dtype=np.float32)
N_STATS = len(STATS)
MODE_STATS = {"full": STATS, "nomeas": ("last", "min", "max", "mean"), "measonly": ("hrs_since", "n_obs")}
N_STATIC = len(STATIC_VARS)


def mode_columns(mode: str) -> np.ndarray:
    """Column indices of the full window-feature matrix (variable-major, then context) kept by a feature mode."""
    keep = [STATS.index(s) for s in MODE_STATS[mode]]
    cols = [j * N_STATS + s for j in range(N_VARS) for s in keep]
    return np.array(cols + list(range(N_VARS * N_STATS, N_VARS * N_STATS + N_STATIC)), dtype=np.int64)


def transform(F_full: np.ndarray, mode: str) -> np.ndarray:
    """Full feature matrix (with context columns) -> the mode's matrix. ``nomeas`` imputes missing values with REF."""
    F = F_full[:, mode_columns(mode)].copy()
    if mode == "nomeas":
        n_keep = len(MODE_STATS[mode])
        ref = np.repeat(REF_ALL, n_keep)
        block = F[:, :N_VARS * n_keep]
        nan = np.isnan(block)
        block[nan] = np.broadcast_to(ref, block.shape)[nan]
        F[:, :N_VARS * n_keep] = block
    return F


def mode_names(mode: str) -> list[str]:
    return [f"{v}__{s}" for v in CANON_VARS for s in MODE_STATS[mode]] + list(STATIC_VARS)


def mode_evidence_map(mode: str, extra_per_var: int = 0) -> np.ndarray:
    """(n_features, N_EVIDENCE) 0/1 matrix summing a mode's features back to their evidence item."""
    k = len(MODE_STATS[mode]) + extra_per_var
    M = np.zeros((N_VARS * k + N_STATIC, N_EVIDENCE), dtype=np.float32)
    for j in range(N_VARS):
        M[j * k:(j + 1) * k, j] = 1.0
    for s in range(N_STATIC):
        M[N_VARS * k + s, N_VARS + s] = 1.0
    return M


def full_features(batch: CaseBatch) -> np.ndarray:
    return np.concatenate([window_features(batch.X), batch.S], axis=1)


class XGBModeTool(Tool):
    def __init__(self, booster: xgb.Booster, mode: str, threshold: float = 0.05, name: str | None = None):
        self.booster, self.mode, self.threshold = booster, mode, threshold
        self.name = name or f"xgb_{mode}"
        self._M = mode_evidence_map(mode)
        self._names = mode_names(mode)

    def _dm(self, batch: CaseBatch) -> xgb.DMatrix:
        return xgb.DMatrix(transform(full_features(batch), self.mode), feature_names=self._names)

    def predict(self, batch: CaseBatch) -> np.ndarray:
        if len(batch) == 0:
            return np.zeros(0, dtype=np.float32)
        return self.booster.predict(self._dm(batch)).astype(np.float32)

    def predict_features(self, F_full: np.ndarray) -> np.ndarray:
        return self.booster.predict(xgb.DMatrix(transform(F_full, self.mode), feature_names=self._names)).astype(np.float32)

    def attribution(self, batch: CaseBatch) -> np.ndarray:
        contrib = self.booster.predict(self._dm(batch), pred_contribs=True)[:, :-1]
        return (contrib @ self._M).astype(np.float32)


def train_xgb_mode(F_tr, y_tr, F_va, y_va, mode: str, tcfg, seed: int, weight=None) -> xgb.Booster:
    """Frozen hyperparameters (configs/frozen.yaml 'tool'), identical to tools.xgb_tool.train_booster."""
    names = mode_names(mode)
    dtr = xgb.DMatrix(transform(F_tr, mode), label=y_tr, weight=weight, feature_names=names)
    dva = xgb.DMatrix(transform(F_va, mode), label=y_va, feature_names=names)
    params = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", device=tcfg.device,
                  max_depth=tcfg.max_depth, eta=tcfg.learning_rate, subsample=0.8, colsample_bytree=0.6,
                  min_child_weight=5, reg_lambda=1.0, seed=seed, nthread=os.cpu_count() or 4)
    return xgb.train(params, dtr, num_boost_round=tcfg.n_estimators, evals=[(dva, "val")],
                     early_stopping_rounds=30, verbose_eval=False)


# ----------------------------------------------------------------------------------------- logistic regression
class LRTool(Tool):
    """Features: full window features; value stats imputed with training medians, hours-since with the window length,
    plus one missing indicator per variable; standardised. Explanation = coefficient x standardised value (log-odds)."""

    def __init__(self, coef, intercept, med, mu, sd, L: int, threshold: float = 0.05, name: str = "lr_coef"):
        self.coef, self.intercept, self.med, self.mu, self.sd, self.L = coef, intercept, med, mu, sd, L
        self.threshold, self.name = threshold, name
        self._M = _lr_evidence_map()

    @staticmethod
    def design(F_full: np.ndarray, med: np.ndarray, L: int) -> np.ndarray:
        n_full = N_VARS * N_STATS
        V = F_full[:, :n_full].reshape(-1, N_VARS, N_STATS).copy()
        miss = (V[:, :, STATS.index("n_obs")] == 0).astype(np.float32)
        hrs = V[:, :, STATS.index("hrs_since")]
        hrs[np.isnan(hrs)] = L
        V[:, :, STATS.index("hrs_since")] = hrs
        Vm = V.reshape(len(F_full), -1)
        nan = np.isnan(Vm)
        Vm[nan] = np.broadcast_to(med[:n_full], Vm.shape)[nan]
        per_var = np.concatenate([Vm.reshape(-1, N_VARS, N_STATS), miss[:, :, None]], axis=2).reshape(len(F_full), -1)
        ctx = F_full[:, n_full:].copy()
        ctx[np.isnan(ctx)] = np.broadcast_to(med[n_full:], ctx.shape)[np.isnan(ctx)]
        return np.concatenate([per_var, ctx], axis=1).astype(np.float64)

    def _z(self, batch: CaseBatch) -> np.ndarray:
        return (self.design(full_features(batch), self.med, self.L) - self.mu) / self.sd

    def predict_features(self, F_full: np.ndarray) -> np.ndarray:
        z = (self.design(F_full, self.med, self.L) - self.mu) / self.sd
        return (1 / (1 + np.exp(-(z @ self.coef + self.intercept)))).astype(np.float32)

    def predict(self, batch: CaseBatch) -> np.ndarray:
        if len(batch) == 0:
            return np.zeros(0, dtype=np.float32)
        z = self._z(batch)
        return (1 / (1 + np.exp(-(z @ self.coef + self.intercept)))).astype(np.float32)

    def attribution(self, batch: CaseBatch) -> np.ndarray:
        return ((self._z(batch) * self.coef) @ self._M).astype(np.float32)


def _lr_evidence_map() -> np.ndarray:
    k = N_STATS + 1
    M = np.zeros((N_VARS * k + N_STATIC, N_EVIDENCE), dtype=np.float32)
    for j in range(N_VARS):
        M[j * k:(j + 1) * k, j] = 1.0
    for s in range(N_STATIC):
        M[N_VARS * k + s, N_VARS + s] = 1.0
    return M


def train_lr(F_tr, y_tr, L: int, seed: int, weight=None) -> dict:
    from sklearn.linear_model import LogisticRegression

    n_full = N_VARS * N_STATS
    med = np.nanmedian(F_tr, axis=0)
    hs = [j * N_STATS + STATS.index("hrs_since") for j in range(N_VARS)]
    med[hs] = L
    med = np.where(np.isfinite(med), med, 0.0)
    D = LRTool.design(F_tr, med, L)
    mu, sd = D.mean(0), D.std(0)
    sd[sd == 0] = 1.0
    m = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    m.fit((D - mu) / sd, y_tr, sample_weight=weight)
    return dict(coef=m.coef_[0], intercept=float(m.intercept_[0]), med=med, mu=mu, sd=sd, L=L)


# ---------------------------------------------------------------------------------------------------- GRU
class GRUTool(Tool):
    def __init__(self, net, mu, sd, s_mu, s_sd, threshold: float = 0.05, name: str = "gru_ig", ig_steps: int = 32):
        self.net, self.mu, self.sd, self.s_mu, self.s_sd = net, mu, sd, s_mu, s_sd
        self.threshold, self.name, self.ig_steps = threshold, name, ig_steps

    def _inputs(self, X: np.ndarray, S: np.ndarray):
        import torch

        m = (~np.isnan(X)).astype(np.float32)
        v = np.where(m > 0, (X - self.mu) / self.sd, 0.0).astype(np.float32)
        s = np.nan_to_num((S - self.s_mu) / self.s_sd).astype(np.float32)
        return torch.from_numpy(v), torch.from_numpy(m), torch.from_numpy(s)

    def predict(self, batch: CaseBatch) -> np.ndarray:
        import torch

        if len(batch) == 0:
            return np.zeros(0, dtype=np.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(batch), 8192):
                v, m, s = self._inputs(batch.X[i:i + 8192], batch.S[i:i + 8192])
                out.append(torch.sigmoid(self.net(v, m, s)).numpy())
        return np.concatenate(out).astype(np.float32)

    def attribution(self, batch: CaseBatch) -> np.ndarray:
        """Integrated gradients of the logit; baseline = training mean (0 after standardising) and mask 0."""
        import torch

        res = np.zeros((len(batch), N_EVIDENCE), dtype=np.float32)
        alphas = (np.arange(self.ig_steps) + 0.5) / self.ig_steps
        for i in range(0, len(batch), 512):
            v, m, s = self._inputs(batch.X[i:i + 512], batch.S[i:i + 512])
            gv, gm, gs = torch.zeros_like(v), torch.zeros_like(m), torch.zeros_like(s)
            for a in alphas:
                vi, mi, si = (a * v).requires_grad_(True), (a * m).requires_grad_(True), (a * s).requires_grad_(True)
                self.net(vi, mi, si).sum().backward()
                gv += vi.grad
                gm += mi.grad
                gs += si.grad
            igv = (v * gv / self.ig_steps).sum(1).numpy()
            igm = (m * gm / self.ig_steps).sum(1).numpy()
            igs = (s * gs / self.ig_steps).numpy()
            res[i:i + 512, :N_VARS] = igv + igm
            res[i:i + 512, N_VARS:] = igs
        return res


def _gru_net(hidden: int = 32):
    import torch

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(2 * N_VARS, hidden, batch_first=True)
            self.out = torch.nn.Linear(hidden + N_STATIC, 1)

        def forward(self, v, m, s):
            h, _ = self.gru(torch.cat([v, m], dim=2))
            return self.out(torch.cat([h[:, -1], s], dim=1)).squeeze(1)

    return Net()


def train_gru(X_tr, S_tr, y_tr, X_va, S_va, y_va, seed: int, weight=None, epochs: int = 6, batch: int = 1024):
    """Adam (lr 1e-3), BCE, early stopping on validation loss (patience 1). Returns (net, mu, sd, s_mu, s_sd, best_epoch)."""
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(os.cpu_count() or 4)
    rng = np.random.default_rng(seed)
    mu = np.nanmean(X_tr.reshape(-1, N_VARS), axis=0)
    sd = np.nanstd(X_tr.reshape(-1, N_VARS), axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    s_mu, s_sd = np.nanmean(S_tr, axis=0), np.nanstd(S_tr, axis=0)
    s_sd[~np.isfinite(s_sd) | (s_sd == 0)] = 1.0
    net = _gru_net()
    tool = GRUTool(net, mu, sd, s_mu, s_sd)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
    w_all = np.ones(len(y_tr), dtype=np.float32) if weight is None else weight.astype(np.float32)
    best, best_state, best_ep, bad = np.inf, None, 0, 0
    for ep in range(epochs):
        net.train()
        order = rng.permutation(len(y_tr))
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            v, m, s = tool._inputs(X_tr[idx], S_tr[idx])
            y = torch.from_numpy(y_tr[idx].astype(np.float32))
            w = torch.from_numpy(w_all[idx])
            loss = (lossf(net(v, m, s), y) * w).sum() / w.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl, n = 0.0, 0
            for i in range(0, len(y_va), 8192):
                v, m, s = tool._inputs(X_va[i:i + 8192], S_va[i:i + 8192])
                y = torch.from_numpy(y_va[i:i + 8192].astype(np.float32))
                vl += float(lossf(net(v, m, s), y).sum())
                n += len(y)
        vl /= max(n, 1)
        if vl < best - 1e-5:
            best, best_ep, bad = vl, ep, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad > 1:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, mu, sd, s_mu, s_sd, best_ep
