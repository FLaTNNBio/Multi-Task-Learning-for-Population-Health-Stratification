# -*- coding: utf-8 -*-
"""
cate/models/cmgp.py — CMGP (Alaa e van der Schaar 2017) esteso a più compiti: un compito per braccio, nessun braccio di controllo.

Modello: GP esatto multi-output con kernel a coregionalizzazione lineare di rango Q
    k((x, a), (x', b)) = Σ_q B_q[a, b] · exp(-½ Σ_d (x_d − x'_d)² / ℓ_qd²)
  - Q = 1: ICM (passo 10a); Q = 2: LMC a rango 2, come l'originale di Alaa (due RBF-ARD);
  - B_q = L_q L_qᵀ, matrici di coregionalizzazione piene tra i bracci (L_q triangolare inferiore, diagonale positiva);
  - ℓ_qd: una lunghezza per covariata e per componente (ARD), sulle covariate standardizzate;
  - rumore gaussiano con varianza propria per braccio; media costante per braccio (la media degli esiti del braccio, sottratta).
Iperparametri per massima verosimiglianza marginale con L-BFGS-B e gradienti analitici; con Q = 1 inizializzazione con i vicini
più prossimi come nel codice di Alaa (pacchetto cmgp), con Q > 1 si parte da una soluzione ICM (lmc_start).

Memoria: due matrici n×n in float64 e nient'altro di quella taglia, per ogni Q (le componenti si ricalcolano una alla volta).
Il gradiente rispetto alle lunghezze usa  Σ_ij M_ij (x_id − x_jd)² = 2 Σ_i x_id² (M1)_i − 2 (xᵀ M x)_d,  M = W ∘ K_q,
W = ααᵀ − K⁻¹: una sola moltiplicazione M X per componente.

Sotto, strumenti a iperparametri fissi in unità grezze (covariate non standardizzate, esiti in chiamate pesate), così gli
iperparametri si trasferiscono da un campione all'altro: GP esatto (ExactFixed) e GP sparso con punti rappresentativi (SparseFixed).
"""

import time
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lapack, solve_triangular
from scipy.optimize import minimize
from sklearn.neighbors import KNeighborsRegressor

LOG_ELL = (np.log(1e-2), np.log(1e4))
LOG_DIAG = (-12.0, 6.0)
LOG_NOISE = (np.log(1e-6), np.log(10.0))
BLOCK = 1000                       # righe per blocco nelle operazioni in place sulle matrici n×n


def _rbf(xa: np.ndarray, xb: np.ndarray, out: np.ndarray) -> np.ndarray:
    """exp(-½‖xa_i − xb_j‖²) scritto in out, senza altre matrici della stessa taglia."""
    np.matmul(xa, xb.T, out=out)
    out *= 2.0
    out -= (xa ** 2).sum(1)[:, None]
    out -= (xb ** 2).sum(1)[None, :]
    np.minimum(out, 0.0, out=out)
    out *= 0.5
    np.exp(out, out=out)
    return out


class CMGP:
    def __init__(self, n_tasks: int, rank: int = 1, max_iter: int = 1000, jitter: float = 1e-8, knn: int = 10, log=print):
        self.n_tasks, self.rank, self.max_iter, self.jitter, self.knn, self.log = n_tasks, rank, max_iter, jitter, knn, log
        self.tril = np.tril_indices(n_tasks)

    # ---------- parametri ----------

    def _unpack(self, theta: np.ndarray):
        d, k, q, nt = self.d, self.n_tasks, self.rank, len(self.tril[0])
        ell = np.exp(theta[:q * d]).reshape(q, d)
        lowers = np.zeros((q, k, k))
        diag = np.diag_indices(k)
        for c in range(q):
            lowers[c][self.tril] = theta[q * d + c * nt: q * d + (c + 1) * nt]
            lowers[c][diag] = np.exp(lowers[c][diag])
        noise = np.exp(theta[-k:])
        return ell, lowers, noise

    def _bounds(self):
        diag = self.tril[0] == self.tril[1]
        return [LOG_ELL] * (self.rank * self.d) + [LOG_DIAG if g else (None, None) for g in diag] * self.rank + [LOG_NOISE] * self.n_tasks

    def _init(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Come _initialize_hyperparameters di cmgp: previsioni a 10 vicini di ogni braccio su tutte le righe (solo Q = 1)."""
        if self.rank != 1:
            raise ValueError("Con rango > 1 serve un punto di partenza (lmc_start)")
        k = self.n_tasks
        pred, noise = np.zeros((len(y), k)), np.zeros(k)
        for a in range(k):
            s = self.slices[a]
            nn = KNeighborsRegressor(n_neighbors=min(self.knn, s.stop - s.start)).fit(x[s], y[s])
            pred[:, a] = nn.predict(x)
            noise[a] = max(np.mean((y[s] - pred[s, a]) ** 2), 1e-4)
        sd = np.array([y[self.slices[a]].std() for a in range(k)])
        corr = np.nan_to_num(np.corrcoef(pred, rowvar=False), nan=0.0)
        np.fill_diagonal(corr, 1.0)
        b0 = np.outer(sd, sd) * corr + 1e-4 * np.eye(k)
        lower = np.linalg.cholesky(b0)
        lower[np.diag_indices(k)] = np.log(np.diag(lower))
        return np.concatenate([np.full(self.d, np.log(10.0)), lower[self.tril], np.log(noise)])

    def lmc_start(self, theta_icm: np.ndarray, share: float = 0.1, ell2: float = 10.0) -> np.ndarray:
        """Partenza per Q = 2 da una soluzione ICM sullo stesso campione: la prima componente è l'ICM con B scalata di (1 − share);
        la seconda è propria di ogni braccio (B diagonale, share della varianza ICM) con lunghezze iniziali ell2, come le
        componenti per compito del codice di Alaa (kappa grande su un braccio, piccolo sugli altri)."""
        d, k, nt = self.d, self.n_tasks, len(self.tril[0])
        ell1, low1, noise = theta_icm[:d], theta_icm[d:d + nt], theta_icm[-k:]
        full = np.zeros((k, k))
        full[self.tril] = low1
        full[np.diag_indices(k)] = np.exp(full[np.diag_indices(k)])
        b = full @ full.T
        first = np.linalg.cholesky((1 - share) * b)
        second = np.linalg.cholesky(np.diag(share * np.diag(b)))
        for m in (first, second):
            m[np.diag_indices(k)] = np.log(np.diag(m))
        return np.concatenate([ell1, np.full(d, np.log(ell2)), first[self.tril], second[self.tril], noise])

    # ---------- verosimiglianza ----------

    def _add_component(self, xs: np.ndarray, b: np.ndarray, out_c: np.ndarray, first: bool) -> None:
        """out_c (+)= B ∘ k(xs, xs) per blocchi di bracci (righe ordinate per braccio)."""
        target = out_c if first else self.Bm
        _rbf(xs, xs, target)
        for i, si in enumerate(self.slices):
            for j, sj in enumerate(self.slices):
                target[si, sj] *= b[i, j]
        if not first:
            for i0 in range(0, self.n, BLOCK):
                out_c[i0:i0 + BLOCK] += target[i0:i0 + BLOCK]

    def _factor(self, theta: np.ndarray):
        """Cholesky in place nel buffer A (ordine Fortran); se fallisce, ripete con più jitter."""
        ell, lowers, noise = self._unpack(theta)
        bs = np.einsum("qij,qkj->qik", lowers, lowers)
        xs = [self.x / ell[c] for c in range(self.rank)]
        diag = np.repeat(noise, [s.stop - s.start for s in self.slices])
        idx = np.arange(self.n)
        jitter = self.jitter
        for _ in range(7):
            for c in range(self.rank):
                self._add_component(xs[c], bs[c], self.A.T, c == 0)
            self.A.T[idx, idx] += diag + jitter
            chol, info = lapack.dpotrf(self.A, lower=1, overwrite_a=1, clean=0)
            if info == 0:
                if not np.shares_memory(chol, self.A):
                    raise RuntimeError("dpotrf ha copiato la matrice: memoria doppia")
                return ell, lowers, bs, noise, xs, jitter
            jitter *= 10
        raise np.linalg.LinAlgError("Matrice di covarianza non definita positiva anche con jitter")

    def _objective(self, theta: np.ndarray):
        ell, lowers, bs, noise, xs, jitter = self._factor(theta)
        a = self.A
        alpha, _ = lapack.dpotrs(a, self.y, lower=1)
        logdet = 2.0 * np.log(np.diag(a)).sum()
        nll = 0.5 * self.y @ alpha + 0.5 * logdet + 0.5 * self.n * np.log(2 * np.pi)
        inv, info = lapack.dpotri(a, lower=1, overwrite_c=1)
        if info != 0 or not np.shares_memory(inv, a):
            raise RuntimeError(f"dpotri non riuscita ({info})")
        # simmetrizza (vale il triangolo inferiore) e costruisce W = ααᵀ − K⁻¹ in place
        n = self.n
        for i0 in range(0, n, BLOCK):
            i1 = min(i0 + BLOCK, n)
            blk = a[i0:i1, i0:i1]
            a[i0:i1, i0:i1] = np.tril(blk) + np.tril(blk, -1).T
            a[i0:i1, i1:] = a[i1:, i0:i1].T
        for i0 in range(0, n, BLOCK):
            i1 = min(i0 + BLOCK, n)
            a[i0:i1] *= -1.0
            a[i0:i1] += np.outer(alpha[i0:i1], alpha)
        w = a.T                                                # vista in ordine C della stessa matrice simmetrica
        # gradiente di log p(y) = ½ tr(W dK/dθ), una componente alla volta nel buffer Bm
        k = self.n_tasks
        g_noise = np.array([0.5 * noise[t] * np.trace(w[s, s]) for t, s in enumerate(self.slices)])
        g_ell, g_tri = [], []
        diag = self.tril[0] == self.tril[1]
        for c in range(self.rank):
            m = _rbf(xs[c], xs[c], self.Bm)
            s_blocks = np.zeros((k, k))
            for i, si in enumerate(self.slices):
                for j, sj in enumerate(self.slices):
                    s_blocks[i, j] = np.einsum("ij,ij->", w[si, sj], m[si, sj])
                    m[si, sj] *= bs[c][i, j]
            m *= w                                             # M = W ∘ (B_c ∘ k_c)
            mx = m @ self.x
            r = m.sum(1)
            g_ell.append((((self.x ** 2) * r[:, None]).sum(0) - (self.x * mx).sum(0)) / ell[c] ** 2)
            g_low = (s_blocks @ lowers[c])[self.tril].copy()
            g_low[diag] *= lowers[c][self.tril][diag]
            g_tri.append(g_low)
        grad = -np.concatenate(g_ell + g_tri + [g_noise])
        self.evals += 1
        self.last = {"nll": float(nll), "jitter": jitter}
        if self.evals % 25 == 0:
            self.log(f"  valutazione {self.evals}: -log p(y) {nll:.2f}, {time.perf_counter() - self.t0:.0f} s")
        return float(nll), grad

    # ---------- addestramento e previsione ----------

    def _setup(self, x: np.ndarray, task: np.ndarray, y: np.ndarray):
        order = np.argsort(task, kind="stable")
        x, task, y = x[order].astype(np.float64), task[order], y[order].astype(np.float64)
        self.mean_x, sd = x.mean(0), x.std(0)
        self.sd_x = np.where(sd > 0, sd, 1.0)
        self.x = (x - self.mean_x) / self.sd_x
        counts = np.bincount(task, minlength=self.n_tasks)
        if (counts == 0).any():
            raise ValueError("Un braccio senza righe di addestramento")
        edges = np.concatenate([[0], np.cumsum(counts)])
        self.slices = [slice(edges[t], edges[t + 1]) for t in range(self.n_tasks)]
        self.task = task
        self.mean_y = np.array([y[s].mean() for s in self.slices])
        resid = y - self.mean_y[task]
        self.scale = float(resid.std()) or 1.0
        self.y = resid / self.scale
        self.n, self.d = self.x.shape
        self.A = np.empty((self.n, self.n), order="F")
        self.Bm = np.empty((self.n, self.n))

    def fit(self, x: np.ndarray, task: np.ndarray, y: np.ndarray, theta0: np.ndarray = None, start_from_icm: np.ndarray = None) -> "CMGP":
        """theta0: punto di partenza già nella parametrizzazione del modello; start_from_icm: theta di un ICM sullo stesso campione
        (stessa standardizzazione), da cui si costruisce la partenza LMC."""
        self._setup(x, task, y)
        self.evals, self.t0 = 0, time.perf_counter()
        if theta0 is None:
            theta0 = self.lmc_start(start_from_icm) if start_from_icm is not None else self._init(self.x, self.y)
        self.theta0 = theta0
        self.res = minimize(self._objective, theta0, jac=True, method="L-BFGS-B", bounds=self._bounds(), options={"maxiter": self.max_iter, "maxfun": int(self.max_iter * 1.5)})
        self.theta = self.res.x
        self._finalize()
        return self

    def _finalize(self) -> None:
        """Pesi della media a posteriori con gli iperparametri trovati; poi le matrici n×n si liberano."""
        ell, lowers, bs, noise, xs, jitter = self._factor(self.theta)
        self.alpha, _ = lapack.dpotrs(self.A, self.y, lower=1)
        self.ell, self.B, self.noise, self.final_jitter = ell, bs, noise, jitter
        del self.A, self.Bm

    def predict(self, x: np.ndarray, chunk: int = 2000) -> np.ndarray:
        """Media a posteriori di ogni braccio, nella scala degli esiti."""
        out = np.empty((len(x), self.n_tasks))
        buf = np.empty((chunk, self.n))
        weights = [self.alpha[:, None] * self.B[c][self.task] for c in range(self.rank)]       # n × compiti: α_i · B_c[t_i, k]
        xs = [self.x / self.ell[c] for c in range(self.rank)]
        for i0 in range(0, len(x), chunk):
            xq = (x[i0:i0 + chunk].astype(np.float64) - self.mean_x) / self.sd_x
            acc = np.zeros((len(xq), self.n_tasks))
            for c in range(self.rank):
                acc += _rbf(xq / self.ell[c], xs[c], buf[:len(xq)]) @ weights[c]
            out[i0:i0 + len(xq)] = acc * self.scale + self.mean_y
        return out

    def state(self) -> dict:
        return {"x": self.x, "alpha": self.alpha, "mean_x": self.mean_x, "sd_x": self.sd_x, "ell": self.ell, "B": self.B, "noise": self.noise,
                "mean_y": self.mean_y, "scale": np.array(self.scale), "theta": self.theta, "theta0": self.theta0, "task": self.task, "rank": np.array(self.rank)}

    def gradient_check(self, x, task, y, n_params: int = 8, h: float = 1e-5, seed: int = 0) -> float:
        """Errore relativo massimo tra gradiente analitico e differenze finite centrali, su alcuni parametri."""
        self._setup(x, task, y)
        self.evals, self.t0 = 0, time.perf_counter()
        rng = np.random.default_rng(seed)
        if self.rank == 1:
            theta = self._init(self.x, self.y)
        else:
            icm = CMGP(self.n_tasks, 1)
            icm._setup(x, task, y)
            theta = self.lmc_start(icm._init(icm.x, icm.y))
        theta = theta + rng.normal(0, 0.3, len(theta))
        _, g = self._objective(theta)
        n_ell = self.rank * self.d
        idx = np.concatenate([rng.choice(n_ell, n_params, replace=False), np.arange(n_ell, len(theta))])
        worst = 0.0
        for i in idx:
            e = np.zeros_like(theta)
            e[i] = h
            fd = (self._objective(theta + e)[0] - self._objective(theta - e)[0]) / (2 * h)
            worst = max(worst, abs(fd - g[i]) / max(1e-6, abs(fd), abs(g[i])))
        return worst


# -------------------- Iperparametri fissi, unità grezze --------------------

@dataclass
class GPParams:
    """Iperparametri in unità grezze: ell (Q × d) sulle covariate non standardizzate, B (Q × k × k) e noise (k) in chiamate pesate²."""
    ell: np.ndarray
    B: np.ndarray
    noise: np.ndarray

    @classmethod
    def from_file(cls, path) -> "GPParams":
        """Da un modello salvato: anche il formato del passo 10a (solo ICM, chiavi xs/weights)."""
        z = np.load(path)
        ell, b = z["ell"], z["B"]
        if ell.ndim == 1:
            ell, b = ell[None], b[None]
        s2 = float(z["scale"]) ** 2
        return cls(ell * z["sd_x"][None], b * s2, z["noise"] * s2)

    @property
    def rank(self) -> int:
        return len(self.ell)

    def kernel(self, x1: np.ndarray, t1: np.ndarray, x2: np.ndarray, t2: np.ndarray, buf: np.ndarray = None) -> np.ndarray:
        """Matrice di covarianza tra (x1, t1) e (x2, t2), senza rumore."""
        out = np.zeros((len(x1), len(x2)))
        tmp = np.empty((len(x1), len(x2))) if buf is None else buf[:len(x1), :len(x2)]
        for c in range(self.rank):
            _rbf(x1 / self.ell[c], x2 / self.ell[c], tmp)
            tmp *= self.B[c][t1][:, t2]
            out += tmp
        return out

    def prior_var(self, t: np.ndarray) -> np.ndarray:
        return self.B[:, t, t].sum(0)

    def summary(self) -> dict:
        corr = [b / np.sqrt(np.outer(np.diag(b), np.diag(b))) for b in self.B]
        return {"rango": self.rank, "rumore": self.noise.tolist(), "B_diag": [np.diag(b).tolist() for b in self.B], "correlazioni_B": [c.round(4).tolist() for c in corr]}


class ExactFixed:
    """GP esatto con iperparametri fissi: media per braccio sottratta, una Cholesky, previsione della media a posteriori."""

    def __init__(self, params: GPParams, x: np.ndarray, t: np.ndarray, y: np.ndarray, jitter: float = 1e-8):
        self.p, self.x, self.t = params, x.astype(np.float64), t
        k = params.B.shape[1]
        self.mean_y = np.array([y[t == a].mean() for a in range(k)])
        r = y - self.mean_y[t]
        kk = params.kernel(self.x, t, self.x, t)
        kk[np.diag_indices_from(kk)] += params.noise[t] + jitter * params.prior_var(t)
        self.chol = cho_factor(kk, lower=True, overwrite_a=True)
        self.alpha = cho_solve(self.chol, r)
        self.nll = float(0.5 * r @ self.alpha + np.log(np.diag(self.chol[0])).sum() + 0.5 * len(r) * np.log(2 * np.pi))

    def predict(self, xq: np.ndarray, chunk: int = 2000) -> np.ndarray:
        k = self.p.B.shape[1]
        out = np.empty((len(xq), k))
        for i0 in range(0, len(xq), chunk):
            xc = xq[i0:i0 + chunk].astype(np.float64)
            for a in range(k):
                out[i0:i0 + len(xc), a] = self.p.kernel(xc, np.full(len(xc), a), self.x, self.t) @ self.alpha + self.mean_y[a]
        return out


class SparseFixed:
    """GP sparso con iperparametri fissi e punti rappresentativi (z_j, braccio a) per ogni posizione z_j e ogni braccio.
    DTC (= media di VFE) e FITC insieme, accumulando sui dati a blocchi: in memoria restano solo matrici m × m.
    Forma stabile: K_mm = L Lᵀ, V = L⁻¹ K_mn, media = K_*m L⁻ᵀ (I + V Λ⁻¹ Vᵀ)⁻¹ V Λ⁻¹ y; FITC: Λ = rumore + diag(K_nn − Q_nn)."""

    def __init__(self, params: GPParams, z: np.ndarray, n_tasks: int, jitter: float = 1e-6, log=print):
        self.p, self.k, self.log = params, n_tasks, log
        self.z = np.repeat(z.astype(np.float64), n_tasks, axis=0)
        self.tz = np.tile(np.arange(n_tasks), len(z))
        self.m = len(self.z)
        kmm = params.kernel(self.z, self.tz, self.z, self.tz)
        kmm[np.diag_indices_from(kmm)] += jitter * params.prior_var(self.tz)
        self.L = np.linalg.cholesky(kmm)
        del kmm

    def fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray, chunk: int = 4000) -> "SparseFixed":
        self.mean_y = np.array([y[t == a].mean() for a in range(self.k)])
        acc = {v: np.zeros((self.m, self.m)) for v in ("dtc", "fitc")}
        rhs = {v: np.zeros(self.m) for v in ("dtc", "fitc")}
        self.fitc_corr = []
        buf = np.empty((self.m, chunk))
        t0 = time.perf_counter()
        for i0 in range(0, len(x), chunk):
            xc, tc = x[i0:i0 + chunk].astype(np.float64), t[i0:i0 + chunk]
            rc = y[i0:i0 + chunk] - self.mean_y[tc]
            kmc = self.p.kernel(self.z, self.tz, xc, tc, buf)
            v = solve_triangular(self.L, kmc, lower=True, overwrite_b=True, check_finite=False)
            corr = np.maximum(self.p.prior_var(tc) - (v ** 2).sum(0), 0.0)
            self.fitc_corr.append(corr)
            for name, lam in (("dtc", self.p.noise[tc]), ("fitc", self.p.noise[tc] + corr)):
                vs = v / np.sqrt(lam)
                acc[name] += vs @ vs.T
                rhs[name] += v @ (rc / lam)
            if (i0 // chunk) % 25 == 0:
                self.log(f"  blocco {i0 // chunk + 1}/{(len(x) + chunk - 1) // chunk}, {time.perf_counter() - t0:.0f} s")
        self.fitc_corr = np.concatenate(self.fitc_corr)
        self.w = {}
        for name in ("dtc", "fitc"):
            s = acc[name]
            s[np.diag_indices_from(s)] += 1.0
            c = cho_solve(cho_factor(s, lower=True, overwrite_a=True), rhs[name])
            self.w[name] = solve_triangular(self.L, c, lower=True, trans="T")       # L⁻ᵀ (I + V Λ⁻¹ Vᵀ)⁻¹ V Λ⁻¹ y
            del s
        del acc
        return self

    def predict(self, xq: np.ndarray, chunk: int = 2000) -> dict:
        out = {name: np.empty((len(xq), self.k)) for name in self.w}
        for i0 in range(0, len(xq), chunk):
            xc = xq[i0:i0 + chunk].astype(np.float64)
            for a in range(self.k):
                ks = self.p.kernel(xc, np.full(len(xc), a), self.z, self.tz)
                for name, w in self.w.items():
                    out[name][i0:i0 + len(xc), a] = ks @ w + self.mean_y[a]
        return out

    @classmethod
    def load(cls, path) -> "SparseFixed":
        """Modello salvato con save, pronto per predict (stessa aritmetica del 10b); senza Cholesky di K_mm, che serve solo a fit."""
        f = np.load(path)
        self = cls.__new__(cls)
        self.p, self.k, self.log = GPParams(f["ell"], f["B"], f["noise"]), f["B"].shape[1], print
        self.z, self.tz, self.mean_y = f["z"], f["tz"], f["mean_y"]
        self.m = len(self.z)
        self.w = {name: f[f"w_{name}"] for name in ("dtc", "fitc") if f"w_{name}" in f}
        return self

    def save(self, path) -> None:
        """Salva solo ciò che serve alla previsione: iperparametri, punti rappresentativi, pesi e medie."""
        np.savez(path, ell=self.p.ell, B=self.p.B, noise=self.p.noise, z=self.z, tz=self.tz, mean_y=self.mean_y,
                 **{f"w_{name}": w for name, w in self.w.items()})


class SparseMean:
    """Media a posteriori di un SparseFixed salvato, per una sola variante (dtc o fitc). Con le stesse posizioni per tutti i bracci,
    la parte RBF di ogni componente si calcola una volta sola per tutte le posizioni; poi si pesa con B[a, braccio del punto]."""

    def __init__(self, path, variant: str = "fitc"):
        f = np.load(path)
        self.p = GPParams(f["ell"], f["B"], f["noise"])
        self.mean_y, self.w = f["mean_y"], f[f"w_{variant}"]
        z, tz = f["z"], f["tz"]
        self.k = self.p.B.shape[1]
        self.pos = z[::self.k]                                            # posizioni distinte: ognuna ripetuta per i k bracci
        if not (np.array_equal(np.repeat(self.pos, self.k, axis=0), z) and np.array_equal(tz, np.tile(np.arange(self.k), len(self.pos)))):
            raise ValueError("Punti rappresentativi non nel formato atteso (posizione × tutti i bracci)")
        wk = self.w.reshape(len(self.pos), self.k)                         # pesi per posizione e braccio del punto
        # per componente c e braccio a: peso della posizione j = Σ_b B_c[a, b] · w[j, b]
        self.weights = [wk @ self.p.B[c].T for c in range(self.p.rank)]   # (posizioni × bracci)
        self.zs = [self.pos / self.p.ell[c] for c in range(self.p.rank)]

    def predict(self, xq: np.ndarray, chunk: int = 4000) -> np.ndarray:
        out = np.empty((len(xq), self.k))
        buf = np.empty((chunk, len(self.pos)))
        for i0 in range(0, len(xq), chunk):
            xc = xq[i0:i0 + chunk].astype(np.float64)
            acc = np.zeros((len(xc), self.k))
            for c in range(self.p.rank):
                acc += _rbf(xc / self.p.ell[c], self.zs[c], buf[:len(xc)]) @ self.weights[c]
            out[i0:i0 + len(xc)] = acc + self.mean_y
        return out
