# -*- coding: utf-8 -*-
"""
cate/models/cmgp.py — CMGP (Alaa e van der Schaar 2017) esteso a più compiti: un compito per braccio, nessun braccio di controllo.

Modello: GP esatto multi-output con kernel  k((x, a), (x', b)) = B[a, b] · exp(-½ Σ_d (x_d − x'_d)² / ℓ_d²)
  - B = L Lᵀ, matrice di coregionalizzazione piena tra i bracci (L triangolare inferiore, diagonale positiva);
  - ℓ_d: una lunghezza per covariata (ARD), sulle covariate standardizzate;
  - rumore gaussiano con varianza propria per braccio; media costante per braccio (la media degli esiti del braccio, sottratta).
Iperparametri per massima verosimiglianza marginale con L-BFGS-B e gradienti analitici; inizializzazione con i vicini più prossimi
come nel codice di Alaa (pacchetto cmgp): varianze e correlazioni tra bracci dalle previsioni a 10 vicini, lunghezze iniziali 10.
L'originale usa due kernel RBF-ARD (coregionalizzazione LMC a rango 2); qui un solo kernel (ICM), come richiesto.

Memoria: due matrici n×n in float64 e nient'altro di quella taglia. Il gradiente rispetto alle lunghezze usa
    Σ_ij M_ij (x_id − x_jd)² = 2 Σ_i x_id² (M1)_i − 2 (xᵀ M x)_d,   M = W ∘ K,  W = ααᵀ − K⁻¹,
quindi una sola moltiplicazione M X per tutte le covariate.
"""

import time

import numpy as np
from scipy.linalg import lapack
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
    def __init__(self, n_tasks: int, max_iter: int = 1000, jitter: float = 1e-8, knn: int = 10, log=print):
        self.n_tasks, self.max_iter, self.jitter, self.knn, self.log = n_tasks, max_iter, jitter, knn, log
        self.tril = np.tril_indices(n_tasks)

    # ---------- parametri ----------

    def _unpack(self, theta: np.ndarray):
        d, k = self.d, self.n_tasks
        ell = np.exp(theta[:d])
        lower = np.zeros((k, k))
        lower[self.tril] = theta[d:d + len(self.tril[0])]
        diag = np.diag_indices(k)
        lower[diag] = np.exp(lower[diag])
        noise = np.exp(theta[-k:])
        return ell, lower, noise

    def _bounds(self):
        diag = self.tril[0] == self.tril[1]
        return [LOG_ELL] * self.d + [LOG_DIAG if g else (None, None) for g in diag] + [LOG_NOISE] * self.n_tasks

    def _init(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Come _initialize_hyperparameters di cmgp: previsioni a 10 vicini di ogni braccio su tutte le righe."""
        k = self.n_tasks
        pred, noise = np.zeros((len(y), k)), np.zeros(k)
        for a in range(k):
            s = self.slices[a]
            nn = KNeighborsRegressor(n_neighbors=min(self.knn, s.stop - s.start)).fit(x[s], y[s])
            pred[:, a] = nn.predict(x)
            noise[a] = max(np.mean((y[s] - pred[s, a]) ** 2), 1e-4)
        sd = np.array([y[self.slices[a]].std() for a in range(k)])
        corr = np.corrcoef(pred, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
        b0 = np.outer(sd, sd) * corr + 1e-4 * np.eye(k)
        lower = np.linalg.cholesky(b0)
        lower[np.diag_indices(k)] = np.log(np.diag(lower))
        return np.concatenate([np.full(self.d, np.log(10.0)), lower[self.tril], np.log(noise)])

    # ---------- verosimiglianza ----------

    def _kernel(self, xs: np.ndarray, b: np.ndarray, out_c: np.ndarray) -> None:
        _rbf(xs, xs, out_c)
        for i, si in enumerate(self.slices):
            for j, sj in enumerate(self.slices):
                out_c[si, sj] *= b[i, j]

    def _factor(self, theta: np.ndarray):
        """Cholesky in place nel buffer A (ordine Fortran); se fallisce, ripete con più jitter."""
        ell, lower, noise = self._unpack(theta)
        xs = self.x / ell
        b = lower @ lower.T
        diag = np.repeat(noise, [s.stop - s.start for s in self.slices])
        idx = np.arange(self.n)
        jitter = self.jitter
        for _ in range(7):
            self._kernel(xs, b, self.A.T)
            self.A.T[idx, idx] += diag + jitter
            chol, info = lapack.dpotrf(self.A, lower=1, overwrite_a=1, clean=0)
            if info == 0:
                if not np.shares_memory(chol, self.A):
                    raise RuntimeError("dpotrf ha copiato la matrice: memoria doppia")
                return ell, b, noise, xs, jitter
            jitter *= 10
        raise np.linalg.LinAlgError("Matrice di covarianza non definita positiva anche con jitter")

    def _objective(self, theta: np.ndarray):
        ell, b, noise, xs, jitter = self._factor(theta)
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
        # gradiente di log p(y) = ½ tr(W dK/dθ)
        k = self.n_tasks
        g_noise = np.array([0.5 * noise[t] * np.trace(w[s, s]) for t, s in enumerate(self.slices)])
        m = _rbf(xs, xs, self.Bm)
        s_blocks = np.zeros((k, k))
        for i, si in enumerate(self.slices):
            for j, sj in enumerate(self.slices):
                s_blocks[i, j] = np.einsum("ij,ij->", w[si, sj], m[si, sj])
                m[si, sj] *= b[i, j]
        m *= w                                                 # M = W ∘ K (senza rumore)
        mx = m @ self.x
        r = m.sum(1)
        g_ell = ((self.x ** 2) * r[:, None]).sum(0) - (self.x * mx).sum(0)
        g_ell = g_ell / ell ** 2
        g_lower = s_blocks @ self._lower_from(theta)
        g_tri = g_lower[self.tril].copy()
        diag = self.tril[0] == self.tril[1]
        g_tri[diag] *= self._lower_from(theta)[self.tril][diag]
        grad = -np.concatenate([g_ell, g_tri, g_noise])
        self.evals += 1
        self.last = {"nll": float(nll), "jitter": jitter}
        if self.evals % 25 == 0:
            self.log(f"  valutazione {self.evals}: -log p(y) {nll:.2f}, {time.perf_counter() - self.t0:.0f} s")
        return float(nll), grad

    def _lower_from(self, theta):
        return self._unpack(theta)[1]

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

    def fit(self, x: np.ndarray, task: np.ndarray, y: np.ndarray, theta0: np.ndarray = None) -> "CMGP":
        self._setup(x, task, y)
        self.evals, self.t0 = 0, time.perf_counter()
        theta0 = self._init(self.x, self.y) if theta0 is None else theta0
        self.res = minimize(self._objective, theta0, jac=True, method="L-BFGS-B", bounds=self._bounds(), options={"maxiter": self.max_iter, "maxfun": int(self.max_iter * 1.5)})
        self.theta = self.res.x
        self._finalize()
        return self

    def _finalize(self) -> None:
        """Pesi della media a posteriori con gli iperparametri trovati; poi le matrici n×n si liberano."""
        ell, b, noise, xs, jitter = self._factor(self.theta)
        alpha, _ = lapack.dpotrs(self.A, self.y, lower=1)
        self.ell, self.B, self.noise, self.final_jitter = ell, b, noise, jitter
        self.xs = xs
        self.weights = alpha[:, None] * b[self.task]          # n × compiti: α_i · B[t_i, k]
        del self.A, self.Bm

    def predict(self, x: np.ndarray, chunk: int = 2000) -> np.ndarray:
        """Media a posteriori di ogni braccio, nella scala degli esiti."""
        out = np.empty((len(x), self.n_tasks))
        buf = np.empty((chunk, self.n))
        for i0 in range(0, len(x), chunk):
            xq = (x[i0:i0 + chunk].astype(np.float64) - self.mean_x) / self.sd_x / self.ell
            k = _rbf(xq, self.xs, buf[:len(xq)])
            out[i0:i0 + len(xq)] = k @ self.weights * self.scale + self.mean_y
        return out

    def state(self) -> dict:
        return {"xs": self.xs, "weights": self.weights, "mean_x": self.mean_x, "sd_x": self.sd_x, "ell": self.ell, "B": self.B, "noise": self.noise,
                "mean_y": self.mean_y, "scale": np.array(self.scale), "theta": self.theta, "task": self.task}

    @classmethod
    def load(cls, path) -> "CMGP":
        z = np.load(path)
        m = cls(len(z["mean_y"]))
        for key in ["xs", "weights", "mean_x", "sd_x", "ell", "B", "noise", "mean_y", "theta", "task"]:
            setattr(m, key, z[key])
        m.scale, m.n = float(z["scale"]), len(z["xs"])
        return m

    def gradient_check(self, x, task, y, n_params: int = 8, h: float = 1e-5, seed: int = 0) -> float:
        """Errore relativo massimo tra gradiente analitico e differenze finite centrali, su alcuni parametri."""
        self._setup(x, task, y)
        self.evals, self.t0 = 0, time.perf_counter()
        rng = np.random.default_rng(seed)
        theta = self._init(self.x, self.y) + rng.normal(0, 0.3, len(self._bounds()))
        _, g = self._objective(theta)
        idx = np.concatenate([rng.choice(self.d, n_params, replace=False), np.arange(self.d, len(theta))])
        worst = 0.0
        for i in idx:
            e = np.zeros_like(theta)
            e[i] = h
            fd = (self._objective(theta + e)[0] - self._objective(theta - e)[0]) / (2 * h)
            worst = max(worst, abs(fd - g[i]) / max(1e-6, abs(fd), abs(g[i])))
        return worst
