"""
fwi_project.py
Organizer & plotter hasil FWI (tahap 1: model + log inversi).

Struktur folder yang diharapkan:
    job.toml
    vp_start.npy/.json, vp_true.npy/.json, vp_band{N}.npy/.json
    log_band{N}.csv
"""
from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

try:
    import tomllib                      # Python >= 3.11
except ModuleNotFoundError:             # pragma: no cover
    import tomli as tomllib


# ----------------------------------------------------------------------------
# Config: pembungkus dict yang fleksibel (parameter optimizer dsb. bisa berbeda)
# ----------------------------------------------------------------------------
class Config:
    """Membungkus job.toml. Tidak mengasumsikan kunci tertentu selalu ada."""

    def __init__(self, raw: dict | None = None):
        self.raw = raw or {}

    @classmethod
    def from_file(cls, path: Path) -> "Config":
        with open(path, "rb") as f:
            return cls(tomllib.load(f))

    def get(self, dotted: str, default=None):
        """cfg.get('optimizer.bounds') -> nilai, atau default bila tidak ada."""
        node = self.raw
        for key in dotted.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def section(self, name: str) -> dict:
        s = self.raw.get(name, {})
        return s if isinstance(s, dict) else {}

    @property
    def bands(self) -> list[tuple[float, float, int]]:
        return [tuple(b) for b in self.raw.get("bands", [])]

    def __repr__(self):
        return f"Config(sections={list(self.raw)})"


# ----------------------------------------------------------------------------
# Model: satu array 2D + metadata
# ----------------------------------------------------------------------------
@dataclass
class Model:
    name: str
    data: np.ndarray                    # (nz, nx); baris 0 = dasar (z naik)
    meta: dict = field(default_factory=dict)

    @property
    def h(self) -> float:
        return float(self.meta.get("h_m", np.nan))

    @property
    def shape(self):
        return self.data.shape

    @property
    def x_max(self) -> float:
        return self.origin["x"] + (self.shape[1] - 1) * self.h

    @property
    def z_max(self) -> float:
        return self.origin["z"] + (self.shape[0] - 1) * self.h

    @property
    def origin(self) -> dict:
        axes = self.meta.get("axes", ["z", "x"])
        org = self.meta.get("origin_m", [0.0, 0.0])
        return dict(zip(axes, org))

    def __repr__(self):
        return f"Model({self.name!r}, shape={self.shape}, vp=[{self.data.min():.0f}, {self.data.max():.0f}])"



# ----------------------------------------------------------------------------
# Tabel referensi (silakan diperluas: FWIProject-level, tidak mengubah logika)
# ----------------------------------------------------------------------------
PHASE_COLORS = {"ENV": "#1f77b4", "NormalizedL2": "#d95f02"}
PHASE_FALLBACK = ["#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"]

# Gaya per kolom log. Kolom tak dikenal tetap bisa diplot (gaya default).
METRIC_STYLE = {
    "misfit":        dict(label="Misfit (log)", log=True),
    "model_error":   dict(label="Model error", ref=1.0),
    "corr":          dict(label="Correlation with true model", ref=0.0),
    "sims_per_shot": dict(label="Simulations per shot", by_phase=False, color="#2ca02c",
                          step=True, fmt="o-", zero=True, legend="sims / shot", marker="None"),
    "skip_fraction": dict(label="Skip fraction", by_phase=False, color="#7b3294",
                          fmt="s--", zero=True, ls="--", marker="s", legend="skip fraction"),
}

_META_PATH = Path(__file__).with_name("config_meta.json")
_META = json.loads(_META_PATH.read_text(encoding="utf-8")) if _META_PATH.exists() else {}

MISFIT_UNIT    = _META.get("misfit_unit", {})
MISFIT_MEANING = _META.get("misfit_meaning", {})
CONFIG_UNIT    = _META.get("config_unit", {})
CONFIG_MEANING = _META.get("config_meaning", {})

# ----------------------------------------------------------------------------
# Project
# ----------------------------------------------------------------------------
class FWIProject:
    def __init__(self, path, param: str = "vp"):
        self.path = Path(path)
        if not self.path.is_dir():
            raise FileNotFoundError(f"Folder tidak ditemukan: {self.path}")
        self.param = param
        self._models: dict[str, Model] = {}
        self._log: pd.DataFrame | None = None
        self._config: Config | None = None
        self.files: dict = {}
        self.scan()

    # ------------------------------------------------------------- scan / info
    def scan(self):
        """Mendeteksi file yang ada. Tidak membaca isinya."""
        p, prm = self.path, self.param
        model_files, log_files = {}, {}
        for f in p.glob(f"{prm}_*.npy"):
            m = re.fullmatch(rf"{prm}_(start|true|band(\d+))", f.stem)
            if m:
                model_files[m.group(1)] = f
        for f in p.glob("log_band*.csv"):
            m = re.fullmatch(r"log_band(\d+)", f.stem)
            if m:
                log_files[int(m.group(1))] = f
        self.files = {
            "models": model_files,
            "logs": dict(sorted(log_files.items())),
            "job": (p / "job.toml") if (p / "job.toml").exists() else None,
        }
        return self

    @property
    def band_ids(self) -> list[int]:
        ids = {int(k[4:]) for k in self.files["models"] if k.startswith("band")}
        ids |= set(self.files["logs"])
        return sorted(ids)

    @property
    def config(self) -> Config:
        if self._config is None:
            job = self.files["job"]
            self._config = Config.from_file(job) if job else Config()
        return self._config

    def info(self):
        c = self.config
        print(f"Folder   : {self.path}")
        print(f"Model    : {sorted(self.files['models'])}")
        print(f"Log      : band {list(self.files['logs'])}")
        if c.raw:
            print(f"Grid     : h={c.get('grid.h')} m, nx={c.get('grid.nx')}, nz={c.get('grid.nz')}")
            print(f"Misfit   : {c.get('misfit.type')}")
            opt = c.section("optimizer")
            print("Optimizer: " + ", ".join(f"{k}={v}" for k, v in opt.items()))
            print(f"Water    : {c.get('model.water_depth')} m")
            for i, (f1, f2, n) in enumerate(c.bands, 1):
                print(f"  band{i}: {f1}-{f2} Hz, niter={n}")
        else:
            print("job.toml tidak ditemukan.")
        if self.files["logs"]:
            lg = self.log
            print("\nRingkasan log (baris terakhir tiap band):")
            last = lg.groupby("band").tail(1)[
                ["band", "iter", "phase", "misfit", "model_error", "corr"]
            ]
            print(last.to_string(index=False))
            print("Phase per band:",
                  {b: list(g["phase"].unique()) for b, g in lg.groupby("band")})

    # ------------------------------------------------------------------ models
    def get_model(self, name: str) -> Model:
        """name: 'start', 'true', 'band1', ... (cache setelah dibaca pertama kali)."""
        name = self._norm(name)
        if name not in self._models:
            f = self.files["models"].get(name)
            if f is None:
                raise KeyError(f"Model '{name}' tidak ada. Tersedia: {sorted(self.files['models'])}")
            meta_file = f.with_suffix(".json")
            meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
            data = np.load(f)
            if "h_m" not in meta:
                h = self.config.get("grid.h")
                if h is None:
                    raise ValueError(f"{f.name}: h tidak ditemukan di JSON maupun job.toml")
                meta["h_m"] = float(h)
            self._models[name] = Model(name, data, meta)
        return self._models[name]

    @staticmethod
    def _norm(name) -> str:
        return f"band{name}" if isinstance(name, int) else str(name)

    # --------------------------------------------------------------------- log
    @property
    def log(self) -> pd.DataFrame:
        if self._log is None:
            self._log = self._build_log()
        return self._log

    def get_log(self, band: int | None = None) -> pd.DataFrame:
        return self.log if band is None else self.log[self.log["band"] == band].copy()

    def _build_log(self) -> pd.DataFrame:
        frames, offset = [], 0
        for b, f in self.files["logs"].items():
            df = pd.read_csv(f)
            if "phase" not in df.columns:
                df["phase"] = "all"
            df.insert(0, "band", b)
            df["iter_global"] = df["iter"] + offset
            offset += int(df["iter"].max()) + 1
            frames.append(df)
        if not frames:
            raise FileNotFoundError("Tidak ada log_band*.csv")
        return pd.concat(frames, ignore_index=True)

    # ------------------------------------------- perhitungan ulang metrik model
    def _mask(self, mask, model: Model):
        """None -> semua sel; 'auto' -> sel di bawah water_depth; atau array bool (nz,nx)."""
        if mask is None:
            return np.ones(model.shape, bool)
        if isinstance(mask, str) and mask == "auto":
            wd = self.config.get("model.water_depth")
            if wd is None:
                return np.ones(model.shape, bool)
            z = model.origin["z"] + np.arange(model.shape[0]) * model.h   # z naik
            depth = model.z_max - z
            return np.repeat((depth > wd)[:, None], model.shape[1], axis=1)
        mask = np.asarray(mask, bool)
        if mask.shape != model.shape:
            raise ValueError("Bentuk mask tidak sama dengan model")
        return mask

    def compute_model_error(self, name, mask="auto") -> float:
        """||v - v_true|| / ||v_start - v_true|| pada sel terpilih (manual 15.3)."""
        v, vt, v0 = (self.get_model(n) for n in (name, "true", "start"))
        m = self._mask(mask, v)
        return float(np.linalg.norm((v.data - vt.data)[m]) / np.linalg.norm((v0.data - vt.data)[m]))

    def compute_corr(self, name, mask="auto") -> float:
        """corr(v - v_start, v_true - v_start) pada sel terpilih (manual 15.3)."""
        v, vt, v0 = (self.get_model(n) for n in (name, "true", "start"))
        m = self._mask(mask, v)
        return float(np.corrcoef((v.data - v0.data)[m], (vt.data - v0.data)[m])[0, 1])

    def verify_log(self, mask="auto") -> pd.DataFrame:
        """Bandingkan model_error & corr baris terakhir log dengan hitungan ulang dari .npy."""
        rows = []
        for b in self.band_ids:
            name = f"band{b}"
            if name not in self.files["models"] or b not in self.files["logs"]:
                continue
            last = self.get_log(b).iloc[-1]
            rows.append(dict(
                band=b,
                err_log=last["model_error"], err_calc=self.compute_model_error(name, mask),
                corr_log=last["corr"], corr_calc=self.compute_corr(name, mask)))
        return pd.DataFrame(rows)

    # ---------------------------------------------------------- helper plotting
    _UNIT = {"km": 1e-3, "m": 1.0}

    def _vlim(self, names, vlim):
        """
        None      : otomatis per panel
        'shared'  : min/max gabungan model yang diplot
        'true'    : rentang vp_true
        'start'   : rentang vp_start
        'bounds'  : optimizer.bounds dari job.toml
        (a, b)    : manual
        """
        if vlim is None:
            return None
        if isinstance(vlim, (tuple, list)):
            return tuple(vlim)
        if vlim == "shared":
            arrs = [self.get_model(n).data for n in names]
            return min(a.min() for a in arrs), max(a.max() for a in arrs)
        if vlim in ("true", "start"):
            d = self.get_model(vlim).data
            return d.min(), d.max()
        if vlim == "bounds":
            b = self.config.get("optimizer.bounds")
            if b is None:
                raise ValueError("optimizer.bounds tidak ada di job.toml")
            return tuple(b)
        raise ValueError(f"vlim tidak dikenal: {vlim!r}")

    def _show(self, ax, arr, model: Model, depth, units, **kw):
        s = self._UNIT[units]
        x0 = model.origin["x"]
        z0 = model.origin["z"]
        x1, z1 = model.x_max, model.z_max
        if depth:   # permukaan di atas: balik baris, y = kedalaman
            im = ax.imshow(arr[::-1], origin="upper", aspect="equal",
                           extent=[x0 * s, x1 * s, (z1 - z0) * s, 0], **kw)
        else:       # elevasi z naik
            im = ax.imshow(arr, origin="lower", aspect="equal",
                           extent=[x0 * s, x1 * s, z0 * s, z1 * s], **kw)
        ax.set_xlabel(f"x ({units})")
        ax.set_ylabel(f"{'Kedalaman' if depth else 'z'} ({units})")
        return im

    def _acq(self):
        c = self.config
        sx, rx = c.get("acquisition.source_x"), c.get("acquisition.receiver_x")
        n = c.get("acquisition.nshots")
        if sx is None:
            return None
        sx = np.asarray(sx, float)
        if len(sx) == 2 and n:
            sx = np.linspace(sx[0], sx[1], int(n))
        if rx is not None and len(rx) == 3:
            rx = np.arange(rx[0], rx[1] + rx[2] / 2, rx[2])
        return dict(sx=sx, rx=None if rx is None else np.asarray(rx, float),
                    sz=c.get("acquisition.source_depth", 0.0),
                    rz=c.get("acquisition.receiver_depth", 0.0))

    def _draw_acq(self, ax, model, depth, units, sources=True, receivers=True):
        a = self._acq()
        if a is None:
            return
        s = self._UNIT[units]
        ydep = lambda d: d if depth else model.z_max - d
        if receivers and a["rx"] is not None:
            ax.plot(a["rx"] * s, np.full(len(a["rx"]), ydep(a["rz"])) * s, "v",
                    ms=2, color="white", mec="k", mew=0.3, label="receiver")
        if sources:
            ax.plot(a["sx"] * s, np.full(len(a["sx"]), ydep(a["sz"])) * s, "*",
                    ms=9, color="red", mec="k", mew=0.5, label="source")
        ax.legend(loc="lower right", fontsize=7, framealpha=0.8)

    # -------------------------------------------------------------- plot model
    def plot_model(self, name="true", depth=True, units="km", show_sources=False,
                   show_receivers=False, vlim=None, cmap="turbo", ax=None,
                   title=None, colorbar=True):
        name = self._norm(name)
        m = self.get_model(name)
        if ax is None:
            fig, ax = plt.subplots(figsize=(11, 3.2), layout="constrained")
        else:
            fig = ax.figure
        lim = self._vlim([name], vlim)
        kw = dict(cmap=cmap)
        if lim:
            kw.update(vmin=lim[0], vmax=lim[1])
        im = self._show(ax, m.data, m, depth, units, **kw)
        ax.set_title(title or f"{self.param} - {name}")
        if show_sources or show_receivers:
            self._draw_acq(ax, m, depth, units, show_sources, show_receivers)
        if colorbar:
            fig.colorbar(im, ax=ax, label="Vp (m/s)", pad=0.01, fraction=0.025)
        return fig, ax

    def plot_model_comparison(self, names=None, depth=True, units="km", vlim="shared",
                              show_sources=False, show_receivers=False, cmap="turbo",
                              ncols=1, figsize=None):
        """vlim='shared' -> satu colorbar untuk semua panel; None -> skala per panel."""
        if names is None:
            names = [n for n in ["start", *[f"band{b}" for b in self.band_ids], "true"]
                     if n in self.files["models"]]
        names = [self._norm(n) for n in names]
        nrows = int(np.ceil(len(names) / ncols))
        figsize = figsize or (10 * ncols, 2.6 * nrows + 0.5)
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, layout="constrained",
                                 squeeze=False, sharex=True, sharey=True)
        lim = self._vlim(names, vlim)
        kw = dict(cmap=cmap)
        if lim:
            kw.update(vmin=lim[0], vmax=lim[1])
        for ax, n in zip(axes.flat, names):
            m = self.get_model(n)
            im = self._show(ax, m.data, m, depth, units, **kw)
            ax.set_title(n, fontsize=10, loc="left")
            if show_sources or show_receivers:
                self._draw_acq(ax, m, depth, units, show_sources, show_receivers)
            if lim is None:
                fig.colorbar(im, ax=ax, label="Vp (m/s)", pad=0.01, fraction=0.025)
        for ax in axes.flat[len(names):]:
            ax.set_visible(False)
        if lim is not None:
            fig.colorbar(im, ax=axes, label="Vp (m/s)", pad=0.01, fraction=0.02)
        return fig, axes

    # -------------------------------------------------------- plot model error
    def plot_model_error(self, names=None, mode="abs", depth=True, units="km",
                         vlim=None, cmap="seismic", show_sources=False,
                         show_receivers=False):
        """Selisih terhadap vp_true. mode: 'abs' (m/s) atau 'rel' (%).
        Skala simetris di sekitar nol; vlim=(a) memberi batas simetris manual,
        dan skala dibuat sama antar panel."""
        if names is None:
            names = ["start", *[f"band{b}" for b in self.band_ids
                                if f"band{b}" in self.files["models"]]]
        names = [self._norm(n) for n in names]
        vt = self.get_model("true")
        diffs = {}
        for n in names:
            d = self.get_model(n).data - vt.data
            diffs[n] = 100 * d / vt.data if mode == "rel" else d
        vmax = (abs(vlim) if np.isscalar(vlim) and vlim is not None
                else max(np.abs(d).max() for d in diffs.values()))
        fig, axes = plt.subplots(len(names), 1, figsize=(10, 2.6 * len(names) + 0.5),
                                 layout="constrained", squeeze=False,
                                 sharex=True, sharey=True)
        for ax, n in zip(axes.flat, names):
            im = self._show(ax, diffs[n], vt, depth, units, cmap=cmap, vmin=-vmax, vmax=vmax)
            ax.set_title(f"{n} - true", fontsize=10, loc="left")
            if show_sources or show_receivers:
                self._draw_acq(ax, vt, depth, units, show_sources, show_receivers)
        fig.colorbar(im, ax=axes, pad=0.01, fraction=0.02,
                     label="Error (%)" if mode == "rel" else "Error (m/s)")
        return fig, axes

    # ------------------------------------------------------------- plot update
    def plot_update(self, name, depth=True, units="km", vlim=None, cmap="seismic",
                    show_sources=False, show_receivers=False):
        """(v - v_start) vs (v_true - v_start) dengan skala simetris yang sama.
        Visualisasi langsung dari konsep 'corr' pada manual."""
        name = self._norm(name)
        v, vt, v0 = (self.get_model(n) for n in (name, "true", "start"))
        upd, exp = v.data - v0.data, vt.data - v0.data
        vmax = abs(vlim) if vlim is not None else max(np.abs(upd).max(), np.abs(exp).max())
        fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), layout="constrained",
                                 sharex=True, sharey=True)
        for ax, d, t in zip(axes, (upd, exp), (f"{name} - start (update)",
                                              "true - start (diharapkan)")):
            im = self._show(ax, d, v, depth, units, cmap=cmap, vmin=-vmax, vmax=vmax)
            ax.set_title(t, fontsize=10, loc="left")
            if show_sources or show_receivers:
                self._draw_acq(ax, v, depth, units, show_sources, show_receivers)
        fig.colorbar(im, ax=axes, pad=0.01, fraction=0.02, label="dVp (m/s)")
        return fig, axes

    # ------------------------------------------------------ parameter misfit
    def misfit_params(self, band: int) -> dict:
        """
        Parameter [misfit] efektif untuk satu band. Tidak mengasumsikan kunci tertentu:
        - nilai skalar            -> sama untuk semua band
        - list sepanjang n_band   -> diambil per band
        - sub-tabel [misfit.bandN]-> menimpa nilai band tersebut
        """
        sec = dict(self.config.section("misfit"))
        nb = len(self.config.bands) or len(self.band_ids)
        override = sec.get(f"band{band}")
        out = {}
        for k, v in sec.items():
            if isinstance(v, dict):
                continue
            if isinstance(v, list) and nb > 1 and len(v) == nb:
                v = v[band - 1]
            out[k] = v
        if isinstance(override, dict):
            out.update(override)
        return out

    @staticmethod
    def _cell(key, v, zero_as_off=True):
        if v is None:
            return "–"
        if zero_as_off and key != "type" and (v is False or (isinstance(v, (int, float)) and v == 0)):
            return "off"
        return str(v)

    def misfit_table(self, bands=None, zero_as_off=True) -> pd.DataFrame:
        """DataFrame: parameter | unit | band1.. | meaning (kunci mengikuti isi job.toml)."""
        bands = bands or self.band_ids
        per_band = {b: self.misfit_params(b) for b in bands}
        keys = list(dict.fromkeys(k for p in per_band.values() for k in p))
        rows = []
        for k in keys:
            r = {"parameter": f"misfit.{k}", "unit": MISFIT_UNIT.get(k, "–")}
            for b in bands:
                r[f"band {b}"] = self._cell(k, per_band[b].get(k), zero_as_off)
            r["meaning"] = MISFIT_MEANING.get(k, "")
            rows.append(r)
        return pd.DataFrame(rows)

    # ------------------------------------------------ tabel parameter umum
    def _flat_config(self, band: int) -> dict:
        """job.toml diratakan ke kunci bertitik, nilai efektif untuk satu band.
        [misfit] memakai misfit_params (list per band & sub-tabel bandN diselesaikan);
        'bands' menampilkan spesifikasi band ini saja."""
        out = {}

        def walk(prefix, d):
            for k, v in d.items():
                key = f"{prefix}.{k}"
                walk(key, v) if isinstance(v, dict) else out.__setitem__(key, v)

        for k, v in self.config.raw.items():
            if k == "misfit":
                for kk, vv in self.misfit_params(band).items():
                    out[f"misfit.{kk}"] = vv
            elif k == "bands" and isinstance(v, list):
                if 0 < band <= len(v):
                    f1, f2, n = v[band - 1]
                    out["bands"] = f"{f1:g}–{f2:g} Hz, {n} it"
            elif isinstance(v, dict):
                walk(k, v)
            else:
                out[k] = v
        return out

    @staticmethod
    def _select_keys(params, keys):
        """params: nama section ('misfit'), kunci ('optimizer.memory'), pola ('misfit.switch_*'),
        'all', atau list campuran. Urutan mengikuti urutan params, lalu urutan job.toml."""
        if params in (None, False, ""):
            return []
        pats = [params] if isinstance(params, str) else list(params)
        sel = []
        for pat in pats:
            if pat in ("all", "*"):
                hits = list(keys)
            elif any(c in pat for c in "*?["):
                hits = fnmatch.filter(keys, pat)
            else:                                   # nama section atau kunci persis
                hits = [k for k in keys if k == pat or k.startswith(pat + ".")]
            sel += [k for k in hits if k not in sel]
        return sel

    @staticmethod
    def _fmt_cfg(key, v, zero_as_off=True):
        if v is None:
            return "–"
        is_num = isinstance(v, (int, float)) and not isinstance(v, bool)
        if zero_as_off and key.startswith("misfit.") and key != "misfit.type" and (v is False or (is_num and v == 0)):
            return "off"
        if isinstance(v, float):
            return f"{v:g}"
        return str(v)

    def config_table(self, params="misfit", bands=None, zero_as_off=True,
                     show_meaning=None) -> pd.DataFrame:
        """
        DataFrame parameter | unit | band N... | meaning untuk parameter job.toml terpilih.
        params : 'misfit' | 'optimizer' | ['misfit.*', 'optimizer.type', 'grid.h'] | 'all'
                 (nama section, kunci persis, atau pola fnmatch)
        show_meaning : None (otomatis: tampil bila ada penjelasan) | True | False
        """
        bands = bands or self.band_ids
        flat = {b: self._flat_config(b) for b in bands}
        keys = list(dict.fromkeys(k for f in flat.values() for k in f))
        rows, any_meaning = [], False
        for k in self._select_keys(params, keys):
            short = k[len("misfit."):] if k.startswith("misfit.") else None
            unit = MISFIT_UNIT.get(short) if short else CONFIG_UNIT.get(k)
            meaning = MISFIT_MEANING.get(short, "") if short else CONFIG_MEANING.get(k, "")
            any_meaning |= bool(meaning)
            r = {"parameter": k, "unit": unit or "–"}
            for b in bands:
                r[f"band {b}"] = self._fmt_cfg(k, flat[b].get(k), zero_as_off)
            r["meaning"] = meaning
            rows.append(r)
        df = pd.DataFrame(rows, columns=["parameter", "unit", *[f"band {b}" for b in bands], "meaning"])
        if show_meaning is False or (show_meaning is None and not any_meaning):
            df = df.drop(columns="meaning")
        return df

    def _skip_thresholds(self, band, d):
        """Garis ambang skip_fraction dari parameter misfit (bila ada)."""
        if "skip_fraction" not in d or d.empty:
            return []
        p, s0, out = self.misfit_params(band), d["skip_fraction"].iloc[0], []
        if p.get("switch_rel"):
            out.append((p["switch_rel"] * s0, f"switch_rel: {p['switch_rel'] * s0:.3f}"))
        if p.get("switch_abs"):
            out.append((p["switch_abs"], f"switch_abs: {p['switch_abs']:.3f}"))
        return out

    # ----------------------------------------------------------- helper log
    @staticmethod
    def _segments(d):
        """Pecah log menjadi segmen berurutan (band, phase) yang sama."""
        key = ((d["band"] != d["band"].shift()) | (d["phase"] != d["phase"].shift())).cumsum()
        return [g for _, g in d.groupby(key, sort=False)]

    def _phase_colors(self):
        order = list(dict.fromkeys(self.log["phase"]))
        colors, extra = {}, iter(PHASE_FALLBACK)
        for ph in order:
            colors[ph] = PHASE_COLORS.get(ph) or next(extra)
        return colors

    @staticmethod
    def _norm_misfit(df, how):
        """how: False | True/'phase' (bagi nilai pertama tiap phase) | 'band'."""
        d = df.copy()
        if how in (False, None):
            return d
        keys = ["band"] if how == "band" else ["band", "phase"]
        d["misfit"] = d["misfit"] / d.groupby(keys)["misfit"].transform("first")
        return d

    @staticmethod
    def _pick_metrics(d, metrics):
        return [m for m in metrics if m in d.columns]

    @staticmethod
    def _label(m, normalize):
        st = METRIC_STYLE.get(m, {})
        if m == "misfit" and normalize:
            return "Misfit / " + ("awal band" if normalize == "band" else "awal phase") + " (log)"
        return st.get("label", m)

    def _draw_series(self, ax, d, col, xcol, colors, connect="faint", color=None,
                     by_phase=True, fmt="o-", step=False, markers=False):
        """Gambar satu metrik. Tiap phase digambar terpisah; connect mengatur
        garis penghubung antar phase dalam band yang sama: False | 'faint' | True."""
        kw = dict(ms=4, lw=1.8)
        if step:
            kw["drawstyle"] = "steps-mid"
        if not by_phase:
            ax.plot(d[xcol], d[col], fmt, color=color, **kw)
            return
        prev, mk = None, "os^D"
        for i, g in enumerate(self._segments(d)):
            c = color or colors[g["phase"].iloc[0]]
            f = (mk[i % 4] + "-") if markers else fmt
            ax.plot(g[xcol], g[col], f, color=c, **kw)
            if prev is not None and connect and prev["band"].iloc[-1] == g["band"].iloc[0]:
                ax.plot([prev[xcol].iloc[-1], g[xcol].iloc[0]],
                        [prev[col].iloc[-1], g[col].iloc[0]],
                        color="0.7" if connect == "faint" else c, lw=1, zorder=0)
            prev = g

    def _shade(self, ax, d, xcol, colors, alpha=0.07):
        for g in self._segments(d):
            ax.axvspan(g[xcol].min() - 0.5, g[xcol].max() + 0.5,
                       color=colors[g["phase"].iloc[0]], alpha=alpha, lw=0)

    @staticmethod
    def _annotate_last(ax, d, col, xcol):
        x, y = d[xcol].iloc[-1], d[col].iloc[-1]
        if col == "model_error":
            txt = f"{y:.3f}\n({(y - 1) * 100:+.1f}%)".replace("-", "−")
        elif col in ("sims_per_shot",):
            txt = f"{y:.0f}"
        else:
            txt = f"{y:.3g}" if col == "misfit" else f"{y:.3f}"
        ax.annotate(txt, (x, y), xytext=(0, 7), textcoords="offset points",
                    ha="right", fontsize=8, weight="bold")

    # ---------------------------------------------------------------- plot_misfit
    def plot_misfit(self, band=None, xaxis="global", normalize=False, connect="faint", ax=None):
        """
        normalize : False | True/'phase' | 'band'
        connect   : False (terputus), 'faint' (garis abu-abu tipis), True (menyambung)
        xaxis     : 'global' (iterasi menyambung, shading phase) atau 'local' (band ditumpuk)
        """
        df = self._norm_misfit(self.get_log(band), normalize)
        colors = self._phase_colors()
        if ax is None:
            fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        else:
            fig = ax.figure
        if xaxis == "global" and band is None or band is not None:
            xcol = "iter_global" if band is None else "iter"
            self._shade(ax, df, xcol, colors)
            self._draw_series(ax, df, "misfit", xcol, colors, connect)
            handles = [Patch(color=c, label=ph) for ph, c in colors.items() if ph in set(df["phase"])]
            ax.legend(handles=handles, title="phase", fontsize=8)
            if band is None:
                self._mark_bands(ax, df)
        else:
            for b, g in df.groupby("band"):
                self._draw_series(ax, g, "misfit", "iter", colors, connect,
                                  color=f"C{b - 1}", markers=True)
            ax.legend(handles=[Line2D([], [], color=f"C{b - 1}", marker="o", label=f"band{b}")
                               for b in sorted(df["band"].unique())], fontsize=8)
            xcol = "iter"
        ax.set_yscale("log")
        ax.set_xlabel("Iterasi (global)" if xcol == "iter_global" else "Iterasi (lokal)")
        ax.set_ylabel(self._label("misfit", normalize))
        ax.grid(True, which="both", alpha=0.3)
        return fig, ax

    @staticmethod
    def _mark_bands(ax, df):
        first = df["band"].iloc[0]
        for b, g in df.groupby("band", sort=False):
            if b != first:
                ax.axvline(g["iter_global"].iloc[0] - 0.5, color="k", ls="--", lw=1)
            ax.text(g["iter_global"].iloc[0], 1.01, f"band{b}",
                    transform=ax.get_xaxis_transform(), fontsize=8, va="bottom")

    # ----------------------------------------------------------- plot_log_metrics
    def plot_log_metrics(self, band=None, metrics=None, normalize=True, connect="faint"):
        """
        Panel bertumpuk (iterasi global). Kolom yang tidak ada di log dilewati otomatis.
        normalize : False | True/'phase' | 'band'   (hanya memengaruhi misfit)
        connect   : False | 'faint' | True          (penghubung antar phase)
        Area merah = iterasi dengan corr < 0 atau model_error > 1.
        """
        df = self._norm_misfit(self.get_log(band), normalize)
        metrics = self._pick_metrics(df, metrics or ("misfit", "model_error", "corr", "skip_fraction"))
        xcol = "iter_global" if band is None else "iter"
        colors = self._phase_colors()
        fig, axes = plt.subplots(len(metrics), 1, figsize=(9, 2.3 * len(metrics) + 0.8),
                                 sharex=True, layout="constrained", squeeze=False)
        bad = df[(df.get("corr", 0) < 0) | (df.get("model_error", 0) > 1)]
        for ax, m in zip(axes[:, 0], metrics):
            st = METRIC_STYLE.get(m, {})
            self._shade(ax, df, xcol, colors)
            self._draw_series(ax, df, m, xcol, colors, connect,
                              by_phase=st.get("by_phase", True), color=st.get("color"),
                              fmt=st.get("fmt", "o-"), step=st.get("step", False))
            if st.get("log"):
                ax.set_yscale("log")
            if st.get("ref") is not None:
                ax.axhline(st["ref"], color="k", lw=0.8, ls="--")
            if m in ("corr", "model_error"):
                for x in bad[xcol]:
                    ax.axvspan(x - 0.5, x + 0.5, color="red", alpha=0.15, lw=0)
            ax.set_ylabel(self._label(m, normalize))
            ax.grid(True, alpha=0.3)
            if band is None:
                for b, g in df.groupby("band", sort=False):
                    if b != df["band"].iloc[0]:
                        ax.axvline(g["iter_global"].iloc[0] - 0.5, color="k", ls="--", lw=0.8)
        if band is None:
            self._mark_bands(axes[0, 0], df)
        axes[-1, 0].set_xlabel("Iterasi (global)" if band is None else "Iterasi (lokal)")
        return fig, axes[:, 0]

    # ----------------------------------------------------------- plot_band_summary
    def plot_band_summary(self, bands=None, metrics=None, normalize=False, connect="faint",
                          show_table=True, table_params="misfit", show_thresholds=True,
                          annotate=True, zero_as_off=True, figsize=None,
                          title="FWI performance by frequency band"):
        """
        Satu kolom per band, satu baris per metrik (gaya figure 'FWI performance by
        frequency band'). Shading dan warna menandai phase; garis 'switch' menandai
        pergantian phase; tabel parameter dibaca dari job.toml.
        table_params : parameter yang ditampilkan di tabel atas: 'misfit' (default),
            'optimizer', ['misfit.*', 'optimizer.type', 'grid.h'], 'all', atau None
            (lihat config_table). show_table=False menyembunyikan tabel.
        Metrik yang tidak ada di log dilewati; metrik lain bisa ditambahkan lewat
        `metrics=[...]` dan METRIC_STYLE.
        """
        bands = bands or self.band_ids
        df = self._norm_misfit(self.log, normalize)
        metrics = self._pick_metrics(
            df, metrics or ("misfit", "model_error", "corr", "sims_per_shot", "skip_fraction"))
        colors = self._phase_colors()
        nb, nm = len(bands), len(metrics)
        table = self.config_table(table_params, bands, zero_as_off) if (show_table and self.config.raw) else None
        if table is not None and table.empty:
            table = None
        t_in = 0.27 * (len(table) + 1) + 0.5 if table is not None else 0.0
        h_in = 2.3
        figsize = figsize or (5.4 * nb, t_in + h_in * nm + 1.0)
        fig = plt.figure(figsize=figsize, layout="constrained")
        gs = fig.add_gridspec(nm + 1, nb, height_ratios=[max(t_in, 0.01)] + [h_in] * nm)
        fig.suptitle(title, fontsize=14, weight="bold")

        if table is not None:
            axt = fig.add_subplot(gs[0, :])
            axt.axis("off")
            only_misfit = all(p.startswith("misfit.") for p in table["parameter"])
            axt.set_title("Misfit parameters" if only_misfit else "Config parameters",
                          loc="left", fontsize=11, fontweight="bold")
            # widths = np.array([0.16, 0.14] + [0.075] * nb + ([0.45] if "meaning" in table.columns else []))
            widths = np.array([0.22, 0.08] + [0.10] * nb + ([0.40] if "meaning" in table.columns else []))
            tb = axt.table(cellText=table.values, colLabels=list(table.columns),
                           colWidths=list(widths / widths.sum()), cellLoc="left",
                           loc="upper left", bbox=[0, 0, 1, 1])
            tb.auto_set_font_size(False)
            tb.set_fontsize(9)
            for (r, c), cell in tb.get_celld().items():
                cell.set_edgecolor("0.8")
                if r == 0:
                    cell.set_facecolor("#e8e8e8")
                    cell.set_text_props(color="k", fontweight="bold")
                else:
                    if r % 2 == 0:
                        cell.set_facecolor("#f7f7f7")
                    if c == 0:
                        cell.set_text_props(family="monospace")
                    elif 2 <= c < 2 + nb:
                        cell.set_text_props(fontweight="bold")
                    elif c == 1:
                        cell.set_text_props(style="italic", color="0.35")

        cfg_bands = self.config.bands
        used_thr = False
        for j, b in enumerate(bands):
            d = df[df["band"] == b].reset_index(drop=True)
            for i, m in enumerate(metrics):
                ax = fig.add_subplot(gs[i + 1, j])
                st = METRIC_STYLE.get(m, {})
                self._shade(ax, d, "iter", colors)
                self._draw_series(ax, d, m, "iter", colors, connect,
                                  by_phase=st.get("by_phase", True), color=st.get("color"),
                                  fmt=st.get("fmt", "o-"), step=st.get("step", False))
                if st.get("log"):
                    ax.set_yscale("log")
                if st.get("zero"):
                    ax.set_ylim(bottom=0)
                if i == 0:
                    if 0 < b <= len(cfg_bands):
                        f1, f2, n = cfg_bands[b - 1]
                        ax.set_title(f"Band {b}: {f1:g}–{f2:g} Hz\n(max iter {n})",
                                     fontsize=11, weight="bold")
                    else:
                        ax.set_title(f"Band {b}", fontsize=11, weight="bold")
                if m == "misfit":
                    for g in self._segments(d)[1:]:
                        x0 = g["iter"].iloc[0] - 0.5
                        ax.axvline(x0, color="k", ls="--", lw=1)
                        ax.text(x0 + 0.1, 0.97, "switch", rotation=90, fontsize=7, va="top",
                                transform=ax.get_xaxis_transform())
                if m == "skip_fraction" and show_thresholds:
                    for thr, lab in self._skip_thresholds(b, d):
                        used_thr = True
                        ax.axhline(thr, color=PHASE_COLORS["NormalizedL2"], ls=":", lw=1.5)
                        ax.text(0.03, thr, lab, transform=ax.get_yaxis_transform(),
                                va="top", fontsize=7, color=PHASE_COLORS["NormalizedL2"])
                if annotate:
                    self._annotate_last(ax, d, m, "iter")
                if j == 0:
                    ax.set_ylabel(self._label(m, normalize))
                if i == nm - 1:
                    ax.set_xlabel("iteration")
                ax.grid(True, alpha=0.3)

        handles = [Patch(color=c, label=f"{ph} phase") for ph, c in colors.items()
                   if ph in set(df["phase"])]
        for m in metrics:
            st = METRIC_STYLE.get(m, {})
            if not st.get("by_phase", True):
                handles.append(Line2D([], [], color=st["color"], ls=st.get("ls", "-"),
                                      marker=st.get("marker", "o"), label=st.get("legend", m)))
        if used_thr:
            handles.append(Line2D([], [], color=PHASE_COLORS["NormalizedL2"], ls=":", label="switch threshold"))
        try:
            fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
        except ValueError:
            fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
        return fig
