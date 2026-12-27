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
import math
import re
import textwrap
from functools import lru_cache
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator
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
PHASE_FALLBACK = ["#e377c2", "#8c564b", "#7f7f7f", "#bcbd22", "#17becf", "#000000"]

# ----------------------------------------------------------------------------
# Style bersama (mengikuti comparison.py) + layout ADAPTIF (ukuran dihitung dari isi)
# ----------------------------------------------------------------------------
SIMS_C, SKIP_C = "#2ca02c", "#7b3294"
THR_REL_C, THR_ABS_C = "#d95f02", "#555555"
HEADER_BG, ZEBRA_BG, EDGE_C, UNIT_C, BEST_BG = "#e8e8e8", "#f7f7f7", "0.8", "0.35", "#c8e6c9"
TITLE_KW = dict(fontsize=11, fontweight="bold", loc="left")
PHASE_MARKERS_BY_NAME = {"ENV": "o", "NormalizedL2": "D"}
PERCENT_KEYS = {"misfit.switch_rel", "misfit.switch_abs", "misfit.switch_near"}
ANNOTATE_DEFAULT = ("model_error", "corr", "sims_per_shot", "skip_fraction")
ANNOT_OFFSET = {"model_error": (-8, 12), "corr": (-8, -16)}      # lainnya: (-8, 8)
ANNOT_BOX = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75)
MAX_FIG_W = 26.0          # lebar figure maksimum (inci) pada layout adaptif
UI_REF_W, UI_MAX = 15.0, 1.35   # figure lebih lebar dari UI_REF_W -> font ikut membesar

# Gaya per kolom log. Kolom tak dikenal tetap bisa diplot (gaya default).
METRIC_STYLE = {
    "misfit":        dict(label="Misfit (log)", log=True),
    "model_error":   dict(label="Model error", ref=1.0),
    "corr":          dict(label="Correlation with true model", ref=0.0),
    "sims_per_shot": dict(label="Simulations per shot", by_phase=False, color=SIMS_C,
                          step=True, zero=True, legend="sims / shot", marker="None"),
    "skip_fraction": dict(label="Skip fraction", by_phase=False, color=SKIP_C,
                          fmt="s--", zero=True, ls="--", marker="s", legend="skip fraction"),
}


@lru_cache(maxsize=None)
def text_width_pt(s, size, mono=False, bold=False, italic=False):
    """Lebar teks (poin) pada ukuran font tertentu; dipakai agar isi tabel tidak meluap."""
    fp = FontProperties(family="monospace" if mono else "DejaVu Sans",
                        weight="bold" if bold else "normal",
                        style="italic" if italic else "normal")
    w = 0.0
    for line in str(s).split("\n"):
        if line.strip():
            w = max(w, TextPath((0, 0), line, size=size, prop=fp).get_extents().width)
    return w


def _tokens(text):
    """Pecah teks menjadi potongan yang boleh dipatahkan: spasi, serta setelah . _ / - , ]
    (agar nama panjang seperti 'preconditioning.smoothing.lateral' bisa dibungkus)."""
    toks = []
    words = str(text).split(" ")
    for wi, w in enumerate(words):
        sp = wi < len(words) - 1
        parts = re.findall(r"[^._/\-,\]]*[._/\-,\]]|[^._/\-,\]]+", w) or [w]
        for pi, part in enumerate(parts):
            toks.append((part, sp and pi == len(parts) - 1))
    return toks


def wrap_text(text, cap_pt, size, **font):
    """Bungkus teks agar lebar tiap baris <= cap_pt (poin). Memutus di spasi dan di tanda
    pemisah; potongan yang masih terlalu panjang dipotong per karakter."""
    out = []
    for para in str(text).split("\n"):
        line = ""
        for piece, sp in _tokens(para):
            cand = line + piece
            if line and text_width_pt(cand.rstrip(), size, **font) > cap_pt:
                out.append(line.rstrip())
                cand = piece
            while len(cand) > 1 and text_width_pt(cand, size, **font) > cap_pt:
                k = len(cand) - 1
                while k > 1 and text_width_pt(cand[:k], size, **font) > cap_pt:
                    k -= 1
                out.append(cand[:k])
                cand = cand[k:]
            line = cand + (" " if sp else "")
        out.append(line.rstrip())
    return "\n".join(out)


def wrap_label(label, width=22):
    """Bungkus label sumbu panjang menjadi 2 baris agar terbaca penuh."""
    return textwrap.fill(label, width=width, break_long_words=False)


def _col_metrics(hdr, rows, cs, size, pad, equal):
    """Per kolom: lebar alami (satu baris) dan lebar minimum (potongan terlebar), inci."""
    conv = lambda w: w / 72 / (1 - 2 * pad) + 0.07
    nat, mn = [], []
    for c in range(len(hdr)):
        f = dict(mono=cs[c].get("mono", False), bold=cs[c].get("bold", False),
                 italic=cs[c].get("italic", False))
        cells = [(hdr[c], dict(bold=True))] + [(r[c], f) for r in rows]
        nat.append(conv(max(text_width_pt(t, size, **ff) for t, ff in cells)))
        mn.append(conv(max((text_width_pt(p, size, **ff) for t, ff in cells
                            for line in t.split("\n") for p, _ in _tokens(line)), default=0.0)))
    if equal:
        for arr in (nat, mn):
            m = max(arr[c] for c in equal)
            for c in equal:
                arr[c] = m
    return nat, mn


def table_comfort_width(header, rows, col_style=None, fs=9.0, caps=None, equal=None, pad=0.02):
    """Lebar (inci) yang 'nyaman' untuk tabel: tiap kolom selebar isinya, tetapi dibatasi
    caps[c] (kolom lebih lebar akan dibungkus). Dipakai untuk menentukan lebar figure."""
    n = len(header)
    cs = col_style or [{} for _ in range(n)]
    hdr, rows = [str(h) for h in header], [[str(x) for x in r] for r in rows]
    nat, mn = _col_metrics(hdr, rows, cs, fs, pad, equal)
    tot = 0.0
    for c in range(n):
        cap = (caps or {}).get(c)
        tot += max(mn[c], nat[c] if cap is None else min(nat[c], cap))
    return tot


def layout_table(header, rows, width_in, col_style=None, fs=9.0, min_fs=7.0,
                 grow=None, equal=None, pad=0.02):
    """
    Hitung lebar kolom, pembungkusan teks, dan tinggi baris dari ukuran teks sebenarnya.
    - Bila semua kolom muat satu baris: sisa lebar dibagi ke kolom `grow` (default semua).
    - Bila tidak: lebar dibagi bertahap (water-filling) -> kolom pendek tetap utuh, kolom
      panjang dibungkus (header, nama parameter, nilai) di tanda pemisah.
    - Font hanya diperkecil bila pembungkusan pun tidak cukup (jarang; lebar figure
      dibuat adaptif oleh pemanggil).
    col_style per kolom: dict(mono, bold, italic, color, ha).  equal: kolom berlebar sama.
    """
    n = len(header)
    cs = col_style or [{} for _ in range(n)]
    hdr = [str(h) for h in header]
    rows = [[str(x) for x in r] for r in rows]
    fnt = lambda c: dict(mono=cs[c].get("mono", False), bold=cs[c].get("bold", False),
                         italic=cs[c].get("italic", False))
    size = fs
    nat, mn = _col_metrics(hdr, rows, cs, size, pad, equal)
    while sum(mn) > width_in and size > 5.5:
        size -= 0.25
        nat, mn = _col_metrics(hdr, rows, cs, size, pad, equal)
    if sum(nat) <= width_in:
        wid = list(nat)
        idx = grow if grow else list(range(n))
        for c in idx:
            wid[c] += (width_in - sum(nat)) / len(idx)
    else:
        extra = [nat[c] - mn[c] for c in range(n)]
        rem, left, alloc = max(width_in - sum(mn), 0.0), n, [0.0] * n
        for c in sorted(range(n), key=lambda c: extra[c]):
            a = min(extra[c], rem / left)
            alloc[c], rem, left = a, rem - a, left - 1
        wid = [mn[c] + alloc[c] for c in range(n)]
    cap = lambda c: (wid[c] - 0.07) * 72 * (1 - 2 * pad) + 0.5
    hdr = [wrap_text(hdr[c], cap(c), size, bold=True) for c in range(n)]
    rows = [[wrap_text(r[c], cap(c), size, **fnt(c)) for c in range(n)] for r in rows]
    line_h = size * 1.25 / 72
    rh = lambda cells: max(str(x).count("\n") + 1 for x in cells) * line_h + 0.14
    tot = sum(wid)
    return dict(header=hdr, rows=rows, widths=[w / tot for w in wid], size=size,
                heights=[rh(hdr)] + [rh(r) for r in rows], col_style=cs)


def draw_table(ax, lay, header_colors=None, first_col_colors=None, zebra=True):
    """Gambar tabel gaya comparison.py: header abu-abu tebal, baris zebra, garis tepi
    abu-abu, kolom 1 monospace, kolom unit miring abu-abu."""
    ax.axis("off")
    tot_h = sum(lay["heights"])
    tbl = ax.table(cellText=lay["rows"], colLabels=lay["header"], colWidths=lay["widths"],
                   cellLoc="left", loc="upper left", bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(lay["size"])
    for (r, c), cell in tbl.get_celld().items():
        cell.set_height(lay["heights"][r] / tot_h)
        cell.set_edgecolor(EDGE_C)
        cell.PAD = 0.02
        if r == 0:
            bg = (header_colors or {}).get(c)
            cell.set_facecolor(bg or HEADER_BG)
            cell.set_text_props(fontweight="bold", color="white" if bg else "k", ha="center")
            continue
        if zebra and r % 2 == 0:
            cell.set_facecolor(ZEBRA_BG)
        st, props = lay["col_style"][c], {}
        if st.get("mono"):
            props["family"] = "monospace"
        if st.get("italic"):
            props["style"] = "italic"
        if st.get("bold"):
            props["fontweight"] = "bold"
        if st.get("color"):
            props["color"] = st["color"]
        if st.get("ha"):
            props["ha"] = st["ha"]
        if first_col_colors is not None and c == 0:
            cell.set_facecolor(first_col_colors[r - 1])
            props.update(color="white", fontweight="bold")
        if props:
            cell.set_text_props(**props)
    return tbl


def adaptive_width(base, need_fn, max_w=MAX_FIG_W):
    """Pilih lebar figure (inci) dan faktor skala font `ui`.
    need_fn(ui) -> lebar total yang dibutuhkan tabel (termasuk margin) pada skala ui."""
    W = base
    for _ in range(5):
        ui = min(max(W / UI_REF_W, 1.0), UI_MAX)
        W2 = min(max(base, need_fn(ui)), max_w)
        done = abs(W2 - W) < 0.2
        W = W2
        if done:
            break
    return W, min(max(W / UI_REF_W, 1.0), UI_MAX)


def legend_plan(labels, W_in, ui, base_fs=10.0):
    """Jumlah kolom/baris legenda agar seluruh entri muat di lebar figure."""
    fs = base_fs * ui
    ent = [text_width_pt(str(l), fs) / 72 + 4.8 * fs / 72 for l in labels]
    ncol = max(1, min(len(labels), int(0.95 * W_in // max(ent))))
    rows = math.ceil(len(labels) / ncol)
    return math.ceil(len(labels) / rows), rows, fs


class FigStack:
    """Susun blok vertikal (inci) dari atas ke bawah; semua margin ikut skala `ui`, sehingga
    ukuran tabel/panel deterministik dan teks tidak saling menimpa."""

    def __init__(self, width_in, ui=1.0, top=0.9, bottom=1.0, left_in=1.1, right_in=0.45):
        self.W, self.ui = width_in, ui
        self.top, self.bottom = top * ui, bottom * ui
        self.left_in, self.right_in = left_in * ui, right_in * ui
        self.blocks, self.pos, self.H = [], {}, None

    @property
    def region_w(self):
        return self.W - self.left_in - self.right_in

    def add(self, key, h):
        self.blocks.append((key, float(h)))

    def finalize(self):
        self.H = self.top + self.bottom + sum(h for _, h in self.blocks)
        y = self.H - self.top
        for key, h in self.blocks:
            y -= h
            self.pos[key] = (y, h)
        return self.H

    def rect(self, key, height_in, pad_bottom=0.0):
        y0, _ = self.pos[key]
        return [self.left_in / self.W, (y0 + pad_bottom) / self.H,
                self.region_w / self.W, height_in / self.H]

    def grid(self, key, max_w=None):
        """Area GridSpec; bila max_w < region_w, panel dipersempit & dipusatkan."""
        y0, h = self.pos[key]
        shift = max(0.0, (self.region_w - max_w) / 2) if max_w else 0.0
        return dict(left=(self.left_in + shift) / self.W,
                    right=1 - (self.right_in + shift) / self.W,
                    bottom=y0 / self.H, top=(y0 + h) / self.H)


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
        ax.legend(loc="lower right", fontsize=9, framealpha=0.9)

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
        ax.set_title(title or f"{self.param} - {name}", **TITLE_KW)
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
            ax.set_title(n, **TITLE_KW)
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
            ax.set_title(f"{n} - true", **TITLE_KW)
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
            ax.set_title(t, **TITLE_KW)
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
    def _fmt_cfg(key, v, zero_as_off=True, use_percent=True):
        if v is None:
            return "–"
        is_num = isinstance(v, (int, float)) and not isinstance(v, bool)
        if zero_as_off and key.startswith("misfit.") and key != "misfit.type" and (v is False or (is_num and v == 0)):
            return "off"
        if use_percent and key in PERCENT_KEYS and is_num:
            return f"{round(v * 100, 6):g}%"
        if isinstance(v, float):
            return f"{v:g}"
        return str(v)

    def config_table(self, params="misfit", bands=None, zero_as_off=True,
                     show_meaning=None, use_percent=True) -> pd.DataFrame:
        """
        DataFrame parameter | unit | band N... | meaning untuk parameter job.toml terpilih.
        params : 'misfit' | 'optimizer' | ['misfit.*', 'optimizer.type', 'grid.h'] | 'all'
                 (nama section, kunci persis, atau pola fnmatch)
        use_percent  : parameter pecahan (switch_rel, ...) ditampilkan sebagai %.
        show_meaning : None (otomatis: tampil bila ada penjelasan) | True | False
        """
        bands = bands or self.band_ids
        flat = {b: self._flat_config(b) for b in bands}
        keys = list(dict.fromkeys(k for f in flat.values() for k in f))
        rows, any_meaning = [], False
        for k in self._select_keys(params, keys):
            short = k[len("misfit."):] if k.startswith("misfit.") else None
            unit = MISFIT_UNIT.get(short) if short else CONFIG_UNIT.get(k)
            if unit and use_percent and k in PERCENT_KEYS:
                unit = unit.replace("fraction", "%", 1)
            meaning = MISFIT_MEANING.get(short, "") if short else CONFIG_MEANING.get(k, "")
            any_meaning |= bool(meaning)
            r = {"parameter": k, "unit": unit or "–"}
            for b in bands:
                r[f"band {b}"] = self._fmt_cfg(k, flat[b].get(k), zero_as_off, use_percent)
            r["meaning"] = meaning
            rows.append(r)
        df = pd.DataFrame(rows, columns=["parameter", "unit", *[f"band {b}" for b in bands], "meaning"])
        if show_meaning is False or (show_meaning is None and not any_meaning):
            df = df.drop(columns="meaning")
        return df

    def _skip_thresholds(self, band, d):
        """Garis ambang skip_fraction dari parameter misfit: list (nilai, nama)."""
        if "skip_fraction" not in d or d.empty:
            return []
        p, s0, out = self.misfit_params(band), d["skip_fraction"].iloc[0], []
        if p.get("switch_rel"):
            out.append((p["switch_rel"] * s0, "switch_rel"))
        if p.get("switch_abs"):
            out.append((p["switch_abs"], "switch_abs"))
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
    def _label(m, normalize, use_percent=False):
        st = METRIC_STYLE.get(m, {})
        if m == "misfit" and normalize:
            lab = "Misfit / " + ("band start" if normalize == "band" else "phase start") + " (log)"
        elif m == "skip_fraction" and use_percent:
            lab = "Skip fraction (%)"
        else:
            lab = st.get("label", m)
        return wrap_label(lab)

    def _draw_series(self, ax, d, col, xcol, colors, connect="faint", color=None,
                     by_phase=True, fmt="o-", step=False, markers=False):
        """Gambar satu metrik (gaya comparison.py). Tiap phase digambar terpisah dengan
        warna phase; connect mengatur penghubung antar phase dalam band yang sama:
        False | 'faint' (abu-abu tipis) | True (warna phase)."""
        if not by_phase:
            if step:
                ax.step(d[xcol], d[col], where="mid", color=color, lw=2)
                ax.plot(d[xcol], d[col], "o", color=color, ms=3)
            else:
                ax.plot(d[xcol], d[col], fmt, color=color, ms=4, lw=1.8)
            return
        prev, mk = None, "os^D"
        for i, g in enumerate(self._segments(d)):
            c = color or colors[g["phase"].iloc[0]]
            f = (mk[i % 4] + "-") if markers else fmt
            ax.plot(g[xcol], g[col], f, color=c, ms=4, lw=1.8, zorder=2)
            if prev is not None and connect and prev["band"].iloc[-1] == g["band"].iloc[0]:
                ax.plot([prev[xcol].iloc[-1], g[xcol].iloc[0]],
                        [prev[col].iloc[-1], g[col].iloc[0]],
                        color="0.75" if connect == "faint" else c, lw=1, zorder=1)
            prev = g

    def _shade(self, ax, d, xcol, colors, alpha=0.07):
        for g in self._segments(d):
            ax.axvspan(g[xcol].min() - 0.5, g[xcol].max() + 0.5,
                       color=colors[g["phase"].iloc[0]], alpha=alpha, lw=0)

    @staticmethod
    def _annotate_last(ax, d, col, xcol, scale=1.0, use_percent=False, fontsize=9):
        """Nilai akhir tiap band, tebal, dengan latar putih tipis agar terbaca di atas garis."""
        x, y = d[xcol].iloc[-1], d[col].iloc[-1]
        if col == "model_error":
            txt = f"{y:.3f}\n({(y - 1) * 100:+.1f}%)".replace("-", "−")
        elif col == "sims_per_shot":
            txt = f"{y:.0f}"
        elif col == "skip_fraction":
            txt = f"{y * 100:.1f}%" if use_percent else f"{y:.3f}"
        elif col == "misfit":
            txt = f"{y:.2e}"
        else:
            txt = f"{y:.3f}"
        ax.annotate(txt, (x, y * scale), xytext=ANNOT_OFFSET.get(col, (-8, 8)),
                    textcoords="offset points", ha="right", fontsize=fontsize, fontweight="bold",
                    bbox=ANNOT_BOX, zorder=5)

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
            ax.legend(handles=handles, title="phase", fontsize=9)
            if band is None:
                self._mark_bands(ax, df)
        else:
            for b, g in df.groupby("band"):
                self._draw_series(ax, g, "misfit", "iter", colors, connect,
                                  color=f"C{b - 1}", markers=True)
            ax.legend(handles=[Line2D([], [], color=f"C{b - 1}", marker="o", label=f"band{b}")
                               for b in sorted(df["band"].unique())], fontsize=9)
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
                    transform=ax.get_xaxis_transform(), fontsize=9, fontweight="bold", va="bottom")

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
                          annotate=True, zero_as_off=True, use_percent=True, figsize=None,
                          title="FWI performance by frequency band"):
        """
        Satu kolom per band, satu baris per metrik. Gaya mengikuti comparison.py.
        LAYOUT ADAPTIF: lebar figure, lebar kolom tabel, pembungkusan teks, ukuran font,
        dan susunan legenda dihitung dari isi (jumlah band, parameter, panjang teks).
        table_params : parameter di tabel atas: 'misfit' (default), 'optimizer',
            ['misfit.*', 'optimizer.type', 'grid.h'], 'all', atau None (lihat config_table).
        use_percent  : pecahan (skip fraction, switch_rel, ...) ditampilkan sebagai %.
        annotate     : True (metrik default) | False | list nama metrik.
        figsize      : (lebar, _) memaksa lebar; tinggi selalu dihitung otomatis.
        """
        bands = bands or self.band_ids
        df = self._norm_misfit(self.log, normalize)
        metrics = self._pick_metrics(
            df, metrics or ("misfit", "model_error", "corr", "sims_per_shot", "skip_fraction"))
        colors = self._phase_colors()
        nb, nm = len(bands), len(metrics)
        k = 100 if use_percent else 1
        fmtf = (lambda v: f"{v * 100:.1f}%") if use_percent else (lambda v: f"{v:.3f}")
        cfg_bands = self.config.bands
        ann = set(ANNOTATE_DEFAULT) if annotate is True else (set(annotate) if annotate else set())
        sel = df[df["band"].isin(bands)]

        # ---- legenda & ambang
        handles = [Patch(color=colors[ph], label=f"{ph} phase")
                   for ph in colors if ph in set(sel["phase"])]
        for m in metrics:
            sty = METRIC_STYLE.get(m, {})
            if not sty.get("by_phase", True):
                handles.append(Line2D([], [], color=sty["color"], lw=2 if sty.get("step") else 1.8,
                                      ls=sty.get("ls", "-"), marker=sty.get("marker"), ms=4,
                                      label=sty.get("legend", m)))
        thr = {}
        if show_thresholds and "skip_fraction" in metrics:
            for b in bands:
                thr[b] = self._skip_thresholds(b, df[df["band"] == b].reset_index(drop=True))
        used = {name for v in thr.values() for _, name in v}
        if "switch_rel" in used:
            handles.append(Line2D([], [], color=THR_REL_C, ls=":", lw=1.5,
                                  label="switch threshold" if used == {"switch_rel"} else "switch_rel threshold"))
        if "switch_abs" in used:
            handles.append(Line2D([], [], color=THR_ABS_C, ls=":", lw=1.5, label="switch_abs threshold"))

        # ---- isi tabel (belum digambar) -> menentukan lebar figure
        table = (self.config_table(table_params, bands, zero_as_off, use_percent=use_percent)
                 if (show_table and table_params and self.config.raw) else None)
        if table is not None and table.empty:
            table = None
        if table is not None:
            has_mean = "meaning" in table.columns
            cs = ([dict(mono=True), dict(italic=True, color=UNIT_C)] + [dict(bold=True)] * nb
                  + ([{}] if has_mean else []))
            t_header, t_rows = list(table.columns), table.values.tolist()
            last = len(t_header) - 1

            def tab_need(ui):
                caps = {0: 2.8 * ui, 1: 1.7 * ui, **({last: 4.5 * ui} if has_mean else {})}
                return table_comfort_width(t_header, t_rows, cs, 9 * ui, caps) + 1.55 * ui

        base_w = max(5.2 * nb, 9.0)
        if figsize:
            W = figsize[0]
            ui = min(max(W / UI_REF_W, 1.0), UI_MAX)
        else:
            W, ui = adaptive_width(base_w, tab_need if table is not None else (lambda u: 0))
        s = lambda x: x * ui

        # ---- layout vertikal (inci)
        stack = FigStack(W, ui)
        lay = None
        if table is not None:
            lay = layout_table(t_header, t_rows, stack.region_w, cs, fs=s(9), min_fs=s(7),
                               grow=[last] if has_mean else None)
            stack.add("table", s(0.5) + sum(lay["heights"]))
            stack.add("gap", s(0.75))
        else:
            stack.add("gap", s(0.5))
        stack.add("panels", 2.9 * (1 + 0.4 * (ui - 1)) * nm)
        ncol_leg, rows_leg, leg_fs = legend_plan([h.get_label() for h in handles], W, ui)
        stack.bottom = s(0.8) + rows_leg * s(0.32)      # ruang label x + legenda
        H = stack.finalize()

        with plt.rc_context({"font.size": s(10)}):
            fig = plt.figure(figsize=(W, H))
            fig.suptitle(title, fontsize=s(15), fontweight="bold", y=1 - s(0.15) / H)
            if lay is not None:
                ax = fig.add_axes(stack.rect("table", sum(lay["heights"])))
                only_misfit = all(str(p).startswith("misfit.") for p in table["parameter"])
                ax.set_title("Misfit parameters" if only_misfit else "Config parameters",
                             loc="left", fontsize=s(11), fontweight="bold", pad=8)
                draw_table(ax, lay)

            # ---- panel metrik (dipusatkan & dibatasi lebarnya bila band sedikit)
            gs = fig.add_gridspec(nm, nb, hspace=0.45, wspace=0.25,
                                  **stack.grid("panels", max_w=s(7.0) * nb + s(1.5)))
            axes = [[fig.add_subplot(gs[i, j]) for j in range(nb)] for i in range(nm)]
            for j, b in enumerate(bands):
                d = df[df["band"] == b].reset_index(drop=True)
                it_max = cfg_bands[b - 1][2] if 0 < b <= len(cfg_bands) else None
                if 0 < b <= len(cfg_bands):
                    f1, f2, n_it = cfg_bands[b - 1]
                    axes[0][j].set_title(f"Band {b}: {f1:g}–{f2:g} Hz\n(max iter {n_it})",
                                         fontweight="bold")
                else:
                    axes[0][j].set_title(f"Band {b}", fontweight="bold")
                for i, m in enumerate(metrics):
                    ax = axes[i][j]
                    ax.grid(alpha=0.3)
                    if j == 0:
                        ax.set_ylabel(self._label(m, normalize, use_percent))
                    if i == nm - 1:
                        ax.set_xlabel("iteration")
                    if d.empty or m not in d.columns:
                        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                                transform=ax.transAxes, color="0.5")
                        continue
                    sty = METRIC_STYLE.get(m, {})
                    sc = k if m == "skip_fraction" else 1
                    dd = d.assign(**{m: d[m] * sc}) if sc != 1 else d
                    self._shade(ax, d, "iter", colors)
                    self._draw_series(ax, dd, m, "iter", colors, connect,
                                      by_phase=sty.get("by_phase", True), color=sty.get("color"),
                                      fmt=sty.get("fmt", "o-"), step=sty.get("step", False))
                    if sty.get("log"):
                        ax.set_yscale("log")
                    ax.set_xlim(-0.5, max(it_max or 0, d["iter"].max()) + 0.5)
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                    if m == "misfit":
                        for g in self._segments(d)[1:]:
                            x0 = g["iter"].iloc[0] - 0.5
                            ax.axvline(x0, color="k", ls="--", lw=1)
                            ax.text(x0 + 0.2, 0.97, "switch", rotation=90, fontsize=s(8), va="top",
                                    transform=ax.get_xaxis_transform())
                    if m == "skip_fraction":
                        for v, name in thr.get(b, []):
                            c = THR_REL_C if name == "switch_rel" else THR_ABS_C
                            ax.axhline(v * k, color=c, ls=":", lw=1.5)
                            ax.text(0.02, v * k, f"{name}: {fmtf(v)}", color=c, fontsize=s(8),
                                    ha="left", va="top", bbox=ANNOT_BOX,
                                    transform=ax.get_yaxis_transform())
                    if m in ann:
                        self._annotate_last(ax, d, m, "iter", sc, use_percent, fontsize=s(9))

            # ---- batas y bersama antar band
            for i, m in enumerate(metrics):
                row = axes[i]
                if m in ("model_error", "corr"):
                    lo, hi = min(a.get_ylim()[0] for a in row), max(a.get_ylim()[1] for a in row)
                    for a in row:
                        a.set_ylim(lo, hi)
                elif m in ("sims_per_shot", "skip_fraction") and m in sel.columns:
                    top = sel[m].max() * (k if m == "skip_fraction" else 1)
                    top = max(0.35 * k, 1.15 * top) if m == "skip_fraction" else 1.18 * top
                    for a in row:
                        a.set_ylim(0, top)

            fig.legend(handles=handles, loc="lower center", ncol=ncol_leg, frameon=False,
                       fontsize=leg_fs, bbox_to_anchor=(0.5, s(0.1) / H))
        return fig
