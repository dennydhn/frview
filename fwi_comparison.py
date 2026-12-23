"""
fwi_comparison.py
Komparasi beberapa run FWIProject (komposisi: FWIComparison *memiliki* banyak FWIProject).

    cmp = FWIComparison({"A": "path/fwi_1", "B": "path/fwi_2", "C": "path/fwi_3"})
    cmp.diff_config()                 # hanya parameter yang berbeda
    cmp.final_table()                 # nilai akhir per run per band
    cmp.plot_comparison()             # figure lengkap (tabel + panel + tabel akhir)
    cmp.plot_model_comparison(); cmp.plot_model_error(); cmp.plot_profile(x=8000)
"""
from __future__ import annotations

import fnmatch
import re
import textwrap
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from fwi_project import CONFIG_UNIT, FWIProject, MISFIT_UNIT


# ----------------------------------------------------------------------------
# Konstanta / registri (silakan diperluas)
# ----------------------------------------------------------------------------
class _Missing:
    def __repr__(self):
        return "—"


MISSING = _Missing()

# Kunci yang hampir pasti berbeda tetapi tidak informatif (pola fnmatch).
DEFAULT_IGNORE = ("data.path", "model.vp", "model.vs", "model.rho", "output.dir",
                  "optimizer.maxtime_per_job", "*.path")

PERCENT_KEYS = {"misfit.switch_rel", "misfit.switch_abs", "misfit.switch_near"}
UNITS = {
    **CONFIG_UNIT,
    **{f"misfit.{k}": v for k, v in MISFIT_UNIT.items()},
    "misfit.switch_rel": "% of band-start skip",
    "misfit.switch_abs": "% skip fraction",
    "misfit.switch_near": "% above rel. target",
}


# Aturan "terbaik" per metrik. Metrik lain (mis. sims_per_shot) tidak disorot.
BEST_RULE = {"model_error": "min", "corr": "max", "misfit": "min"}

# Label sumbu & skala tampilan per metrik di plot komparasi.
CMP_LABEL = {"misfit": "Misfit (log, a.u.)", "model_error": "Model error (ratio to iter 0)",
             "corr": "Correlation (–)", "sims_per_shot": "Simulations per shot (count)",
             "skip_fraction": "Skip fraction (%)"}
CMP_SCALE = {"skip_fraction": 100.0}
SHORT = {"model_error": "model err", "corr": "corr", "sims_per_shot": "sims",
         "misfit": "misfit", "skip_fraction": "skip"}
VAL_FMT = {"model_error": "{:.4f}", "corr": "{:.4f}", "sims_per_shot": "{:.0f}",
           "misfit": "{:.3e}", "skip_fraction": "{:.3f}"}
PHASE_MARKERS = ["o", "D", "s", "^", "v", "P"]


def _norm(v):
    """Ubah list/dict menjadi tuple agar bisa dibandingkan dan di-hash."""
    if isinstance(v, (list, tuple)):
        return tuple(_norm(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, _norm(x)) for k, x in v.items()))
    return v


def fmt_value(key: str, v) -> str:
    if v is MISSING or v is None:
        return "—"
    is_num = isinstance(v, (int, float)) and not isinstance(v, bool)
    if key in PERCENT_KEYS and is_num:
        return "off" if v == 0 else f"{v * 100:g}%"
    if key.startswith("misfit.") and key != "misfit.type" and (v is False or (is_num and v == 0)):
        return "off"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, tuple):
        return "[" + ", ".join(fmt_value("", x) for x in v) + "]"
    return str(v)


# ----------------------------------------------------------------------------
# ConfigDiff: cari parameter job.toml yang berbeda antar run
# ----------------------------------------------------------------------------
class ConfigDiff:
    """
    Meratakan job.toml tiap run menjadi kunci bertitik (misfit.switch_rel, ...),
    lalu memisahkan yang berbeda dan yang sama. Tidak ada daftar kunci yang dikodekan
    keras, sehingga parameter khusus optimizer/misfit tertentu muncul otomatis.

    per_band_sections : section yang list-nya (panjang = jumlah band) dibaca per band
                        dan yang boleh memakai sub-tabel [section.bandN].
    ignore            : pola kunci yang disembunyikan (lihat DEFAULT_IGNORE).
    show_paths=True   : tampilkan juga kunci yang di-ignore.
    """

    def __init__(self, runs: dict, per_band_sections=("misfit",),
                 ignore=DEFAULT_IGNORE, show_paths=False):
        self.runs = runs
        self.per_band_sections = tuple(per_band_sections)
        self.ignore = () if show_paths else tuple(ignore)
        self._nb = max((len(p.config.bands) or len(p.band_ids) or 1) for p in runs.values())
        self._flat = {lab: self._flatten(p) for lab, p in runs.items()}
        self._diff_rows, self._common = self._compare()

    # ---- flatten ------------------------------------------------------------
    def _flatten(self, p: FWIProject) -> dict:
        nb = len(p.config.bands) or len(p.band_ids) or 1
        out = {}
        for k, v in p.config.raw.items():
            if isinstance(v, dict):
                self._section(k, v, nb, k in self.per_band_sections, out)
            else:
                out[k] = {None: _norm(v)}
        return out

    def _section(self, prefix, d, nb, per_band, out):
        over = {}
        for k, v in d.items():
            m = re.fullmatch(r"band(\d+)", k)
            if per_band and m and isinstance(v, dict):
                over[int(m.group(1))] = v
        for k, v in d.items():
            if per_band and re.fullmatch(r"band\d+", k) and isinstance(v, dict):
                continue
            key = f"{prefix}.{k}"
            if isinstance(v, dict):
                self._section(key, v, nb, False, out)
            elif per_band and isinstance(v, list) and nb > 1 and len(v) == nb:
                out[key] = {b: _norm(v[b - 1]) for b in range(1, nb + 1)}
            else:
                out[key] = {None: _norm(v)}
        for b, sub in over.items():
            for k, v in sub.items():
                slots = out.setdefault(f"{prefix}.{k}", {})
                if None in slots:
                    base = slots.pop(None)
                    for bb in range(1, nb + 1):
                        slots.setdefault(bb, base)
                slots[b] = _norm(v)

    # ---- compare ------------------------------------------------------------
    @staticmethod
    def _to_bands(sl, bands):
        if sl is None:
            return None
        if None in sl:
            return {b: sl[None] for b in bands}
        return {b: sl.get(b, MISSING) for b in bands}

    def _compare(self):
        labs = list(self.runs)
        keys = list(dict.fromkeys(k for f in self._flat.values() for k in f))
        rows, common = [], []
        for key in keys:
            if any(fnmatch.fnmatch(key, pat) for pat in self.ignore):
                continue
            per = {lab: self._flat[lab].get(key) for lab in labs}
            has_band = any(s is not None for sl in per.values() if sl for s in sl)
            bands = list(range(1, self._nb + 1)) if has_band else []
            if bands:
                per = {lab: self._to_bands(sl, bands) for lab, sl in per.items()}
                if all(len(set(sl.values())) == 1 for sl in per.values() if sl is not None):
                    per = {lab: (None if sl is None else {None: next(iter(sl.values()))})
                           for lab, sl in per.items()}
            slots = list(dict.fromkeys(s for sl in per.values() if sl for s in sl))
            for slot in slots:
                vals = {lab: (per[lab][slot] if per[lab] is not None and slot in per[lab] else MISSING)
                        for lab in labs}
                distinct = set(vals.values())
                if len(distinct) == 1:
                    v = next(iter(distinct))
                    if v is not MISSING:
                        common.append((key, slot, v))
                else:
                    rows.append((key, slot, vals))
        return rows, common

    # ---- keluaran -----------------------------------------------------------
    @staticmethod
    def _name(key, slot):
        return key if slot is None else f"{key} [band {slot}]"

    def table(self, formatted=True) -> pd.DataFrame:
        """DataFrame: parameter | unit | <label run>... (hanya yang berbeda)."""
        recs = []
        for key, slot, vals in self._diff_rows:
            r = {"parameter": self._name(key, slot), "unit": UNITS.get(key, "")}
            for lab, v in vals.items():
                r[lab] = fmt_value(key, v) if formatted else v
            recs.append(r)
        return pd.DataFrame(recs, columns=["parameter", "unit", *self.runs])

    def common(self, sections=("misfit",)) -> dict:
        """Parameter yang sama di semua run. sections=None -> {}, 'all' -> semua section."""
        if sections is None:
            return {}
        out = {}
        for key, slot, v in self._common:
            sec = key.split(".")[0] if "." in key else ""
            if sections != "all" and sec not in sections:
                continue
            short = key[len(sec) + 1:] if (sections != "all" and len(sections) == 1 and sec) else key
            name = short if slot is None else f"{short}[b{slot}]"
            out[name] = fmt_value(key, v)
        return out


# ----------------------------------------------------------------------------
# FWIComparison
# ----------------------------------------------------------------------------
class FWIComparison:
    """
    runs   : dict {label: path | FWIProject}  atau list path/FWIProject
             (label list diambil dari output.dir di job.toml, lalu nama folder).
    colors : list warna (default tab10).
    """

    def __init__(self, runs, colors=None, param="vp"):
        items = runs.items() if isinstance(runs, dict) else [(None, r) for r in runs]
        self.runs: dict[str, FWIProject] = {}
        for lab, r in items:
            p = r if isinstance(r, FWIProject) else FWIProject(r, param=param)
            if lab is None:
                lab = str(p.config.get("output.dir") or p.path.name)
            base, i = lab, 2
            while lab in self.runs:
                lab, i = f"{base}_{i}", i + 1
            self.runs[lab] = p
        if not self.runs:
            raise ValueError("Minimal satu run diperlukan")
        cmap = plt.get_cmap("tab10")
        self.colors = dict(zip(self.runs, colors or [cmap(i % 10) for i in range(len(self.runs))]))
        if len(self.runs) > 6:
            warnings.warn("Lebih dari 6 run: figure akan padat; pertimbangkan memilih subset.")
        self._consistent = "unset"

    # --------------------------------------------------------------- dasar
    @property
    def _ref(self) -> FWIProject:
        return next(iter(self.runs.values()))

    @property
    def band_ids(self) -> list[int]:
        return sorted({b for p in self.runs.values() for b in p.band_ids})

    def subset(self, labels) -> "FWIComparison":
        return FWIComparison({l: self.runs[l] for l in labels},
                             colors=[self.colors[l] for l in labels])

    def models_consistent(self):
        """True/False/None(tidak bisa dicek): apakah vp_start & vp_true sama di semua run."""
        if self._consistent != "unset":
            return self._consistent
        ref, known, res = {}, False, True
        for p in self.runs.values():
            for n in ("start", "true"):
                if n in p.files["models"]:
                    a = p.get_model(n).data
                    if n not in ref:
                        ref[n] = a
                    else:
                        known = True
                        if a.shape != ref[n].shape or not np.array_equal(a, ref[n]):
                            res = False
        self._consistent = res if known else None
        return self._consistent

    # ----------------------------------------------------- diff parameter
    def config_diff(self, **kw) -> ConfigDiff:
        return ConfigDiff(self.runs, **kw)

    def diff_config(self, **kw) -> pd.DataFrame:
        """Hanya parameter yang berbeda. kw -> ConfigDiff (ignore, show_paths, per_band_sections)."""
        return self.config_diff(**kw).table()

    def common_config(self, sections="all", **kw) -> dict:
        return self.config_diff(**kw).common(sections)

    # ------------------------------------------------------- tabel akhir
    def _final_data(self, bands=None, metrics=None, tie_rtol=1e-6):
        bands = bands or self.band_ids
        metrics = list(metrics or ("model_error", "corr", "sims_per_shot", "misfit"))
        cons = self.models_consistent()
        cols = pd.MultiIndex.from_product([bands, metrics], names=["band", "metric"])
        vals = pd.DataFrame(np.nan, index=list(self.runs), columns=cols)
        best = pd.DataFrame(False, index=vals.index, columns=cols)
        noncomp = pd.DataFrame(False, index=vals.index, columns=cols)
        phases = {}
        for lab, p in self.runs.items():
            if not p.files["logs"]:
                continue
            lg = p.log
            for b in bands:
                d = lg[lg["band"] == b]
                if d.empty:
                    continue
                last = d.iloc[-1]
                phases[(lab, b)] = last["phase"]
                for m in metrics:
                    if m in last.index:
                        vals.loc[lab, (b, m)] = last[m]
        for b in bands:
            for m in metrics:
                col, rule = vals[(b, m)].dropna(), BEST_RULE.get(m)
                if rule is None or len(col) < 2:
                    continue
                ok = True
                if m == "misfit":
                    ok = len({phases[(l, b)] for l in col.index}) == 1
                elif m in ("model_error", "corr"):
                    ok = cons is not False
                if not ok:
                    noncomp.loc[col.index, (b, m)] = True
                    continue
                target = col.min() if rule == "min" else col.max()
                for l, v in col.items():
                    if abs(v - target) <= tie_rtol * max(abs(target), 1e-12):
                        best.loc[l, (b, m)] = True
        return vals, best, noncomp

    def final_table(self, bands=None, metrics=None) -> pd.DataFrame:
        """Nilai terakhir tiap band (baris = run, kolom = (band, metrik))."""
        return self._final_data(bands, metrics)[0]

    def best(self, bands=None, metrics=None) -> pd.DataFrame:
        """Mask boolean 'terbaik' (hanya bila kesebandingan terpenuhi)."""
        return self._final_data(bands, metrics)[1]

    def summary(self, metrics=("model_error", "corr")):
        """Cetak run terbaik per band untuk metrik yang sebanding."""
        vals, best, _ = self._final_data(metrics=metrics)
        for b in sorted({c[0] for c in vals.columns}):
            parts = []
            for m in metrics:
                w = list(best.index[best[(b, m)]])
                parts.append(f"{m}: {', '.join(w) if w else 'n/a'}")
            print(f"band{b}  " + " | ".join(parts))

    def compare_final_metrics(self, mask="auto") -> pd.DataFrame:
        """Hitung ulang model_error & corr dari .npy untuk semua run (mask sama/diberikan)."""
        out = []
        for lab, p in self.runs.items():
            try:
                v = p.verify_log(mask)
            except Exception as e:                      # model hilang, dll.
                warnings.warn(f"{lab}: {e}")
                continue
            v.insert(0, "run", lab)
            out.append(v)
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

    # ---------------------------------------------------- plot komparasi
    @staticmethod
    def _wrap_common(common: dict, width: int) -> str:
        if not common:
            return ""
        txt = "Common to all runs:  " + ",  ".join(f"{k} = {v}" for k, v in common.items())
        return "\n".join(textwrap.wrap(txt, width=width))

    def plot_comparison(self, bands=None, metrics=None, normalize=False, connect=True,
                        show_params=True, show_final=True, show_thresholds=True,
                        common_sections=("misfit",), final_metrics=None,
                        diff_kw=None, figsize=None, title="FWI run comparison"):
        """
        Layout: tabel parameter yang berbeda (atas), grid metrik x band (tengah),
        tabel nilai akhir (bawah).
        normalize : False | True/'phase' | 'band'  (misfit)
        connect   : True | 'faint' | False  (penghubung antar phase pada satu run)
        """
        bands = bands or self.band_ids
        # log tiap run, dengan normalisasi misfit bila diminta
        logs = {lab: FWIProject._norm_misfit(p.log, normalize) if p.files["logs"] else None
                for lab, p in self.runs.items()}
        allcols = set().union(*[set(d.columns) for d in logs.values() if d is not None])
        metrics = [m for m in (metrics or ("misfit", "model_error", "corr", "sims_per_shot",
                                            "skip_fraction")) if m in allcols]
        nb, nm = len(bands), len(metrics)

        # tabel parameter
        diff = self.config_diff(**(diff_kw or {}))
        ptab = diff.table() if show_params else None
        common = diff.common(common_sections) if show_params else {}
        if self.models_consistent() is False:
            warnings.warn("vp_start/vp_true berbeda antar run: model_error & corr tidak disorot "
                          "sebagai 'terbaik'.")

        width_in = figsize[0] if figsize else 5.4 * nb
        ctext = self._wrap_common(common, int(width_in * 11))
        n_ctext = ctext.count("\n") + 1 if ctext else 0
        t_in = (0.27 * (max(len(ptab), 1) + 1) + 0.55) if ptab is not None else 0.0
        c_in = 0.2 * n_ctext + 0.1 if n_ctext else 0.0
        vals, best, noncomp = self._final_data(bands, final_metrics) if show_final else (None,) * 3
        f_in = (0.3 * (len(self.runs) + 1) + 0.9) if show_final else 0.0
        h_in = 2.3
        fig = plt.figure(figsize=figsize or (width_in, t_in + c_in + h_in * nm + f_in + 1.0),
                         layout="constrained")
        ratios = [max(t_in, .01), max(c_in, .01)] + [h_in] * nm + [max(f_in, .01)]
        gs = fig.add_gridspec(nm + 3, nb, height_ratios=ratios)
        fig.suptitle(title, fontsize=14, weight="bold")

        if ptab is not None:
            self._draw_param_table(fig.add_subplot(gs[0, :]), ptab)
            if ctext:
                axc = fig.add_subplot(gs[1, :])
                axc.axis("off")
                axc.text(0, 1, ctext, va="top", fontsize=8, color="0.3", transform=axc.transAxes)

        # fase -> marker konsisten
        phases = list(dict.fromkeys(ph for d in logs.values() if d is not None for ph in d["phase"]))
        pmark = {ph: PHASE_MARKERS[i % len(PHASE_MARKERS)] for i, ph in enumerate(phases)}
        cfg_bands = self._ref.config.bands
        used_thr = False

        for j, b in enumerate(bands):
            for i, m in enumerate(metrics):
                ax = fig.add_subplot(gs[i + 2, j])
                scale = CMP_SCALE.get(m, 1.0)
                drawn = False
                for lab, p in self.runs.items():
                    d = logs[lab]
                    if d is None or m not in d.columns:
                        continue
                    d = d[d["band"] == b].reset_index(drop=True)
                    if d.empty:
                        continue
                    drawn = True
                    self._draw_run(ax, d, m, self.colors[lab], pmark, scale, connect)
                    if m == "skip_fraction" and show_thresholds:
                        for thr, _ in p._skip_thresholds(b, d):
                            used_thr = True
                            ax.axhline(thr * scale, color=self.colors[lab], ls="--", lw=1, alpha=0.5)
                if not drawn:
                    ax.text(0.5, 0.5, "no data", ha="center", va="center",
                            transform=ax.transAxes, color="0.5")
                if m == "misfit" and drawn:
                    ax.set_yscale("log")
                if m in ("sims_per_shot", "skip_fraction"):
                    ax.set_ylim(bottom=0)
                if i == 0:
                    if 0 < b <= len(cfg_bands):
                        f1, f2, n = cfg_bands[b - 1]
                        ax.set_title(f"Band {b}: {f1:g}–{f2:g} Hz\n(max iter {n})",
                                     fontsize=11, weight="bold")
                    else:
                        ax.set_title(f"Band {b}", fontsize=11, weight="bold")
                if j == 0:
                    lbl = CMP_LABEL.get(m, m)
                    if m == "misfit" and normalize:
                        lbl = "Misfit / awal " + ("band" if normalize == "band" else "phase") + " (log)"
                    ax.set_ylabel(lbl)
                if i == nm - 1:
                    ax.set_xlabel("iteration")
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.grid(True, alpha=0.3)

        if show_final:
            self._draw_final_table(fig.add_subplot(gs[nm + 2, :]), vals, best, noncomp)

        handles = [Line2D([], [], color=self.colors[l], lw=2, label=l) for l in self.runs]
        handles += [Line2D([], [], color="0.4", marker=pmark[ph], ls="none", label=f"{ph} phase")
                    for ph in phases]
        handles.append(Line2D([], [], color="0.4", ls=":", label="phase switch"))
        if used_thr:
            handles.append(Line2D([], [], color="0.4", ls="--", label="switch_rel threshold"))
        try:
            fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
        except ValueError:
            fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
        return fig

    @staticmethod
    def _draw_run(ax, d, m, color, pmark, scale, connect):
        prev = None
        segs = FWIProject._segments(d)
        for g in segs:
            ph = g["phase"].iloc[0]
            ax.plot(g["iter"], g[m] * scale, "-", color=color, lw=1.8)
            ax.plot(g["iter"], g[m] * scale, ls="none", marker=pmark[ph], ms=4.5, color=color)
            if prev is not None and connect:
                ax.plot([prev["iter"].iloc[-1], g["iter"].iloc[0]],
                        [prev[m].iloc[-1] * scale, g[m].iloc[0] * scale],
                        color=color, lw=1.8 if connect is True else 0.8,
                        alpha=1 if connect is True else 0.4, zorder=0)
            prev = g
        for g in segs[1:]:
            ax.axvline(g["iter"].iloc[0] - 0.5, color=color, ls=":", lw=1, alpha=0.7)

    def _draw_param_table(self, ax, ptab):
        ax.axis("off")
        ax.set_title("Parameters that differ between runs  (list values: one per band)",
                     loc="left", fontsize=11, fontweight="bold")
        if ptab.empty:
            ax.text(0, 0.7, "Tidak ada parameter job.toml yang berbeda antar run.",
                    fontsize=10, transform=ax.transAxes)
            return
        n = len(self.runs)
        w = np.array([0.16, 0.14] + [(1 - 0.30) / n] * n)
        tb = ax.table(cellText=ptab.values, colLabels=list(ptab.columns), colWidths=list(w),
                      cellLoc="left", loc="upper left", bbox=[0, 0, 1, 1])
        tb.auto_set_font_size(False)
        tb.set_fontsize(9)
        labs = list(self.runs)
        for (r, c), cell in tb.get_celld().items():
            cell.set_edgecolor("0.8")
            if r == 0:
                if c >= 2:
                    cell.set_facecolor(self.colors[labs[c - 2]])
                    cell.set_text_props(color="white", fontweight="bold")
                else:
                    cell.set_facecolor("#e8e8e8")
                    cell.set_text_props(color="k", fontweight="bold")
            else:
                if r % 2 == 0:
                    cell.set_facecolor("#f7f7f7")
                if c == 0:
                    cell.set_text_props(family="monospace")
                elif c == 1:
                    cell.set_text_props(style="italic", color="0.35")
                else:
                    cell.set_text_props(fontweight="bold")

    def _draw_final_table(self, ax, vals, best, noncomp):
        ax.axis("off")
        ax.set_title("Final values per band  (green = best: lowest model error, highest "
                     "correlation, lowest misfit)", loc="left", fontsize=11, fontweight="bold")
        cols = list(vals.columns)
        heads = ["run"] + [f"B{b} {SHORT.get(m, m)}" for b, m in cols]
        cells, any_nc = [], False
        for lab in vals.index:
            row = [lab]
            for c in cols:
                v = vals.loc[lab, c]
                if np.isnan(v):
                    row.append("—")
                else:
                    s = VAL_FMT.get(c[1], "{:.4g}").format(v)
                    if noncomp.loc[lab, c]:
                        s, any_nc = s + " *", True
                    row.append(s)
            cells.append(row)
        tb = ax.table(cellText=cells, colLabels=heads, cellLoc="center", loc="upper left",
                      colWidths=[0.16] + [0.84 / len(cols)] * len(cols),
                      bbox=[0, 0.12, 1, 0.88])
        tb.auto_set_font_size(False)
        tb.set_fontsize(9 if len(cols) <= 12 else 6.5)
        for (r, c), cell in tb.get_celld().items():
            cell.set_edgecolor("0.8")
            if r == 0:
                cell.set_facecolor("#e8e8e8")
                cell.set_text_props(fontweight="bold")
                continue
            lab = vals.index[r - 1]
            if c == 0:
                cell.set_facecolor(self.colors[lab])
                cell.set_text_props(color="white", fontweight="bold")
                continue
            key = cols[c - 1]
            if best.loc[lab, key]:
                cell.set_facecolor("#c8e6c9")
                cell.set_text_props(fontweight="bold")
            elif noncomp.loc[lab, key]:
                cell.set_text_props(color="0.5")
        if any_nc:
            ax.text(0, 0.0, "* tidak sebanding (phase akhir berbeda, atau start/true model berbeda)",
                    fontsize=7, color="0.4", transform=ax.transAxes)

    # ------------------------------------------------- komparasi model
    def _final_model(self, lab, band=None):
        p = self.runs[lab]
        ids = sorted(int(k[4:]) for k in p.files["models"] if k.startswith("band"))
        if band is None:
            return p.get_model(f"band{ids[-1]}") if ids else None
        return p.get_model(f"band{band}") if f"band{band}" in p.files["models"] else None

    def _panels(self, band, include_start, include_true):
        ref, panels = self._ref, []
        if include_start and "start" in ref.files["models"]:
            panels.append(("start", ref.get_model("start")))
        for lab in self.runs:
            m = self._final_model(lab, band)
            if m is not None:
                panels.append((f"{lab} ({m.name})", m))
        if include_true and "true" in ref.files["models"]:
            panels.append(("true", ref.get_model("true")))
        shapes = {(m.shape, m.h) for _, m in panels}
        if len(shapes) > 1:
            raise ValueError(f"Grid model berbeda antar run: {shapes}. Komparasi model dibatalkan.")
        return panels

    def _vlim(self, panels, vlim):
        if vlim is None:
            return None
        if isinstance(vlim, (tuple, list)):
            return tuple(vlim)
        if vlim == "shared":
            return min(m.data.min() for _, m in panels), max(m.data.max() for _, m in panels)
        if vlim == "true":
            d = self._ref.get_model("true").data
            return d.min(), d.max()
        if vlim == "bounds":
            b = self._ref.config.get("optimizer.bounds")
            if b is None:
                raise ValueError("optimizer.bounds tidak ada di job.toml")
            return tuple(b)
        raise ValueError(f"vlim tidak dikenal: {vlim!r}")

    def plot_model_comparison(self, band=None, include_start=True, include_true=True,
                              vlim="shared", depth=True, units="km", cmap="turbo",
                              show_sources=False, show_receivers=False):
        """Model akhir tiap run (band=None -> band terakhir tiap run) bertumpuk.
        vlim: 'shared' | None | 'true' | 'bounds' | (a, b)."""
        panels = self._panels(band, include_start, include_true)
        lim = self._vlim(panels, vlim)
        ref = self._ref
        fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.6 * len(panels) + 0.5),
                                 layout="constrained", squeeze=False, sharex=True, sharey=True)
        kw = dict(cmap=cmap)
        if lim:
            kw.update(vmin=lim[0], vmax=lim[1])
        for ax, (t, m) in zip(axes[:, 0], panels):
            im = ref._show(ax, m.data, m, depth, units, **kw)
            ax.set_title(t, fontsize=10, loc="left")
            if show_sources or show_receivers:
                ref._draw_acq(ax, m, depth, units, show_sources, show_receivers)
            if lim is None:
                fig.colorbar(im, ax=ax, label="Vp (m/s)", pad=0.01, fraction=0.025)
        if lim is not None:
            fig.colorbar(im, ax=axes[:, 0], label="Vp (m/s)", pad=0.01, fraction=0.02)
        return fig, axes[:, 0]

    def plot_model_error(self, band=None, mode="abs", include_start=True, vlim=None,
                         depth=True, units="km", cmap="seismic"):
        """Selisih tiap run terhadap vp_true, skala simetris yang sama.
        vlim: None (otomatis) atau angka (batas simetris)."""
        panels = [p for p in self._panels(band, include_start, False)]
        true = self._ref.get_model("true")
        diffs = []
        for t, m in panels:
            d = m.data - true.data
            diffs.append(100 * d / true.data if mode == "rel" else d)
        vmax = abs(vlim) if vlim is not None else max(np.abs(d).max() for d in diffs)
        fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.6 * len(panels) + 0.5),
                                 layout="constrained", squeeze=False, sharex=True, sharey=True)
        for ax, (t, m), d in zip(axes[:, 0], panels, diffs):
            im = self._ref._show(ax, d, true, depth, units, cmap=cmap, vmin=-vmax, vmax=vmax)
            ax.set_title(f"{t} - true", fontsize=10, loc="left")
        fig.colorbar(im, ax=axes[:, 0], pad=0.01, fraction=0.02,
                     label="Error (%)" if mode == "rel" else "Error (m/s)")
        return fig, axes[:, 0]

    def plot_profile(self, x, band=None, depth=True, units="km", include_start=True,
                     include_true=True, figsize=None):
        """Profil vertikal Vp pada posisi x (dalam METER; skalar atau list)."""
        xs = [x] if np.isscalar(x) else list(x)
        panels = self._panels(band, False, False)
        ref = self._ref
        true = ref.get_model("true") if "true" in ref.files["models"] else None
        start = ref.get_model("start") if "start" in ref.files["models"] else None
        s = {"km": 1e-3, "m": 1.0}[units]
        fig, axes = plt.subplots(1, len(xs), figsize=figsize or (3.6 * len(xs) + 1, 5),
                                 sharey=True, layout="constrained", squeeze=False)
        for ax, xv in zip(axes[0], xs):
            def col(m):
                ix = int(np.clip(round((xv - m.origin["x"]) / m.h), 0, m.shape[1] - 1))
                nz = m.shape[0]
                yy = (nz - 1 - np.arange(nz)) * m.h if depth else m.origin["z"] + np.arange(nz) * m.h
                return m.data[:, ix], yy * s, ix * m.h + m.origin["x"]
            if include_start and start is not None:
                v, y, _ = col(start)
                ax.plot(v, y, color="0.5", ls="--", lw=1.2, label="start")
            if include_true and true is not None:
                v, y, _ = col(true)
                ax.plot(v, y, color="k", lw=1.5, label="true")
            for (t, m), lab in zip(panels, self.runs):
                v, y, xr = col(m)
                ax.plot(v, y, color=self.colors[lab], lw=1.5, label=t)
            ax.set_title(f"x = {xr * s:g} {units}", fontsize=10)
            ax.set_xlabel("Vp (m/s)")
            ax.grid(True, alpha=0.3)
        axes[0, 0].set_ylabel(f"{'Kedalaman' if depth else 'z'} ({units})")
        if depth:
            axes[0, 0].invert_yaxis()
        axes[0, -1].legend(fontsize=8, loc="best")
        return fig, axes[0]
