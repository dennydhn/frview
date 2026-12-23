# frview

**frview** adalah perangkat bantu berbasis Python untuk mengorganisasi, memverifikasi, memvisualisasikan, dan membandingkan hasil pemodelan serta inversi *Full Waveform Inversion* (FWI) lintas pita frekuensi (*frequency bands*) dan lintas eksperimen (*runs*).

Program ini membaca konfigurasi `job.toml`, array model 2D (`.npy` beserta metadata `.json`), serta log konvergensi inversi (`log_band*.csv`).

---

## Daftar Isi

1. [Arsitektur Program](#1-arsitektur-program)
2. [Instalasi & Persiapan Lingkungan](#2-instalasi--persiapan-lingkungan)
3. [Struktur Folder Data](#3-struktur-folder-data)
4. [Referensi Modul `fwi_project.py`](#4-referensi-modul-fwi_projectpy)
5. [Referensi Modul `fwi_comparison.py`](#5-referensi-modul-fwi_comparisonpy)
6. [Metadata Konfigurasi (`config_meta.json`)](#6-metadata-konfigurasi-config_metajson)
7. [Panduan Cepat (Quick Start)](#7-panduan-cepat-quick-start)
8. [Penyesuaian Tampilan & Pemecahan Masalah](#8-penyesuaian-tampilan--pemecahan-masalah)

---

## 1. Arsitektur Program

Arsitektur **frview** dipisahkan menjadi tiga berkas utama agar logika pemrosesan tetap bersih dan metadata parameter mudah diperbarui tanpa mengubah kode program:

| Berkas | Kelas / Komponen | Peran dan Tanggung Jawab |
| :--- | :--- | :--- |
| `fwi_project.py` | `Config`, `Model`, `FWIProject` | Mengelola satu folder hasil *run* FWI: memindai berkas, membaca `job.toml`, memuat model 2D dan log, memverifikasi metrik `model_error` serta `corr`, dan membuat grafik model maupun konvergensi per band. |
| `fwi_comparison.py` | `ConfigDiff`, `FWIComparison` | Membandingkan beberapa `FWIProject` secara berdampingan. Meratakan konfigurasi untuk mengekstrak perbedaan parameter, menilai kesebandingan antar *run*, menyorot nilai akhir terbaik, serta membuat plot komparasi model, error, dan profil vertikal. |
| `config_meta.json` | `misfit_unit`, `misfit_meaning`, `config_unit`, `config_meaning` | Sumber kebenaran tunggal (*single source of truth*) untuk satuan (`unit`) dan penjelasan (`meaning`) parameter konfigurasi `job.toml` dan `[misfit]` yang ditampilkan pada tabel ringkasan maupun tabel komparasi. |

---

## 2. Instalasi & Persiapan Lingkungan

- **Python**: Disarankan Python ≥ 3.11 (menggunakan `tomllib` bawaan; pada Python < 3.11 akan otomatis menggunakan `tomli`).
- **Dependensi**:

```bash
pip install numpy pandas matplotlib
# Jika menggunakan Python < 3.11:
pip install tomli
```

Tempatkan `fwi_project.py`, `fwi_comparison.py`, dan `config_meta.json` pada direktori kerja yang sama atau di dalam `PYTHONPATH`. Pastikan nama modul sesuai dengan pernyataan impor pada `fwi_comparison.py`:

```python
from fwi_project import CONFIG_UNIT, FWIProject, MISFIT_UNIT
```

---

## 3. Struktur Folder Data

Setiap folder eksperimen FWI yang dibuka melalui `FWIProject(path, param="vp")` harus mengikuti pola penamaan berikut agar dapat terdeteksi otomatis oleh `scan()`:

```text
nama_folder_run/
├── job.toml                  # Konfigurasi job FWI (opsional, direkomendasikan)
├── vp_start.npy              # Array 2D model awal (nz, nx), baris 0 = dasar (z naik)
├── vp_start.json             # Metadata model awal (h_m, axes, origin_m)
├── vp_true.npy / .json       # Model referensi sebenarnya (jika tersedia)
├── vp_band1.npy / .json      # Hasil inversi band 1
├── vp_band2.npy / .json      # Hasil inversi band 2 (dan seterusnya)
├── log_band1.csv             # Log iterasi band 1
└── log_band2.csv             # Log iterasi band 2 (dan seterusnya)
```

> **Catatan Format Metadata & Log:**
> - Jika kunci `h_m` tidak tersedia di berkas `.json` model, **frview** akan otomatis mengambil nilai spasi grid dari `grid.h` pada `job.toml`.
> - Pada berkas `log_band*.csv`, kolom `iter` wajib ada, sedangkan kolom `phase` opsional (bila tidak ada akan diberi nilai `"all"`).
> - Metrik umum yang didukung secara otomatis meliputi `misfit`, `model_error`, `corr`, `sims_per_shot`, dan `skip_fraction`.

---

## 4. Referensi Modul `fwi_project.py`

### Kelas Pendukung: `Config` dan `Model`

- **`Config(raw)` / `Config.from_file(path)`**: Membungkus isi `job.toml` secara fleksibel tanpa mengasumsikan kunci tertentu selalu tersedia.
  - `cfg.get("optimizer.bounds", default=None)` — akses kunci bertitik.
  - `cfg.section("misfit")` — mengambil satu blok tabel.
  - `cfg.bands` — daftar tuple `(fmin, fmax, niter)`.
- **`Model(name, data, meta)`**: Menyimpan array 2D berdimensi `(nz, nx)` beserta metadata spasi grid (`h`, `shape`, `origin`, `x_max`, `z_max`).

### Kelas Utama: `FWIProject`

Inisialisasi:

```python
proj = FWIProject("path/ke/folder_run", param="vp")
```

Parameter `param` dapat diubah jika ingin membaca jenis model lain selain `vp` (misalnya `"vs"` atau `"rho"`).

| Metode / Properti | Fungsi & Parameter Utama |
| :--- | :--- |
| `scan()` | Memindai ulang folder proyek untuk mendeteksi berkas model, log, dan `job.toml` tanpa langsung memuat isinya ke memori. |
| `info()` | Mencetak ringkasan folder, daftar model, grid, misfit, optimizer, kedalaman air, daftar band, serta baris terakhir log tiap band. |
| `get_model(name)` | Memuat dan menyimpan di *cache* model `'start'`, `'true'`, atau `'bandN'` (dapat juga menerima bilangan bulat seperti `1`). |
| `log` / `get_log(band=None)` | Menggabungkan seluruh `log_band*.csv` menjadi satu `pandas.DataFrame` dengan tambahan kolom `band` dan `iter_global`. |
| `compute_model_error(name, mask="auto")` | Menghitung ulang rasio galat model $\|v - v_{\text{true}}\| / \|v_{\text{start}} - v_{\text{true}}\|$ pada sel terpilih (`"auto"` mengecualikan lapisan air di atas `model.water_depth`). |
| `compute_corr(name, mask="auto")` | Menghitung ulang korelasi Pearson $\text{corr}(v - v_{\text{start}}, v_{\text{true}} - v_{\text{start}})$ terhadap model sebenarnya. |
| `verify_log(mask="auto")` | Membandingkan nilai akhir `model_error` dan `corr` di log CSV dengan hasil perhitungan ulang langsung dari berkas `.npy`. |
| `misfit_params(band)` | Menyelesaikan parameter `[misfit]` efektif untuk satu band (nilai skalar, *list* sepanjang jumlah band, dan *override* sub-tabel `[misfit.bandN]`). |
| `misfit_table(bands=None, zero_as_off=True)` | Menghasilkan `DataFrame` berisi `parameter \| unit \| band 1..N \| meaning` khusus untuk bagian `[misfit]`. |
| `config_table(params="misfit", bands=None, zero_as_off=True, show_meaning=None)` | Menghasilkan tabel parameter terpilih dari `job.toml`. `params` menerima nama *section* (`'optimizer'`), kunci persis (`'grid.h'`), pola *wildcard* (`'misfit.switch_*'`), `'all'`, atau daftar campuran. |

### Metode Visualisasi pada `FWIProject`

| Metode Plot | Deskripsi & Opsi Penting |
| :--- | :--- |
| `plot_model(name="true", ...)` | Menampilkan satu penampang model 2D. Opsi: `depth=True`, `units="km"\|"m"`, `show_sources`, `show_receivers`, `vlim` (`None`, `'shared'`, `'true'`, `'start'`, `'bounds'`, atau `(min, max)`). |
| `plot_model_comparison(names=None, vlim="shared", ncols=1)` | Menampilkan perbandingan bertumpuk atau berjajar antar model (`start`, `band1..N`, `true`) dengan opsi satu *colorbar* bersama. |
| `plot_model_error(names=None, mode="abs", vlim=None)` | Menampilkan selisih model terhadap `vp_true` dengan skala warna divergen (`seismic`) simetris di sekitar nol. `mode="abs"` (m/s) atau `mode="rel"` (%). |
| `plot_update(name, ...)` | Membandingkan pembaruan model aktual ($v - v_{\text{start}}$) dengan pembaruan yang diharapkan ($v_{\text{true}} - v_{\text{start}}$) pada skala simetris yang sama. |
| `plot_misfit(band=None, xaxis="global", normalize=False, connect="faint")` | Plot kurva misfit pada skala logaritmik. `xaxis="global"` menyambungkan iterasi lintas band dengan *shading* fase; `"local"` menumpuk kurva tiap band. |
| `plot_log_metrics(band=None, metrics=None, normalize=True)` | Panel bertumpuk untuk beberapa metrik sekaligus. Iterasi dengan `corr < 0` atau `model_error > 1` otomatis disorot dengan area merah. |
| `plot_band_summary(table_params="misfit", show_table=True, show_thresholds=True, annotate=True)` | Ringkasan menyeluruh dalam satu gambar: tabel parameter konfigurasi di bagian atas, diikuti grid metrik × band lengkap dengan garis `switch` dan ambang `skip_fraction`. |

---

## 5. Referensi Modul `fwi_comparison.py`

### Inisialisasi & Konfigurasi Perbandingan

```python
from fwi_comparison import FWIComparison

cmp = FWIComparison({
    "Baseline": "runs/fwi_l2",
    "EnvAuto":  "runs/fwi_env_auto",
    "Smoothed": "runs/fwi_smooth",
})
```

Argumen `runs` dapat berupa *dictionary* `{label: path_atau_FWIProject}` maupun *list*. Jika lebih dari 6 *run* dimasukkan, program akan menampilkan peringatan kepadatan grafik; gunakan `cmp.subset(["Baseline", "EnvAuto"])` untuk memilih sebagian *run*.

### Analisis Perbedaan Konfigurasi (`ConfigDiff`)

- `cmp.diff_config(ignore=DEFAULT_IGNORE, show_paths=False, per_band_sections=("misfit",))` — mengembalikan `DataFrame` yang hanya menampilkan parameter `job.toml` yang berbeda antar *run* lengkap dengan satuan dari `config_meta.json`.
- `cmp.common_config(sections="all")` — mengembalikan *dictionary* parameter yang bernilai sama di semua *run*.
- `cmp.models_consistent()` — memeriksa apakah `vp_start` dan `vp_true` identik di seluruh *run*. Jika berbeda, sorotan "terbaik" untuk `model_error` dan `corr` dinonaktifkan otomatis.

### Evaluasi Nilai Akhir & Visualisasi Komparasi

| Metode | Keluaran & Perilaku |
| :--- | :--- |
| `final_table(bands=None, metrics=None)` | `DataFrame` MultiIndex berisi nilai iterasi terakhir tiap *run* per band. |
| `best(bands=None, metrics=None)` | Mask boolean untuk nilai terbaik per kolom (`model_error` minimum, `corr` maksimum, `misfit` minimum) hanya bila kondisi kesebandingan terpenuhi. |
| `summary(metrics=("model_error", "corr"))` | Mencetak label *run* terbaik pada setiap band langsung ke konsol. |
| `compare_final_metrics(mask="auto")` | Menjalankan `verify_log()` pada seluruh *run* dan menggabungkan hasilnya dalam satu tabel verifikasi. |
| `plot_comparison(...)` | Gambar komparasi lengkap: tabel parameter yang berbeda (atas), teks parameter yang sama, grid kurva metrik × band (tengah) dengan penanda fase unik dan garis ambang `switch_rel`, serta tabel nilai akhir (bawah) dengan sel hijau untuk pemenang. |
| `plot_model_comparison(band=None, vlim="shared")` | Menumpuk model akhir tiap *run* (beserta `start` dan `true` opsional). Validasi ukuran grid dan spasi `h` dilakukan otomatis. |
| `plot_model_error(band=None, mode="abs")` | Membandingkan peta galat terhadap `vp_true` antar *run* dengan skala simetris yang sama. |
| `plot_profile(x, band=None, depth=True)` | Memplot profil kecepatan vertikal 1D pada satu atau beberapa posisi horizontal `x` (dalam meter) untuk membandingkan kecocokan terhadap `start` dan `true`. |

---

## 6. Metadata Konfigurasi (`config_meta.json`)

Berkas `config_meta.json` dimuat otomatis saat `fwi_project.py` diimpor menggunakan `Path(__file__).with_name("config_meta.json")`. Seluruh kunci diratakan menggunakan format bertitik agar cocok langsung dengan keluaran `_flat_config()`:

- `misfit_unit` (7 entri) & `misfit_meaning` (10 entri): Satuan dan penjelasan khusus parameter `[misfit]` seperti `type`, `maxlag_s`, `switch_rel`, `switch_abs`, `stall`, `switch_near`, `rise`, `switch_after`, dan `normalize_by`.
- `config_unit` (101 entri): Satuan fisis untuk seluruh parameter `job.toml` termasuk sub-kunci bersarang seperti `wavelet.f0` (`Hz`), `preconditioning.smoothing.lateral` (`fraction of λ_min`), `synth.wavelet.phase_deg` (`deg`), dan `optimizer.bounds` (`m/s`).
- `config_meaning` (261 entri): Deskripsi ringkas seluruh parameter di `grid`, `model`, `start`, `mesh`, `time`, `boundaries`, `acquisition`, `data`, `synth`, `conditioning`, `source`, `image`, `focus`, `noise`, `inversion`, `wri`, `regularization`, `preconditioning`, `optimizer`, `checkpoint`, `gradtest`, `output`, `gpu`, dan `parallel`.

> **Menambah Parameter Baru:** Jika konfigurasi `job.toml` memiliki parameter baru berbentuk sub-tabel (misalnya `[bagian.sub]`), cukup tambahkan entri bertitik lengkap `"bagian.sub.kunci": "satuan"` ke `config_meta.json` tanpa perlu mengubah kode Python.

---

## 7. Panduan Cepat (Quick Start)

```python
import matplotlib.pyplot as plt
from fwi_project import FWIProject
from fwi_comparison import FWIComparison

# 1. Inspeksi satu run FWI
proj = FWIProject("hasil/run_01", param="vp")
proj.info()
print(proj.verify_log())  # cek konsistensi metrik log vs .npy

# Plot ringkasan performa dengan tabel parameter terpilih
fig1 = proj.plot_band_summary(
    table_params=[
        "optimizer.type", "optimizer.bounds", "optimizer.maxrel",
        "optimizer.maxtime_per_job", "misfit.type",
        "preconditioning.type", "preconditioning.smoothing.*",
        "synth.per_band", "synth.wavelet.*",
    ]
)
fig1.savefig("summary_run_01.png", dpi=200)

# Plot model akhir dan selisihnya terhadap model referensi
proj.plot_model_comparison(vlim="shared", show_sources=True, show_receivers=True)
proj.plot_model_error(mode="rel")
proj.plot_update("band3")

# 2. Komparasi beberapa run FWI
cmp = FWIComparison({
    "Run A (L2)":       "hasil/run_01",
    "Run B (Envelope)": "hasil/run_02",
    "Run C (EnvAuto)":  "hasil/run_03",
})
print(cmp.diff_config())
cmp.summary()

fig2 = cmp.plot_comparison(normalize="band", title="Perbandingan Strategi Misfit")
fig2.savefig("comparison_all.png", dpi=200)

cmp.plot_model_comparison(vlim="true")
cmp.plot_profile(x=[4000, 8000, 12000])
plt.show()
```

---

## 8. Penyesuaian Tampilan & Pemecahan Masalah

| Kendala / Kebutuhan | Solusi / Bagian yang Disesuaikan |
| :--- | :--- |
| Satuan atau deskripsi parameter tampil `–` / kosong di tabel | Pastikan kunci di `config_meta.json` ditulis dalam format bertitik lengkap (misalnya `synth.wavelet.f0`, bukan hanya `synth.wavelet`) dan berkas berada di folder yang sama dengan `fwi_project.py`. |
| Teks nilai di kolom band terpotong atau kolom `unit` terlalu lebar | Ubah rasio `widths` pada `plot_band_summary()` di `fwi_project.py` (saat ini `[0.22, 0.08] + [0.10] * nb + [0.40]` untuk urutan `[parameter, unit, band 1..N, meaning]`). |
| Tanda bintang (`*`) pada tabel akhir `plot_comparison()` | Menunjukkan nilai tidak sebanding antar *run* (fase akhir berbeda untuk `misfit`, atau `vp_start` / `vp_true` berbeda untuk `model_error` dan `corr`). |
| `ValueError: Grid model berbeda antar run` | Metode komparasi spasial (`plot_model_comparison`, `plot_model_error`, `plot_profile`) mensyaratkan bentuk array dan spasi grid `h` yang identik di semua *run*. |
| Ingin menambah warna fase atau gaya metrik baru | Perluas dictionary `PHASE_COLORS` atau `METRIC_STYLE` di bagian atas `fwi_project.py`. |
