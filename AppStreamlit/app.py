"""
Showcase ResNet1D (resnet1d_wang) - klasifikasi 5 superclass PTB-XL.
Input : rekaman WFDB (.hea + .dat), misalnya dari PTB Diagnostic ECG Database 1.0.0.
Jalankan: streamlit run app.py
"""
import tempfile
from math import gcd
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import wfdb
from scipy.signal import resample_poly

MODEL_PATH = Path(__file__).parent / "resnet1d_superdiag.pt"
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS_MODEL = 100   # model dilatih dengan PTB-XL records100 (100 Hz)

NAMES = {"NORM": "Normal ECG", "MI": "Myocardial Infarction", "STTC": "ST/T Change",
         "CD": "Conduction Disturbance", "HYP": "Hypertrophy"}
# Diagnosis PTB Diagnostic ("Reason for admission") -> superclass PTB-XL (hanya untuk pembanding)
PTB_TO_SUPER = {"Myocardial infarction": "MI", "Healthy control": "NORM",
                "Myocardial hypertrophy": "HYP", "Bundle branch block": "CD"}


# ---------------------------------------------------------------- Model (sama dengan notebook)
class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(c_in, c_out, 5, stride, padding=2, bias=False), nn.BatchNorm1d(c_out), nn.ReLU(),
            nn.Conv1d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm1d(c_out))
        if stride == 1 and c_in == c_out: self.shortcut = nn.Identity()
        else: self.shortcut = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm1d(c_out))

    def forward(self, x): return torch.relu(self.conv(x) + self.shortcut(x))


class ResNet1D(nn.Module):
    def __init__(self, n_classes, stem=64, chans=(128, 256, 512)):   # stem = filter conv awal; chans = 3 ResBlock
        super().__init__()
        c1, c2, c3 = chans
        self.features = nn.Sequential(
            nn.Conv1d(12, stem, 7, padding=3, bias=False), nn.BatchNorm1d(stem), nn.ReLU(),
            ResBlock(stem, c1, 1), ResBlock(c1, c2, 2), ResBlock(c2, c3, 2))
        self.head = nn.Sequential(
            nn.BatchNorm1d(2 * c3), nn.Dropout(0.25), nn.Linear(2 * c3, 128), nn.ReLU(),   # 2*c3 = hasil concat pooling (max+mean)
            nn.BatchNorm1d(128), nn.Dropout(0.5), nn.Linear(128, n_classes))

    def forward(self, x):
        x = self.features(x)
        x = torch.cat([x.amax(-1), x.mean(-1)], dim=1)
        return self.head(x)


@st.cache_resource
def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    # ukuran filter dibaca langsung dari checkpoint -> mendukung .pt lama (64/128/256) & baru (128/256/512)
    stem = sd["features.0.weight"].shape[0]               # conv awal
    chans = (sd["features.3.conv.0.weight"].shape[0],     # ResBlock 1
             sd["features.4.conv.0.weight"].shape[0],     # ResBlock 2
             sd["features.5.conv.0.weight"].shape[0])     # ResBlock 3
    model = ResNet1D(len(ckpt["classes"]), stem, chans)
    model.load_state_dict(sd)
    return model.eval(), ckpt, chans


# ---------------------------------------------------------------- Membaca rekaman WFDB
def read_ecg(hea_text, dat_bytes):
    """hea_text: isi file .hea | dat_bytes: isi file .dat.
    Baris komentar '#' (diagnosis, data pasien) dibuang sebelum sinyal dibaca."""
    lines = hea_text.splitlines()
    comments = [l.lstrip("#").strip() for l in lines if l.startswith("#")]
    spec = [l for l in lines if l.strip() and not l.startswith("#")]
    rec = spec[0].split()[0]

    # nama file .dat yang dirujuk header untuk 12 lead standar (.xyz pada PTB tidak dibutuhkan)
    dat_name = next(l.split()[0] for l in spec[1:] if l.split()[-1].upper() in LEADS)

    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, rec + ".hea").write_text("\n".join(spec) + "\n")
        Path(tmp, dat_name).write_bytes(dat_bytes)
        names = {n.upper(): n for n in wfdb.rdheader(f"{tmp}/{rec}").sig_name}   # 'i' -> 'I'
        missing = [l for l in LEADS if l not in names]
        if missing:
            raise ValueError(f"Lead tidak ditemukan: {missing}")
        sig, info = wfdb.rdsamp(f"{tmp}/{rec}", channel_names=[names[l] for l in LEADS])
    return rec, sig, int(round(info["fs"])), "\n".join(spec), comments


def to_100hz(sig, fs):
    g = gcd(fs, FS_MODEL)
    return resample_poly(sig, FS_MODEL // g, fs // g, axis=0) if fs != FS_MODEL else sig


@torch.no_grad()
def predict_10s(model, x, window):
    """Satu segmen 10 dtk, persis seperti evaluasi paper:
    jendela 2,5 dtk dengan overlap 50%, lalu MAX tiap kelas atas semua jendela."""
    starts = np.arange(0, x.shape[1] - window + 1, window // 2)
    batch = torch.tensor(np.stack([x[:, s:s + window] for s in starts]))
    return torch.sigmoid(model(batch)).numpy().max(0)


def predict(model, sig100, mean, std, window):
    """Rekaman dipotong per 10 dtk (= panjang data latihan PTB-XL).
    Hasil akhir = rata-rata probabilitas semua segmen."""
    x = ((sig100 - mean) / std).T.astype("float32")       # (12, n)
    seg = 10 * FS_MODEL
    starts = range(0, max(x.shape[1] - seg, 0) + 1, seg)
    per_segment = np.stack([predict_10s(model, x[:, s:s + seg], window) for s in starts])
    return per_segment.mean(0), per_segment


def plot_ecg(sig100, start):
    seg = sig100[int(start * FS_MODEL): int((start + 10) * FS_MODEL)]
    t = start + np.arange(len(seg)) / FS_MODEL
    fig, axes = plt.subplots(6, 2, figsize=(13, 9), sharex=True)
    for i, ax in enumerate(axes.T.ravel()):               # kolom kiri I..aVF, kanan V1..V6
        ax.plot(t, seg[:, i], lw=0.8, color="black")
        ax.set_ylabel(LEADS[i], rotation=0, labelpad=18)
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("detik"); axes[-1, 1].set_xlabel("detik")
    fig.tight_layout()
    return fig


# ================================================================ Tampilan
st.set_page_config(page_title="ECG ResNet1D", layout="wide")
st.title("Klasifikasi EKG 12-Lead dengan ResNet1D")
st.caption("Model dilatih pada PTB-XL (100 Hz, 5 superclass). Input: rekaman WFDB (.hea + .dat).")

model, ckpt, chans = load_model()
CLASSES, WINDOW = ckpt["classes"], ckpt["window"]

with st.sidebar:
    st.header("Model")
    st.write(f"**Arsitektur:** resnet1d_wang ({chans[0]}/{chans[1]}/{chans[2]} filter)")
    st.write(f"**Epoch terbaik:** {ckpt.get('best_epoch', '-')}")
    st.write(f"**Val macro AUC:** {ckpt.get('val_auc', float('nan')):.4f}")
    threshold = st.slider("Ambang keputusan", 0.05, 0.95, 0.50, 0.05)


# ---- 1. Upload rekaman
files = st.file_uploader("Upload file .hea dan .dat dari rekaman yang sama (file .xyz boleh ikut, akan diabaikan)",
                         type=["hea", "dat", "xyz"], accept_multiple_files=True)
hea = [f for f in files if f.name.lower().endswith(".hea")]
dat = [f for f in files if f.name.lower().endswith(".dat")]
if len(hea) != 1 or len(dat) != 1:
    st.info("Upload tepat **satu** file `.hea` dan **satu** file `.dat`.")
    st.stop()
if Path(hea[0].name).stem != Path(dat[0].name).stem:
    st.error(f"Nama file tidak cocok: {hea[0].name} dan {dat[0].name} bukan rekaman yang sama.")
    st.stop()

try:
    rec, sig, fs, header, comments = read_ecg(hea[0].getvalue().decode(), dat[0].getvalue())
except Exception as e:
    st.error(f"Gagal membaca rekaman: {e}")
    st.stop()

sig100 = to_100hz(sig, fs)
if len(sig100) < WINDOW:
    st.error(f"Rekaman terlalu pendek (minimal {WINDOW / FS_MODEL} detik).")
    st.stop()

# ---- 2. Info rekaman
st.subheader(f"Rekaman: {rec}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Sampling rate asli", f"{fs} Hz")
c2.metric("Durasi", f"{len(sig) / fs:.1f} dtk")
c3.metric("Bentuk asli", f"{sig.shape[0]} × 12")
c4.metric("Input model (100 Hz)", f"{sig100.shape[0]} × 12")
with st.expander("Header yang dipakai (baris komentar # sudah dibuang)"):
    st.code(header, language="text")

# ---- 3. Sinyal
st.subheader("Sinyal EKG (setelah resample ke 100 Hz, mV)")
dur = len(sig100) / FS_MODEL
start = st.slider("Mulai dari detik", 0.0, max(dur - 10, 0.0), 0.0, 0.5) if dur > 10 else 0.0
st.pyplot(plot_ecg(sig100, start))

# ---- 4. Prediksi
final, per_segment = predict(model, sig100, ckpt["mean"], ckpt["std"], WINDOW)
st.subheader("Hasil prediksi")
result = pd.DataFrame({"Kelas": CLASSES, "Keterangan": [NAMES[c] for c in CLASSES], "Probabilitas": final})
result["Terdeteksi"] = np.where(result.Probabilitas >= threshold, "✅ ya", "—")
st.dataframe(result.sort_values("Probabilitas", ascending=False), hide_index=True, width="stretch",
             column_config={"Probabilitas": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1)})
detected = [c for c, p in zip(CLASSES, final) if p >= threshold]
st.write("**Kesimpulan model:** " + (", ".join(detected) if detected else "tidak ada kelas di atas ambang"))
st.caption(f"Multi-label: tiap kelas dinilai terpisah (sigmoid). Rekaman dipotong menjadi {len(per_segment)} "
           "segmen 10 detik; tiap segmen diprediksi seperti di paper (jendela 2,5 dtk, overlap 50%, MAX), "
           "lalu probabilitas dirata-rata antar segmen.")

if len(per_segment) > 1:
    with st.expander("Probabilitas per segmen 10 detik"):
        table = pd.DataFrame(per_segment, columns=CLASSES).round(3)
        table.index = [f"{10 * i}–{10 * (i + 1)} dtk" for i in range(len(table))]
        st.dataframe(table.style.background_gradient(cmap="Reds", vmin=0, vmax=1).format("{:.3f}"), width="stretch")

# ---- 5. Pembanding (tidak dipakai model)
st.subheader("Pembanding")
if st.checkbox("Tampilkan diagnosis asli dari header (tidak dipakai oleh model)"):
    info = dict(c.split(": ", 1) for c in comments if ": " in c)
    reason = info.get("Reason for admission")
    if reason:
        st.write(f"**Reason for admission:** {reason} → superclass: "
                 f"**{PTB_TO_SUPER.get(reason, 'tidak ada padanan di 5 superclass')}**")
        st.caption("Catatan: label PTB adalah diagnosis pasien saat masuk RS, bukan pembacaan per EKG.")
    else:
        st.write("Header tidak memuat diagnosis (misalnya file PTB-XL, labelnya ada di ptbxl_database.csv).")
