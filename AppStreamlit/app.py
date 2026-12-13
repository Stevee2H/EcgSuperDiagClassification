"""
Showcase ResNet1D (resnet1d_wang) - klasifikasi 5 superclass PTB-XL.
Input : rekaman WFDB (.hea + .dat), misalnya dari PTB Diagnostic ECG Database 1.0.0.
Jalankan: streamlit run app.py
"""

import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
import wfdb
from matplotlib.colors import LinearSegmentedColormap
from plotly.subplots import make_subplots
from scipy.signal import resample_poly

# ---------------------------------------------------------------- Konfigurasi & Palet Warna
MODEL_PATH = Path(__file__).parent / "resnet1d_superdiag.pt"
SAMPLES_DIR = Path(__file__).parent / "SamplesFile"
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS_MODEL = 100

# Palet 3 warna utama: Soft Sand, Mocha Green, Watermelon Pink
SAND = "#F0E5DB"
SAND_LIGHT = "#FAF5F0"
MOCHA = "#474329"
PINK = "#FC75B4"

CLASS_INFO = {
    "NORM": ("Normal", "Sinyal EKG terlihat normal."),
    "MI": (
        "Serangan Jantung (MI)",
        "Ada tanda kerusakan atau infark pada otot jantung.",
    ),
    "STTC": ("Perubahan ST/T", "Ada perubahan bentuk pada gelombang ST atau T."),
    "CD": (
        "Gangguan Konduksi (CD)",
        "Aliran listrik jantung terhambat (mis. Bundle Branch Block).",
    ),
    "HYP": (
        "Penebalan Jantung (HYP)",
        "Dinding otot jantung tampak menebal atau membesar.",
    ),
}
PTB_TO_SUPER = {
    "Myocardial infarction": "MI",
    "Healthy control": "NORM",
    "Myocardial hypertrophy": "HYP",
    "Bundle branch block": "CD",
}


def apply_theme():
    """Terapkan font Poppins, kontras teks tajam, dan palet Soft Sand / Mocha Green / Watermelon Pink."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
        html, body, [class*="css"] {{
            font-family: 'Poppins', sans-serif !important;
            color: #242214;
        }}
        .stApp {{ background-color: {SAND}; }}
        .block-container {{ padding: 4.5rem 3rem 3rem 3rem !important; }}
        [data-testid="stSidebar"] {{ background-color: #E7D9CA; border-right: 1px solid #D3C1AF; }}
        h1, h2, h3 {{ color: #1E1C10 !important; font-weight: 700 !important; letter-spacing: -0.02em; }}
        p, label {{ color: #242214 !important; }}
        [data-testid="stCaptionContainer"], .stCaption {{ opacity: 1 !important; color: {MOCHA} !important; }}
        code {{ background: #FFFFFF !important; color: #1E1C10 !important; padding: 2px 6px; border-radius: 6px; }}
        [data-testid="stMetric"] {{
            background: #FFFFFF;
            border: 1px solid #DDD0C3;
            border-radius: 14px;
            padding: 14px 18px;
            box-shadow: 0 1px 3px rgba(36, 34, 20, 0.05);
        }}
        [data-testid="stMetricLabel"] p {{ color: {MOCHA} !important; font-weight: 500; }}
        [data-testid="stMetricValue"] {{ color: #1E1C10 !important; font-weight: 700; }}
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
            background: rgba(71, 67, 41, 0.09);
            padding: 6px !important;
            border-radius: 12px;
            gap: 6px !important;
            width: fit-content;
            border-bottom: none !important;
        }}
        div[data-testid="stTabs"] button[data-baseweb="tab"] {{
            background: transparent !important;
            border: none !important;
            border-radius: 9px !important;
            padding: 8px 20px !important;
            padding-inline: 20px !important;
            margin: 0 2px !important;
            height: auto !important;
        }}
        div[data-testid="stTabs"] button[data-baseweb="tab"] p {{ color: {MOCHA} !important; font-weight: 500; margin: 0 !important; }}
        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {{
            background: #FFFFFF !important;
            box-shadow: 0 1px 4px rgba(36, 34, 20, 0.12) !important;
        }}
        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] p {{ color: #1E1C10 !important; font-weight: 600 !important; }}
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ display: none !important; }}
        div[data-testid="stTabs"] [data-baseweb="tab-border"] {{ display: none !important; }}
        div[data-testid="stTabs"] [data-baseweb="tab-panel"] {{ padding-top: 1.5rem !important; }}
        [data-testid="stAlert"] {{
            background: #FFFFFF !important;
            border: 1px solid #DDD0C3 !important;
            border-radius: 12px;
            padding: 16px 20px !important;
            margin-bottom: 1.1rem !important;
            box-shadow: 0 1px 3px rgba(36, 34, 20, 0.05);
        }}
        [data-testid="stAlert"] p {{ color: #1E1C10 !important; font-weight: 500; }}
        [data-testid="stDataFrame"] {{
            margin: 0.75rem 0 1rem 0 !important;
            border: 1px solid #DDD0C3;
            border-radius: 12px;
            overflow: hidden;
        }}
        .badge-pink {{
            display: inline-block;
            background: {PINK};
            color: #FFFFFF;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
        }}
        /* ---- Layout Responsif Tablet & HP ---- */
        @media (max-width: 1024px) {{
            .block-container {{ padding: 4.5rem 1.5rem 2.5rem 1.5rem !important; }}
        }}
        @media (max-width: 768px) {{
            .block-container {{ padding: 4.25rem 1rem 2rem 1rem !important; }}
            h1 {{ font-size: 1.55rem !important; line-height: 1.25 !important; }}
            h2, h3 {{ font-size: 1.2rem !important; }}
            [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap !important; gap: 0.6rem !important; }}
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
                min-width: calc(50% - 0.4rem) !important;
                flex: 1 1 calc(50% - 0.4rem) !important;
            }}
            [data-testid="stMetric"] {{ padding: 10px 12px !important; }}
            [data-testid="stMetricValue"] {{ font-size: 1.3rem !important; }}
            div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
                width: 100% !important;
                overflow-x: auto;
                flex-wrap: nowrap !important;
            }}
            div[data-testid="stTabs"] button[data-baseweb="tab"] {{
                padding: 7px 12px !important;
                padding-inline: 12px !important;
                white-space: nowrap;
            }}
            div[data-testid="stTabs"] button[data-baseweb="tab"] p {{ font-size: 0.84rem !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- Model ResNet1D
class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(c_in, c_out, 5, stride, padding=2, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(),
            nn.Conv1d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm1d(c_out),
        )
        self.shortcut = (
            nn.Identity()
            if stride == 1 and c_in == c_out
            else nn.Sequential(
                nn.Conv1d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm1d(c_out)
            )
        )

    def forward(self, x):
        return torch.relu(self.conv(x) + self.shortcut(x))


class ResNet1D(nn.Module):
    def __init__(self, n_classes, stem=64, chans=(128, 256, 512)):
        super().__init__()
        c1, c2, c3 = chans
        self.features = nn.Sequential(
            nn.Conv1d(12, stem, 7, padding=3, bias=False),
            nn.BatchNorm1d(stem),
            nn.ReLU(),
            ResBlock(stem, c1, 1),
            ResBlock(c1, c2, 2),
            ResBlock(c2, c3, 2),
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(2 * c3),
            nn.Dropout(0.25),
            nn.Linear(2 * c3, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.5),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.cat([x.amax(-1), x.mean(-1)], dim=1)
        return self.head(x)


@st.cache_resource
def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    stem = sd["features.0.weight"].shape[0]
    chans = (
        sd["features.3.conv.0.weight"].shape[0],
        sd["features.4.conv.0.weight"].shape[0],
        sd["features.5.conv.0.weight"].shape[0],
    )
    model = ResNet1D(len(ckpt["classes"]), stem, chans)
    model.load_state_dict(sd)
    return model.eval(), ckpt, chans


# ---------------------------------------------------------------- Pembacaan & Prediksi WFDB (Cached)
@st.cache_data
def get_sample_records():
    """Cari sampel .hea + .dat beserta info fs & durasi tanpa membocorkan label."""
    if not SAMPLES_DIR.exists():
        return {}
    records = {}
    for hea in sorted(SAMPLES_DIR.glob("*.hea")):
        dat = hea.with_suffix(".dat")
        if not dat.exists():
            continue
        first_line = next(
            (
                l.split()
                for l in hea.read_text(errors="replace").splitlines()
                if l.strip() and not l.startswith("#")
            ),
            [],
        )
        label = hea.stem
        if len(first_line) >= 4:
            fs = float(first_line[2].split("/")[0])
            n_samp = int(first_line[3])
            label = f"{hea.stem} — {int(fs)} Hz, {n_samp / fs:.1f} dtk"
        records[label] = (hea, dat)
    return records


@st.cache_data(show_spinner=False)
def read_ecg(hea_text, dat_bytes):
    """Baca file WFDB; baris komentar '#' dipisahkan agar tidak bocor ke model."""
    lines = hea_text.splitlines()
    comments = [l.lstrip("#").strip() for l in lines if l.startswith("#")]
    spec = [l for l in lines if l.strip() and not l.startswith("#")]
    rec = spec[0].split()[0]
    dat_name = next(l.split()[0] for l in spec[1:] if l.split()[-1].upper() in LEADS)

    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, rec + ".hea").write_text("\n".join(spec) + "\n")
        Path(tmp, dat_name).write_bytes(dat_bytes)
        names = {n.upper(): n for n in wfdb.rdheader(f"{tmp}/{rec}").sig_name}
        missing = [l for l in LEADS if l not in names]
        if missing:
            raise ValueError(f"Lead tidak ditemukan: {missing}")
        sig, info = wfdb.rdsamp(f"{tmp}/{rec}", channel_names=[names[l] for l in LEADS])
    return rec, sig, int(round(info["fs"])), "\n".join(spec), comments


@st.cache_data(show_spinner=False)
def to_100hz(sig, fs):
    g = gcd(fs, FS_MODEL)
    return resample_poly(sig, FS_MODEL // g, fs // g, axis=0) if fs != FS_MODEL else sig


@torch.no_grad()
def predict_10s(model, x, window):
    """Satu segmen 10 dtk: jendela 2,5 dtk overlap 50%, lalu MAX tiap kelas."""
    starts = np.arange(0, x.shape[1] - window + 1, window // 2)
    batch = torch.tensor(np.stack([x[:, s : s + window] for s in starts]))
    return torch.sigmoid(model(batch)).numpy().max(0)


@st.cache_data(show_spinner=False)
def predict(_model, sig100, mean, std, window):
    """Potong rekaman per 10 dtk, prediksi tiap segmen, lalu rata-ratakan."""
    x = ((sig100 - mean) / std).T.astype("float32")
    seg = 10 * FS_MODEL
    starts = range(0, max(x.shape[1] - seg, 0) + 1, seg)
    per_segment = np.stack(
        [predict_10s(_model, x[:, s : s + seg], window) for s in starts]
    )
    return per_segment.mean(0), per_segment


# ---------------------------------------------------------------- Visualisasi Interaktif Plotly
def plot_ecg_plotly(sig100, start, selected_leads, is_best_seg=False, single_col=False):
    seg = sig100[int(start * FS_MODEL) : int((start + 10) * FS_MODEL)]
    t = start + np.arange(len(seg)) / FS_MODEL
    n = len(selected_leads)
    cols = 1 if (single_col or n == 1) else 2
    rows = (n + cols - 1) // cols

    fig = make_subplots(
        rows=rows,
        cols=cols,
        shared_xaxes=True,
        vertical_spacing=0.05 if rows > 1 else 0.1,
        horizontal_spacing=0.06,
        subplot_titles=[f"Lead {l}" for l in selected_leads],
    )
    line_color = PINK if is_best_seg else MOCHA

    for idx, lead in enumerate(selected_leads):
        lead_i = LEADS.index(lead)
        r = (idx % rows) + 1 if cols == 2 else idx + 1
        c = (idx // rows) + 1 if cols == 2 else 1
        fig.add_trace(
            go.Scatter(
                x=t,
                y=seg[:, lead_i],
                mode="lines",
                line=dict(color=line_color, width=1.4),
                name=lead,
                showlegend=False,
                hovertemplate="t = %{x:.2f} dtk<br>%{y:.3f} mV<extra>Lead "
                + lead
                + "</extra>",
            ),
            row=r,
            col=c,
        )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(252, 117, 180, 0.25)",
        dtick=0.2,
        minor=dict(showgrid=True, gridcolor="rgba(71, 67, 41, 0.08)", dtick=0.04),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(252, 117, 180, 0.25)",
        minor=dict(showgrid=True, gridcolor="rgba(71, 67, 41, 0.08)"),
    )
    for c in range(1, cols + 1):
        fig.update_xaxes(title_text="Waktu (detik)", row=rows, col=c)

    fig.update_layout(
        height=max(280, rows * 165),
        margin=dict(l=30, r=20, t=35, b=35),
        paper_bgcolor=SAND_LIGHT,
        plot_bgcolor="#FFFDFB",
        font=dict(family="Poppins", color=MOCHA, size=11),
    )
    return fig


def render_status_banner(classes, final, threshold):
    detected = [c for c, p in zip(classes, final) if p >= threshold]
    top_cls = classes[int(np.argmax(final))]
    top_prob = float(np.max(final))

    if detected == ["NORM"]:
        st.success(
            f"Hasil terlihat **Normal** (skor {final[classes.index('NORM')]:.0%}). Tidak ada kelainan di atas batas {threshold:.0%}."
        )
    elif detected:
        abnormal = [c for c in detected if c != "NORM"]
        label = ", ".join(f"{CLASS_INFO[c][0]}" for c in detected)
        if abnormal:
            st.error(f"Model mendeteksi tanda **{label}**.")
        else:
            st.warning(f"Terdeteksi: **{label}**.")
    else:
        st.info(
            f"Belum ada kategori yang melewati batas {threshold:.0%}. Skor paling tinggi ada di **{CLASS_INFO[top_cls][0]}** ({top_prob:.0%})."
        )


# ================================================================ Tampilan Utama
st.set_page_config(page_title="ECG ResNet1D", page_icon="🫀", layout="wide")
apply_theme()

st.title("Cek Sinyal EKG 12-Lead")
st.caption(
    "Baca prediksi 5 kategori EKG menggunakan ResNet1D (PTB-XL 100 Hz) dari file WFDB (.hea + .dat)."
)

model, ckpt, chans = load_model()
CLASSES, WINDOW = ckpt["classes"], ckpt["window"]

with st.sidebar:
    st.header("Info Model")
    st.write(f"**Arsitektur:** `resnet1d_wang` ({chans[0]}/{chans[1]}/{chans[2]})")
    st.write(f"**Epoch terbaik:** {ckpt.get('best_epoch', '-')}")
    st.write(f"**Val macro AUC:** {ckpt.get('val_auc', float('nan')):.4f}")
    threshold = st.slider(
        "Batas yakin (threshold)",
        0.05,
        0.95,
        0.50,
        0.05,
        help="Skor di atas nilai ini akan ditandai sebagai terdeteksi.",
    )

# ---- 1. Pilih atau Upload Rekaman
samples = get_sample_records()
source = st.radio(
    "Pilih sumber data",
    ["Pakai sampel bawaan", "Upload file sendiri"],
    horizontal=True,
)

if source == "Upload file sendiri":
    files = st.file_uploader(
        "Masukkan file .hea dan .dat dari rekaman yang sama",
        type=["hea", "dat", "xyz"],
        accept_multiple_files=True,
    )
    if samples:
        first_label, (ex_hea, ex_dat) = next(iter(samples.items()))
        ex_name = ex_hea.stem
        with st.expander(f"Belum punya file? Unduh contoh `{ex_name}`"):
            d1, d2 = st.columns(2)
            d1.download_button(
                f"Unduh {ex_name}.hea", ex_hea.read_bytes(), file_name=f"{ex_name}.hea"
            )
            d2.download_button(
                f"Unduh {ex_name}.dat", ex_dat.read_bytes(), file_name=f"{ex_name}.dat"
            )

    hea = [f for f in files if f.name.lower().endswith(".hea")]
    dat = [f for f in files if f.name.lower().endswith(".dat")]
    if len(hea) != 1 or len(dat) != 1:
        st.info(
            "Masukkan 1 file `.hea` dan 1 file `.dat` dulu, atau pakai sampel bawaan di atas."
        )
        st.stop()
    if Path(hea[0].name).stem != Path(dat[0].name).stem:
        st.error(
            f"Nama file beda: `{hea[0].name}` dan `{dat[0].name}` harus dari rekaman yang sama."
        )
        st.stop()
    hea_text = hea[0].getvalue().decode("utf-8", errors="replace")
    dat_bytes = dat[0].getvalue()
else:
    if not samples:
        st.warning("Belum ada file `.hea` dan `.dat` di folder `SamplesFile`.")
        st.stop()
    selected = st.selectbox("Pilih rekaman sampel (PTB Diagnostic ECG)", list(samples))
    hea_path, dat_path = samples[selected]
    hea_text = hea_path.read_text(encoding="utf-8", errors="replace")
    dat_bytes = dat_path.read_bytes()

# ---- 2. Proses Sinyal & Prediksi (Cached + Spinner)
with st.spinner("Lagi baca sinyal & cek hasil..."):
    try:
        rec, sig, fs, header, comments = read_ecg(hea_text, dat_bytes)
    except Exception as e:
        st.error(f"File tidak bisa dibaca: {e}")
        st.stop()

    sig100 = to_100hz(sig, fs)
    if len(sig100) < WINDOW:
        st.error(f"Rekaman terlalu pendek (minimal {WINDOW / FS_MODEL} detik).")
        st.stop()

    final, per_segment = predict(model, sig100, ckpt["mean"], ckpt["std"], WINDOW)

# ---- 3. Ringkasan Metrik Rekaman
st.subheader(f"Rekaman: {rec}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Frekuensi asli", f"{fs} Hz")
c2.metric("Durasi", f"{len(sig) / fs:.1f} dtk")
c3.metric("Ukuran data asli", f"{sig.shape[0]} × 12")
c4.metric("Setelah disesuaikan (100 Hz)", f"{sig100.shape[0]} × 12")

best_seg_idx = int(per_segment.max(axis=1).argmax())
best_start = best_seg_idx * 10.0

# ---- 4. Tab Utama
tab_summary, tab_ecg, tab_detail = st.tabs(
    [
        "Hasil Prediksi",
        "Grafik Sinyal EKG",
        "Detail per Segmen",
    ]
)

with tab_summary:
    render_status_banner(CLASSES, final, threshold)

    result = pd.DataFrame(
        {
            "Kode": CLASSES,
            "Kategori": [CLASS_INFO[c][0] for c in CLASSES],
            "Penjelasan": [CLASS_INFO[c][1] for c in CLASSES],
            "Skor": final,
            "Status": np.where(final >= threshold, "Terdeteksi", "—"),
        }
    ).sort_values("Skor", ascending=False)

    st.dataframe(
        result,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Skor": st.column_config.ProgressColumn(
                format="%.3f", min_value=0, max_value=1
            )
        },
    )
    st.caption(
        f"Rekaman dibagi jadi {len(per_segment)} potongan (masing-masing 10 detik), lalu skornya dirata-ratakan."
    )

    st.divider()
    st.subheader("Cek Label Asli (Opsional)")
    if st.checkbox("Intip diagnosis asli dari file header"):
        info = dict(c.split(": ", 1) for c in comments if ": " in c)
        reason = info.get("Reason for admission")
        if reason:
            st.write(
                f"**Diagnosis masuk RS:** {reason} → kategori: **{PTB_TO_SUPER.get(reason, 'tidak ada di 5 kategori')}**"
            )
            st.caption(
                "Catatan: ini diagnosis pasien saat masuk RS, bukan hasil baca per rekaman EKG."
            )
        else:
            st.write(
                "File header ini tidak punya label diagnosis (untuk PTB-XL, labelnya ada di `ptbxl_database.csv`)."
            )

with tab_ecg:
    dur = len(sig100) / FS_MODEL
    max_start = max(dur - 10.0, 0.0)

    col_lead, col_jump = st.columns([3, 1])
    with col_lead:
        view_mode = st.radio(
            "Pilih lead yang tampil",
            ["Semua (12 Lead)", "Pilih manual"],
            horizontal=True,
        )
        selected_leads = (
            LEADS
            if view_mode == "Semua (12 Lead)"
            else st.multiselect(
                "Lead yang ingin dilihat",
                LEADS,
                default=["II", "V1", "V2", "V5"],
            )
        )
        single_col = st.checkbox("Tampilan 1 kolom (nyaman di HP/Tablet)")
    with col_jump:
        st.markdown(
            f"<span class='badge-pink'>Paling menonjol: {int(best_start)}–{int(best_start + 10)} dtk</span>",
            unsafe_allow_html=True,
        )
        if dur > 10 and st.button("Lihat bagian ini", use_container_width=True):
            st.session_state["ecg_start"] = min(best_start, max_start)

    if dur > 10:
        if (
            "ecg_start" not in st.session_state
            or st.session_state["ecg_start"] > max_start
        ):
            st.session_state["ecg_start"] = 0.0
        start = st.slider(
            "Geser waktu mulai (detik)", 0.0, max_start, step=0.5, key="ecg_start"
        )
    else:
        start = 0.0

    is_best = abs(start - best_start) < 0.5
    if is_best:
        st.caption(
            "Bagian ini punya skor prediksi tertinggi (garis pink). Kamu bisa zoom atau arahkan kursor ke grafik untuk lihat nilainya."
        )

    if selected_leads:
        st.plotly_chart(
            plot_ecg_plotly(
                sig100,
                start,
                selected_leads,
                is_best_seg=is_best,
                single_col=single_col,
            ),
            use_container_width=True,
        )
    else:
        st.warning("Pilih minimal satu lead dulu ya.")

with tab_detail:
    if len(per_segment) > 1:
        st.subheader("Skor Tiap Potongan 10 Detik")
        table = pd.DataFrame(per_segment, columns=CLASSES).round(3)
        table.index = [f"{10 * i}–{10 * (i + 1)} dtk" for i in range(len(table))]
        cmap = LinearSegmentedColormap.from_list("sand_pink", [SAND_LIGHT, PINK])
        st.dataframe(
            table.style.background_gradient(cmap=cmap, vmin=0, vmax=1).format("{:.3f}"),
            use_container_width=True,
        )
    else:
        st.info("Rekaman ini hanya 1 potongan (≤ 10 detik).")

    with st.expander("Info Header File (.hea)", expanded=True):
        st.code(header, language="text")

st.divider()
st.caption(
    "⚠️ **Catatan:** Aplikasi ini dibuat untuk riset & belajar dari dataset PTB-XL, bukan pengganti diagnosis dokter."
)
