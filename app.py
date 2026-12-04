"""
Robustness of Frozen WavLM Representations Under Audio Degradation
BDA Final Review dashboard (single-page Streamlit app)

Run:   pip install -r requirements.txt && streamlit run app.py

Every number in the dashboard comes from the project paper (embedded below, so the
app runs with no external files). The "Live Audio Diagnostic Playground" tab does NOT
run WavLM: it applies real DSP (pink noise, silence trimming) to the audio, but the
spoof score and layer weights it shows are illustrative, and its reference EERs are
looked up from the paper's measured results.
"""
from __future__ import annotations

import hashlib
import io
import wave

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Page setup and style
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Frozen WavLM Robustness | BDA Review", page_icon="🎙️", layout="wide")

NAVY, GOLD, STEEL, GRAY, RED = "#233039", "#D7AC54", "#5B7A99", "#94A3B8", "#B45309"
COLORWAY = [STEEL, GOLD, GRAY, NAVY]

st.markdown(
    f"""
    <style>
      .block-container {{padding-top: 1.6rem; padding-bottom: 2rem;}}
      h1 {{font-size: 2.1rem !important;}}
      div[data-testid="stMetric"] {{
          border: 1px solid rgba(148,163,184,.45); border-left: 6px solid {GOLD};
          border-radius: 10px; padding: .7rem 1rem; background: rgba(148,163,184,.08);
      }}
      .vcard {{border: 1px solid rgba(148,163,184,.45); border-top: 5px solid {GOLD};
               border-radius: 10px; padding: .8rem 1rem; height: 100%; background: rgba(148,163,184,.08);}}
      .vcard h4 {{margin: 0 0 .3rem 0;}}
      .vcard p {{margin: 0; font-size: .95rem;}}
      .small {{font-size: .85rem; opacity: .8;}}
    </style>
    """,
    unsafe_allow_html=True,
)


def show_plot(fig: go.Figure) -> None:
    """Render a Plotly figure, compatible with old and new Streamlit APIs."""
    fig.update_layout(colorway=COLORWAY, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.2))
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True)


def show_table(df, **kw) -> None:
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


# ----------------------------------------------------------------------------
# Project data (all values copied from the paper's tables)
# ----------------------------------------------------------------------------
LAYERS = list(range(13))
WAVLM_DEV_EER = [3.016, 1.052, 0.515, 0.396, 0.588, 0.663, 0.834, 1.291, 2.268, 2.857, 2.779, 3.447, 4.276]
W2V2_DEV_EER = [3.053, 0.796, 0.431, 0.462, 0.626, 0.588, 1.132, 1.521, 1.366, 1.092, 0.975, 1.828, 2.505]

FAMILIES = ["Last layer", "Best layer (L3)", "Fixed mean", "Global fusion", "Gate", "Residual gate", "Channel-aware gate"]
NA = np.nan
# columns: dev (clean-trained, 3 seeds) | official eval clean-trained | official eval augmented
#          seen-mean (eval subset) clean-trained | augmented | In-the-Wild clean-trained | augmented
FAMILY_TABLE = pd.DataFrame(
    {
        "Family": FAMILIES,
        "Dev EER (clean-trained)": [5.339, 0.512, 0.677, 0.403, 2.168, 1.983, NA],
        "Official eval EER (clean-trained)": [6.410, 2.558, 2.273, 2.495, 4.506, 4.439, NA],
        "Official eval EER (augmented)": [6.490, 2.378, 2.355, 2.439, 3.389, 3.995, 3.566],
        "Seen-condition mean, clean-trained": [16.84, 10.97, 4.71, 8.03, 16.02, 15.93, NA],
        "Seen-condition mean, augmented": [7.29, 2.78, 2.64, 2.51, 3.56, 4.18, 3.17],
        "In-the-Wild EER (clean-trained)": [37.88, 31.78, 23.71, 22.10, 22.78, 23.54, NA],
        "In-the-Wild EER (augmented)": [30.55, 29.51, 21.74, 24.24, 21.53, 19.58, 24.23],
    }
)

CONDITIONS = ["Opus 6 kbps", "Telephone A-law", "Pink noise 10 dB", "Reverberation"]
# evaluation-subset EER (%), Table IV of the paper: family -> (clean-trained, augmented)
HELD_OUT = {
    "Last layer": ([8.78, 7.02, 39.77, 8.33], [8.03, 6.27, 8.02, 9.22]),
    "Best layer (L3)": ([8.89, 7.07, 14.78, 11.27], [8.01, 2.67, 4.77, 6.74]),
    "Fixed mean": ([6.51, 2.76, 7.22, 6.03], [5.19, 1.98, 3.58, 6.00]),
    "Global fusion": ([7.58, 3.06, 10.71, 8.58], [6.70, 1.97, 3.69, 6.76]),
    "Gate": ([7.48, 4.37, 39.30, 10.98], [7.61, 3.74, 4.26, 9.60]),
    "Residual gate": ([7.74, 4.24, 37.63, 10.51], [6.21, 3.38, 4.86, 9.27]),
    "Channel-aware gate": ([NA] * 4, [8.60, 2.92, 3.71, 9.50]),
}
BOOTSTRAP_GF = pd.DataFrame(
    {
        "Condition": CONDITIONS,
        "Gain from augmentation (points)": [0.86, 0.94, 6.45, 0.55],
        "95% CI": ["0.23 to 1.53", "0.47 to 1.43", "5.20 to 7.67", "-0.17 to 1.30"],
        "Reliable?": ["Yes", "Yes", "Yes", "No"],
    }
)

TRIM_AUDIT = pd.DataFrame(
    {
        "Family": ["Last layer", "Best layer", "Fixed mean", "Global fusion"],
        "Original → original": [6.410, 2.558, 2.273, 2.495],
        "Original → trimmed": [23.548, 15.135, 12.393, 11.946],
        "Retrained → trimmed": [10.642, 8.552, 6.962, 7.139],
    }
)

# In-the-Wild: EER, AUC, spoof recall, bona fide recall at the ASVspoof dev threshold (Table VI)
ITW = pd.DataFrame(
    [
        ("Clean-trained", "Last layer", 37.88, 0.661, 0.997, 0.030),
        ("Clean-trained", "Best layer", 31.78, 0.744, 0.889, 0.456),
        ("Clean-trained", "Fixed mean", 23.71, 0.843, 0.974, 0.412),
        ("Clean-trained", "Global fusion", 22.10, 0.856, 0.943, 0.519),
        ("Clean-trained", "Gate", 22.78, 0.846, 0.982, 0.396),
        ("Clean-trained", "Residual gate", 23.54, 0.843, 0.983, 0.393),
        ("Augmented", "Last layer", 30.55, 0.744, 0.983, 0.078),
        ("Augmented", "Best layer", 29.51, 0.761, 0.943, 0.367),
        ("Augmented", "Fixed mean", 21.74, 0.851, 0.976, 0.442),
        ("Augmented", "Global fusion", 24.24, 0.823, 0.967, 0.440),
        ("Augmented", "Gate", 21.53, 0.854, 0.969, 0.414),
        ("Augmented", "Residual gate", 19.58, 0.864, 0.992, 0.309),
        ("Augmented", "Channel-aware gate", 24.23, 0.834, 0.933, 0.554),
    ],
    columns=["Regime", "Family", "EER (%)", "AUC", "Spoof recall", "Bona fide recall"],
)

# Engineering benchmarks (development cache = 24,844 clips)
THROUGHPUT = pd.DataFrame(
    [
        ("WavLM extraction, float16 (batch 32, 2 workers)", 144.3, "Encoder precision"),
        ("WavLM extraction, float16 (batch 64, 2 workers)", 147.7, "Encoder precision"),
        ("WavLM extraction, float32 (batch 32, 2 workers)", 55.2, "Encoder precision"),
        ("Clean audio, float16 (no codec stage)", 149.9, "Degradation stage"),
        ("Noise / resampling stage (CPU)", 127.0, "Degradation stage"),
        ("MP3 codec stage (CPU, ffmpeg)", 5.9, "Degradation stage"),
        ("Opus codec stage (CPU, ffmpeg)", 3.9, "Degradation stage"),
    ],
    columns=["Stage", "Clips per second", "Group"],
)
FP16_GRID = pd.DataFrame(
    {
        "Batch size": [8, 16, 32, 64] * 2,
        "Workers": ["0 workers"] * 4 + ["2 workers"] * 4,
        "Clips per second": [82.4, 103.3, 120.2, 121.5, 107.6, 128.1, 144.3, 147.7],
    }
)
STORAGE = pd.DataFrame(
    [
        ("NumPy shards (.npy)", "float16", 0.462, np.nan, 3.3, 1.00),
        ("Parquet, Zstandard", "float32", 0.438, 90.8, 5.8, 0.57),
        ("Parquet, Snappy", "float32", 0.440, 19.3, 5.8, 0.57),
        ("Dask LocalCluster over Parquet, 1 worker", "float32", np.nan, np.nan, 6.8, 0.49),
        ("Dask LocalCluster over Parquet, 2 workers", "float32", np.nan, np.nan, 5.7, 0.58),
    ],
    columns=["Format / engine", "Precision", "Size (GiB)", "Write time (s)", "Read time (s)", "Speed vs NumPy"],
)

# Learned global-fusion layer weights (layers 1-12), approximate values read from the paper's weight plot
GF_WEIGHTS = np.array([0.111, 0.222, 0.141, 0.136, 0.101, 0.085, 0.042, 0.034, 0.028, 0.028, 0.032, 0.032])
GF_WEIGHTS = GF_WEIGHTS / GF_WEIGHTS.sum()

# Reference EERs the playground can look up (global fusion).  (EER %, split it was measured on)
REF_EER = {
    ("clean", "clean-trained"): (2.42, "evaluation subset, clean condition"),
    ("clean", "augmented"): (2.40, "evaluation subset, clean condition"),
    ("pink", "clean-trained"): (10.71, "evaluation subset, pink noise 10 dB"),
    ("pink", "augmented"): (3.69, "evaluation subset, pink noise 10 dB"),
    ("trim", "clean-trained"): (11.946, "official evaluation, original model on trimmed input"),
}


# ----------------------------------------------------------------------------
# Header and KPI row
# ----------------------------------------------------------------------------
def render_header() -> None:
    st.title("🎙️ Robustness of Frozen WavLM Representations Under Audio Degradation")
    st.markdown(
        "**BDA Final Review** | Team: Aarya Guddadkeri, Maanya Praveen, Prakruthi S  \n"
        "<span class='small'>WavLM-Base-Plus vs wav2vec 2.0 · ASVspoof 2019 LA · frozen encoders, "
        "cached features, 3 seeds (42, 43, 44)</span>",
        unsafe_allow_html=True,
    )


def render_kpis() -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best layer, dev EER", "0.51%  (Layer 3)", delta="-4.83 pts vs last layer 5.34% (Layer 12)",
              delta_color="inverse", help="Three-seed classifier, development set.")
    c2.metric("Official eval EER, fixed mean", "2.27%", help="Clean-trained, official evaluation set (71,237 clips).")
    c3.metric("Seen degradation, global fusion", "2.51%", delta="-5.52 pts from 8.03% (-69%)",
              delta_color="inverse", help="Mean EER over MP3, noise and 8 kHz conditions, clean-trained vs augmented.")
    c4.metric("In-the-Wild EER (strongest models)", "19.58% – 24.24%", delta="about 10x official EER",
              delta_color="off", help="Domain gap: ASVspoof evaluation EERs are 2.3–2.5%.")


# ----------------------------------------------------------------------------
# Tab 1: scale and processing benchmarks
# ----------------------------------------------------------------------------
def tab_scale() -> None:
    st.subheader("Data-intensive pipeline engineering (not a big-data claim)")
    st.caption("Raw audio (121,461 utterances) → degradation variants → frozen WavLM extraction → "
               "cached tensor (N, 13, 768) float16 → classifier training on the cache.")

    cols = st.columns(4)
    vs = [
        ("Volume", "121,461 clips × 13 layers × 768 dims cached once. Each degradation condition is re-extracted "
                   "on subsets and cached separately."),
        ("Variety", "MP3, Opus, A-law telephone, white and pink noise, 8 kHz resampling, reverberation, plus "
                    "the external In-the-Wild dataset."),
        ("Velocity", "147.7 clips/s float16 extraction (batch 64, 2 workers). MP3 and Opus stages are "
                     "codec-bound at 5.9 and 3.9 clips/s."),
        ("Veracity", "Silence-trimming audit, shortcut diagnostics and a domain-shift check on In-the-Wild audio."),
    ]
    for col, (title, text) in zip(cols, vs):
        col.markdown(f"<div class='vcard'><h4>{title}</h4><p>{text}</p></div>", unsafe_allow_html=True)

    st.divider()
    left, right = st.columns([3, 2])
    with left:
        groups = st.multiselect("Show stage groups", sorted(THROUGHPUT["Group"].unique()),
                                default=sorted(THROUGHPUT["Group"].unique()))
        data = THROUGHPUT[THROUGHPUT["Group"].isin(groups)]
        fig = px.bar(data, x="Clips per second", y="Stage", color="Group", orientation="h", text="Clips per second",
                     color_discrete_map={"Encoder precision": STEEL, "Degradation stage": GOLD},
                     title="Throughput by precision and CPU codec stage (clips/s)")
        fig.update_traces(texttemplate="%{text:.1f}")
        fig.update_layout(yaxis=dict(autorange="reversed", title=""), xaxis_title="clips per second")
        show_plot(fig)
        st.caption("Noise / resampling stage plotted at 127 clips/s (measured 124–131 depending on condition).")
    with right:
        fig2 = px.line(FP16_GRID, x="Batch size", y="Clips per second", color="Workers", markers=True,
                       title="float16 extraction: batch size and data-loader workers",
                       color_discrete_sequence=[GRAY, GOLD])
        fig2.update_xaxes(type="category")
        show_plot(fig2)
        m1, m2, m3 = st.columns(3)
        m1.metric("float16 vs float32", "2.6x", help="144.3 vs 55.2 clips/s at batch 32, 2 workers.")
        m2.metric("MP3 stage", "25x slower", help="vs 149.9 clips/s for clean audio.")
        m3.metric("Opus stage", "38x slower", help="vs 149.9 clips/s for clean audio.")

    st.markdown("##### Storage formats and read benchmark (development cache, 24,844 clips)")
    c_a, c_b = st.columns([3, 2])
    with c_a:
        show_table(STORAGE.style.format({"Size (GiB)": "{:.3f}", "Write time (s)": "{:.1f}", "Read time (s)": "{:.1f}",
                                         "Speed vs NumPy": "{:.2f}x"}, na_rep="—"))
        st.caption("Read times for the two Parquet codecs were not benchmarked separately. Precision differs "
                   "(float16 vs float32), so sizes are not a controlled comparison.")
    with c_b:
        read = STORAGE[["Format / engine", "Read time (s)"]].copy()
        read["Format / engine"] = ["NumPy", "Parquet (Zstd)", "Parquet (Snappy)", "Dask, 1 worker", "Dask, 2 workers"]
        read = read.drop_duplicates("Read time (s)")
        fig3 = px.bar(read, x="Format / engine", y="Read time (s)", text="Read time (s)",
                      title="Seconds to read cached features (lower is better)")
        fig3.update_traces(marker_color=[GOLD, GRAY, GRAY, GRAY], texttemplate="%{text:.1f}")
        show_plot(fig3)
    st.info("**Takeaway:** at this scale, single-node NumPy is fastest. Distributed tools such as Dask and Spark "
            "are expected to pay off only at larger scale.")


# ----------------------------------------------------------------------------
# Tab 2: layer-wise and fusion analysis
# ----------------------------------------------------------------------------
def tab_layers() -> None:
    st.subheader("RQ1: how does detection performance vary across the 13 hidden representations?")
    show_w2v = st.checkbox("Show wav2vec 2.0 for comparison", value=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=LAYERS, y=WAVLM_DEV_EER, mode="lines+markers", name="WavLM-Base-Plus",
                             line=dict(color=STEEL, width=3), marker=dict(size=8),
                             hovertemplate="Layer %{x}<br>Dev EER %{y:.3f}%<extra>WavLM</extra>"))
    if show_w2v:
        fig.add_trace(go.Scatter(x=LAYERS, y=W2V2_DEV_EER, mode="lines+markers", name="wav2vec 2.0 (base)",
                                 line=dict(color=GOLD, width=3, dash="dash"), marker=dict(size=8, symbol="square"),
                                 hovertemplate="Layer %{x}<br>Dev EER %{y:.3f}%<extra>wav2vec 2.0</extra>"))
    fig.add_annotation(x=3, y=np.log10(0.396), text="WavLM best: layer 3 (0.40%)", showarrow=True, ay=45, ax=40)
    fig.update_yaxes(type="log", title="Development EER (%), log scale", tickvals=[0.4, 0.6, 1, 2, 4],
                     ticktext=["0.4", "0.6", "1", "2", "4"])
    fig.update_xaxes(title="Hidden-state index (0 = embedding output)", dtick=1)
    fig.update_layout(title="Clean development EER per layer (single-run probe)")
    show_plot(fig)
    st.caption("Both encoders are best at layer 2 or 3 and get worse toward the top. In the three-seed classifier "
               "experiment, layer 3 reaches 0.512 ± 0.068% and layer 12 reaches 5.339 ± 0.482% development EER.")

    st.divider()
    st.subheader("RQ3: do learned or adaptive fusion strategies beat simpler ones?")
    metric = st.selectbox("Highlight the best (lowest) family for column", FAMILY_TABLE.columns[1:], index=1)
    styled = (FAMILY_TABLE.style
              .format({c: "{:.3f}" for c in FAMILY_TABLE.columns[1:4]} | {c: "{:.2f}" for c in FAMILY_TABLE.columns[4:]},
                      na_rep="—")
              .highlight_min(subset=[metric], color="#F3E3B8", axis=0))
    show_table(styled)
    st.caption("Development, official-evaluation, evaluation-subset and In-the-Wild columns are different splits "
               "and are never combined. Fixed mean is best on the official evaluation set; global fusion is best on "
               "development data. Gate comparisons are confounded by training length (the channel-aware gate trained "
               "for 25 epochs, the augmented residual gate stopped after 6).")
    fam = FAMILY_TABLE.melt(id_vars="Family", value_vars=["Official eval EER (clean-trained)", "Official eval EER (augmented)"],
                            var_name="Regime", value_name="EER (%)").dropna()
    fam["Regime"] = fam["Regime"].str.replace("Official eval EER ", "", regex=False)
    fig2 = px.bar(fam, x="Family", y="EER (%)", color="Regime", barmode="group", text="EER (%)",
                  color_discrete_sequence=[STEEL, GOLD], title="Official evaluation EER by classifier family")
    fig2.update_traces(texttemplate="%{text:.2f}")
    show_plot(fig2)


# ----------------------------------------------------------------------------
# Tab 3: robustness and reliability
# ----------------------------------------------------------------------------
def tab_robustness() -> None:
    st.subheader("RQ2: does augmentation help on conditions never used for training?")
    chosen = st.multiselect("Classifier families", list(HELD_OUT), default=["Fixed mean", "Global fusion"])
    rows = []
    for fam in chosen:
        clean, aug = HELD_OUT[fam]
        for cond, c, a in zip(CONDITIONS, clean, aug):
            rows.append({"Family": fam, "Condition": cond, "Clean-trained": c, "Augmented": a})
    if rows:
        df = pd.DataFrame(rows)
        show_table(df.style.format({"Clean-trained": "{:.2f}", "Augmented": "{:.2f}"}, na_rep="—"))
        long = df.melt(id_vars=["Family", "Condition"], var_name="Training", value_name="EER (%)").dropna()
        long["Series"] = long["Family"] + " – " + long["Training"]
        fig = px.bar(long, x="Condition", y="EER (%)", color="Series", barmode="group",
                     title="Held-out conditions, evaluation subset (EER %, lower is better)",
                     color_discrete_sequence=[GRAY, STEEL, "#EBD9A8", GOLD, "#CBD5E1", NAVY, "#B8C4D0"])
        show_plot(fig)
    else:
        st.warning("Select at least one family.")
    st.markdown("**Paired bootstrap, global fusion** (seed 42, clip resampling; not seed variability)")
    show_table(BOOTSTRAP_GF)
    st.caption("Augmentation helps pink noise, A-law and Opus 6 kbps but not reverberation. A-law is related to the "
               "seen 8 kHz condition. Opus 6 kbps improves in EER, yet at a fixed threshold nearly all bona fide "
               "clips are still labelled spoof (bona fide recall 0.01–0.21), so lower EER is not full robustness.")

    st.divider()
    st.subheader("RQ4: preprocessing sensitivity (silence-trimming audit)")
    cA, cB, cC = st.columns(3)
    cA.metric("Original input → original model", "2.50%")
    cB.metric("Trimmed input → original model", "11.95%", delta="+9.45 pts (4.8x)", delta_color="inverse")
    cC.metric("Trimmed input → retrained model", "7.14%", delta="+4.64 pts vs original", delta_color="inverse")
    audit = TRIM_AUDIT.melt(id_vars="Family", var_name="Setting", value_name="EER (%)")
    fig2 = px.bar(audit, x="Family", y="EER (%)", color="Setting", barmode="group", text="EER (%)",
                  color_discrete_sequence=[STEEL, "#B45309", GOLD], title="Official evaluation EER under trimmed input")
    fig2.update_traces(texttemplate="%{text:.2f}")
    show_plot(fig2)
    st.warning("The trimming pipeline also changes the cropped four-second window and shortens inputs, so this audit "
               "shows **preprocessing sensitivity**. It does not prove that silence is used as a shortcut.")

    st.divider()
    st.subheader("RQ4: external domain (In-the-Wild)")
    regimes = st.multiselect("Training regime", ["Clean-trained", "Augmented"], default=["Clean-trained", "Augmented"])
    sub = ITW[ITW["Regime"].isin(regimes)]
    fig3 = px.scatter(sub, x="EER (%)", y="Bona fide recall", color="Regime", symbol="Regime", text="Family",
                      hover_data={"AUC": ":.3f", "Spoof recall": ":.3f"},
                      color_discrete_map={"Clean-trained": STEEL, "Augmented": GOLD},
                      title="In-the-Wild: EER vs bona fide recall at the ASVspoof development threshold τ_dev")
    fig3.update_traces(marker=dict(size=14), textposition="top center", textfont_size=10)
    fig3.update_yaxes(range=[0, 0.65])
    show_plot(fig3)
    m1, m2, m3 = st.columns(3)
    m1.metric("Strongest models, EER", "19.58% – 24.24%")
    m2.metric("Bona fide recall at τ_dev", "0.030 – 0.554", help="Most real recordings are labelled fake.")
    m3.metric("Spoof recall at τ_dev", "0.889 – 0.997")
    with st.expander("Full In-the-Wild table"):
        show_table(sub.style.format({"EER (%)": "{:.2f}", "AUC": "{:.3f}", "Spoof recall": "{:.3f}",
                                     "Bona fide recall": "{:.3f}"}))


# ----------------------------------------------------------------------------
# Tab 4: live audio diagnostic playground (real DSP, illustrative scoring)
# ----------------------------------------------------------------------------
SR = 16000
N_SAMPLES = 4 * SR


def decode_audio(data: bytes, filename: str) -> tuple[np.ndarray, int]:
    """Decode WAV/MP3 bytes to mono float32. Uses soundfile if installed, else the wave module (WAV only)."""
    try:
        import soundfile as sf  # optional dependency; libsndfile >= 1.1 also reads MP3

        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return x.mean(axis=1), int(sr)
    except ImportError:
        if not filename.lower().endswith(".wav"):
            raise RuntimeError("MP3 decoding needs the optional 'soundfile' package: pip install soundfile")
        with wave.open(io.BytesIO(data)) as w:
            sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if width != 2:
            raise RuntimeError("Only 16-bit PCM WAV is supported without 'soundfile'.")
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        return x.reshape(-1, ch).mean(axis=1), int(sr)


def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x
    try:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(SR, sr)
        return resample_poly(x, SR // g, sr // g).astype(np.float32)
    except ImportError:
        t_new = np.linspace(0, len(x) - 1, int(len(x) * SR / sr))
        return np.interp(t_new, np.arange(len(x)), x).astype(np.float32)


def synthetic_clip(seed: int = 7) -> np.ndarray:
    """Speech-like demo clip: pauses + harmonic bursts, ~3.2 s, so the app runs without any upload."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(3.2 * SR)) / SR
    x = np.zeros_like(t)
    for start, dur, f0 in [(0.8, 0.5, 130), (1.5, 0.45, 150), (2.1, 0.6, 120)]:
        m = (t >= start) & (t < start + dur)
        env = np.hanning(m.sum())
        sig = sum(np.sin(2 * np.pi * f0 * k * t[m]) / k for k in range(1, 9))
        x[m] += 0.3 * env * sig
    return (x + 0.003 * rng.standard_normal(len(x))).astype(np.float32)


def frame_db(x: np.ndarray, win: int = 400, hop: int = 160) -> np.ndarray:
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    idx = np.arange(0, len(x) - win + 1, hop)
    e = np.array([np.mean(x[i:i + win] ** 2) for i in idx]) + 1e-12
    return 10 * np.log10(e)


def trim_silence(x: np.ndarray, rel_db: float = 30.0, pad_ms: int = 50, min_s: float = 0.5) -> np.ndarray:
    db = frame_db(x)
    keep = np.where(db > db.max() - rel_db)[0]
    if len(keep) == 0:
        return x
    pad = int(pad_ms * SR / 1000)
    a, b = max(0, keep[0] * 160 - pad), min(len(x), keep[-1] * 160 + 400 + pad)
    y = x[a:b]
    return y if len(y) >= int(min_s * SR) else x


def add_pink_noise(x: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(len(x)))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    noise = np.fft.irfft(spec / np.sqrt(f), n=len(x))
    p_sig, p_noise = np.mean(x ** 2) + 1e-12, np.mean(noise ** 2) + 1e-12
    return (x + noise * np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))).astype(np.float32)


def leading_silence_s(x: np.ndarray) -> float:
    keep = np.where(frame_db(x) > frame_db(x).max() - 30.0)[0]
    return float(keep[0] * 160 / SR) if len(keep) else 0.0


def spectrogram_db(x: np.ndarray, n_fft: int = 512, hop: int = 160) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    win = np.hanning(n_fft)
    frames = [x[i:i + n_fft] * win for i in range(0, max(1, len(x) - n_fft), hop)]
    S = np.abs(np.fft.rfft(np.array(frames), axis=1)).T
    return 20 * np.log10(S + 1e-6), np.arange(S.shape[1]) * hop / SR, np.fft.rfftfreq(n_fft, 1 / SR)


def tab_playground() -> None:
    st.subheader("Live audio diagnostic playground")
    st.warning("**Illustrative demo.** The pink-noise and silence-trimming steps below are real signal processing, "
               "but this tab does **not** run WavLM. The spoof score and layer weights are simulated, and the "
               "reference EER is looked up from the paper's measured results. Do not use it as a deepfake detector.")

    left, right = st.columns([2, 1])
    with left:
        up = st.file_uploader("Upload an audio clip (.wav or .mp3)", type=["wav", "mp3"])
        use_demo = st.checkbox("Use a built-in synthetic demo clip instead", value=up is None)
    with right:
        regime = st.radio("Model regime (global fusion)", ["clean-trained", "augmented"], horizontal=True)
        pink = st.checkbox("Add simulated 10 dB pink noise", value=False)
        trim = st.checkbox("Apply silence trimming", value=False)

    if st.button("Run diagnostic", type="primary"):
        try:
            if up is not None and not use_demo:
                raw, sr = decode_audio(up.getvalue(), up.name)
                x, label = to_16k(raw, sr), up.name
                seed_bytes = up.getvalue()[:4096]
            else:
                x, label = synthetic_clip(), "synthetic demo clip"
                seed_bytes = b"demo"
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read the audio: {exc}")
            return
        if len(x) < SR // 2:
            st.error("The clip is shorter than 0.5 s.")
            return
        st.session_state["diag"] = dict(x=x, label=label, seed_bytes=seed_bytes, pink=pink, trim=trim, regime=regime)

    diag = st.session_state.get("diag")
    if not diag:
        st.info("Choose a clip, set the options and press **Run diagnostic**.")
        return

    x0 = diag["x"].astype(np.float32)
    x = trim_silence(x0) if diag["trim"] else x0
    x = x[:N_SAMPLES]  # first four seconds, as in the pipeline
    if diag["pink"]:
        x = add_pink_noise(x, 10.0, seed=int.from_bytes(hashlib.md5(diag["seed_bytes"]).digest()[:4], "little"))
    x = (x - x.mean()) / (x.std() + 1e-8)

    # ---- real signal measurements
    st.markdown(f"**Clip:** {diag['label']} · regime: {diag['regime']} · pink noise: "
                f"{'on' if diag['pink'] else 'off'} · trimming: {'on' if diag['trim'] else 'off'}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Duration after processing", f"{len(x) / SR:.2f} s", delta=f"{(len(x) - min(len(x0), N_SAMPLES)) / SR:+.2f} s vs input",
              delta_color="off")
    m2.metric("Leading silence", f"{leading_silence_s(x):.2f} s",
              delta=f"{leading_silence_s(x) - leading_silence_s(x0[:N_SAMPLES]):+.2f} s", delta_color="off")
    m3.metric("Peak level", f"{np.max(np.abs(x)):.2f} σ")

    c1, c2 = st.columns(2)
    with c1:
        t = np.arange(len(x)) / SR
        step = max(1, len(x) // 4000)
        figw = go.Figure(go.Scatter(x=t[::step], y=x[::step], mode="lines", line=dict(color=STEEL, width=1)))
        figw.update_layout(title="Processed waveform (normalised)", xaxis_title="seconds", yaxis_title="amplitude")
        show_plot(figw)
    with c2:
        S, tt, ff = spectrogram_db(x)
        figs = go.Figure(go.Heatmap(z=S, x=tt, y=ff, colorscale="Cividis", zmin=S.max() - 80, zmax=S.max(),
                                    colorbar=dict(title="dB")))
        figs.update_layout(title="Spectrogram", xaxis_title="seconds", yaxis_title="Hz")
        show_plot(figs)

    # ---- illustrative scoring
    seed = int.from_bytes(hashlib.md5(diag["seed_bytes"]).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    base = float(rng.uniform(0.25, 0.75))                 # illustrative spoof score, deterministic per clip
    shift = 0.0
    if diag["pink"]:
        # Paper: clean-trained global fusion on pink noise keeps bona fide recall (0.997) but loses spoof recall (0.433),
        # i.e. scores move toward "bona fide"; after augmentation the operating point is balanced.
        shift = -0.18 if diag["regime"] == "clean-trained" else -0.03
    score = float(np.clip(base + shift, 0.01, 0.99))
    decision = "SPOOF" if score >= 0.5 else "BONA FIDE"
    s1, s2, s3 = st.columns(3)
    s1.metric("Simulated spoof score (illustrative)", f"{score:.2f}", delta=f"{shift:+.2f} from noise shift" if shift else None,
              delta_color="off", help="Pseudo-score seeded from the file, shifted as the paper reports for pink noise.")
    s2.metric("Decision at illustrative τ = 0.50", decision)
    key = "pink" if diag["pink"] else "clean"
    if diag["trim"] and not diag["pink"]:
        key = "trim"
    if diag["trim"] and diag["pink"]:
        ref = None  # the paper measured no combined condition
    else:
        ref = REF_EER.get((key, diag["regime"]))
    if ref:
        s3.metric("Reference EER from the paper", f"{ref[0]:.2f}%", help=f"Global fusion, {diag['regime']}: {ref[1]}.")
        s3.caption(ref[1])
    else:
        s3.metric("Reference EER from the paper", "not measured",
                  help="The paper has no measurement for this combination (e.g. trimming with an augmented model, "
                       "or trimming combined with pink noise).")

    # ---- layer weight distribution (illustrative)
    w = GF_WEIGHTS.copy()
    if diag["pink"]:
        w[8:] *= 1.4  # paper: noisy audio moves weight toward layers 9-12 for the channel-aware gate
    w = w / w.sum()
    figl = go.Figure(go.Bar(x=list(range(1, 13)), y=w, marker_color=[GOLD if i == int(np.argmax(w)) else STEEL for i in range(12)],
                            hovertemplate="Layer %{x}<br>weight %{y:.3f}<extra></extra>"))
    figl.add_hline(y=1 / 12, line_dash="dash", line_color=GRAY, annotation_text="uniform (fixed mean) 1/12")
    figl.update_layout(title="Illustrative layer-weight distribution (global-fusion profile"
                             + ("; upper layers up-weighted under noise)" if diag["pink"] else ")"),
                       xaxis_title="WavLM layer", yaxis_title="weight", xaxis=dict(dtick=1))
    show_plot(figl)
    st.caption("Profile approximated from the learned global-fusion weights (mass on layers 2–4). It is a fixed "
               "profile with a noise-dependent tilt, not the output of a trained model on your clip.")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    render_header()
    render_kpis()
    st.write("")
    t1, t2, t3, t4 = st.tabs([
        "⚡ 1. BDA Scale & Processing Benchmarks",
        "🧠 2. Layer-Wise & Fusion Analysis (RQ1 & RQ3)",
        "🛡️ 3. Robustness & Reliability Audits (RQ2 & RQ4)",
        "🎧 4. Live Audio Diagnostic Playground",
    ])
    with t1:
        tab_scale()
    with t2:
        tab_layers()
    with t3:
        tab_robustness()
    with t4:
        tab_playground()
    st.divider()
    st.caption("Source: project paper, 'Robustness of Frozen Self-Supervised Speech Representations Under Audio "
               "Degradation'. EER = equal error rate (lower is better). Development, official-evaluation, "
               "evaluation-subset and In-the-Wild results are different splits.")


main()
