"""
COM763 Advanced Machine Learning — Portfolio Task 1
AI-Based Real-Time Network Intrusion Detection System
Streamlit Web Application — app.py

Author  : Aruchunan Agilan (Agi)
Model   : Random Forest  |  F1: 97.24%  |  Recall: 94.86%
Dataset : CICIoT2023
"""

import json
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Network Intrusion Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2rem 2.5rem; border-radius: 12px;
        margin-bottom: 1.5rem; text-align: center;
    }
    .main-header h1 { color: #00d4ff; font-size: 2.2rem; margin: 0; }
    .main-header p  { color: #adb5bd; margin: 0.4rem 0 0; font-size: 1rem; }

    .metric-card {
        background: #1e1e2e; border: 1px solid #2d2d44;
        border-radius: 10px; padding: 1.2rem 1rem;
        text-align: center; margin-bottom: 0.5rem;
    }
    .metric-card .label { color: #adb5bd; font-size: 0.85rem; margin-bottom: 0.3rem; }
    .metric-card .value { font-size: 2rem; font-weight: 700; }
    .metric-card .value.green  { color: #00c853; }
    .metric-card .value.red    { color: #ff1744; }
    .metric-card .value.blue   { color: #00d4ff; }
    .metric-card .value.orange { color: #ff9100; }

    .status-safe   { background:#003300; border:2px solid #00c853;
                     border-radius:10px; padding:1rem 1.5rem;
                     color:#00c853; font-size:1.5rem; font-weight:700; text-align:center; }
    .status-threat { background:#330000; border:2px solid #ff1744;
                     border-radius:10px; padding:1rem 1.5rem;
                     color:#ff1744; font-size:1.5rem; font-weight:700; text-align:center; }

    .result-attack { background:#1a0000; border-left:5px solid #ff1744;
                     border-radius:8px; padding:1rem 1.5rem; margin:0.5rem 0; }
    .result-benign { background:#001a00; border-left:5px solid #00c853;
                     border-radius:8px; padding:1rem 1.5rem; margin:0.5rem 0; }
    .result-attack h3 { color:#ff1744; margin:0 0 0.3rem; }
    .result-benign h3 { color:#00c853; margin:0 0 0.3rem; }
    .result-attack p, .result-benign p { color:#ccc; margin:0; font-size:0.9rem; }

    .threat-row  { background:#1a0000 !important; color:#ff6b6b; }
    .benign-row  { background:#001a00 !important; color:#69db7c; }

    .sidebar-info { background:#1e1e2e; border-radius:8px;
                    padding:0.8rem; font-size:0.82rem; color:#adb5bd; }
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff, #0099cc);
        color: #000; font-weight: 700; border: none;
        border-radius: 8px; padding: 0.6rem 2rem;
        font-size: 1rem; width: 100%;
    }
    .upload-box {
        background: #1e1e2e; border: 2px dashed #2d2d44;
        border-radius: 12px; padding: 2rem; text-align: center;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# LOAD ARTIFACTS
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI model...")
def load_artifacts():
    model        = joblib.load('model.pkl')
    scaler       = joblib.load('scaler.pkl')
    encoder      = joblib.load('encoder.pkl')
    features     = joblib.load('features.pkl')
    proto_enc    = joblib.load('proto_encoder.pkl')
    with open('model_metadata.json') as f:
        metadata = json.load(f)
    return model, scaler, encoder, features, proto_enc, metadata

try:
    model, scaler, encoder, features, proto_enc, metadata = load_artifacts()
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    LOAD_ERROR   = str(e)

# ─────────────────────────────────────────────────────────────
# ATTACK INFO MAP
# ─────────────────────────────────────────────────────────────
ATTACK_INFO = {
    'Benign_Final'            : ('✅ Normal',          '#00c853', 'Normal network traffic.'),
    'DDoS-ACK_Fragmentation'  : ('⚠️ DDoS',            '#ff1744', 'ACK Fragmentation flood.'),
    'DDoS-ICMP_Flood'         : ('⚠️ DDoS',            '#ff1744', 'ICMP ping flood.'),
    'DDoS-ICMP_Fragmentation' : ('⚠️ DDoS',            '#ff1744', 'Fragmented ICMP flood.'),
    'DDoS-PSHACK_FLOOD'       : ('⚠️ DDoS',            '#ff1744', 'PSH+ACK TCP flood.'),
    'DDoS-RSTFINFLOOD'        : ('⚠️ DDoS',            '#ff1744', 'RST/FIN connection flood.'),
    'DDoS-SYN_Flood'          : ('⚠️ DDoS',            '#ff1744', 'SYN flood — exhausts TCP table.'),
    'DDoS-SynonymousIP_Flood' : ('⚠️ DDoS',            '#ff1744', 'Spoofed IP DDoS flood.'),
    'DDoS-TCP_Flood'          : ('⚠️ DDoS',            '#ff1744', 'High-volume TCP flood.'),
    'DDoS-UDP_Flood'          : ('⚠️ DDoS',            '#ff1744', 'UDP bandwidth flood.'),
    'DDoS-UDP_Fragmentation'  : ('⚠️ DDoS',            '#ff1744', 'Fragmented UDP flood.'),
    'DDoS-HTTP_Flood'         : ('⚠️ DDoS',            '#ff1744', 'HTTP GET/POST flood.'),
    'DDoS-SlowLoris'          : ('⚠️ DDoS',            '#ff1744', 'Slow HTTP connection attack.'),
    'DoS-SYN_Flood'           : ('⚠️ DoS',             '#ff1744', 'Single-source SYN flood.'),
    'DoS-TCP_Flood'           : ('⚠️ DoS',             '#ff1744', 'Single-source TCP flood.'),
    'DoS-UDP_Flood'           : ('⚠️ DoS',             '#ff1744', 'Single-source UDP flood.'),
    'DoS-HTTP_Flood'          : ('⚠️ DoS',             '#ff1744', 'Single-source HTTP flood.'),
    'Mirai-greeth_flood'      : ('🦠 Mirai',           '#ff1744', 'Mirai GRE Ethernet flood.'),
    'Mirai-greip_flood'       : ('🦠 Mirai',           '#ff1744', 'Mirai GRE IP flood.'),
    'Mirai-udpplain'          : ('🦠 Mirai',           '#ff1744', 'Mirai UDP plain flood.'),
    'MITM-ArpSpoofing'        : ('🔓 MITM',            '#ff9100', 'ARP spoofing intercept.'),
    'DNS_Spoofing'            : ('🔓 DNS Spoof',       '#ff9100', 'DNS cache poisoning.'),
    'Recon-HostDiscovery'     : ('🔍 Recon',           '#ff9100', 'Host discovery scan.'),
    'Recon-OSScan'            : ('🔍 Recon',           '#ff9100', 'OS fingerprinting.'),
    'Recon-PortScan'          : ('🔍 Recon',           '#ff9100', 'Port scan.'),
    'Recon-PingSweep'         : ('🔍 Recon',           '#ff9100', 'Ping sweep.'),
    'VulnerabilityScan'       : ('🔍 Vuln Scan',       '#ff9100', 'Automated vulnerability scan.'),
    'DictionaryBruteForce'    : ('🔑 Brute Force',     '#ff9100', 'Dictionary credential attack.'),
    'SqlInjection'            : ('💉 SQLi',            '#ff9100', 'SQL injection attempt.'),
    'XSS'                     : ('💉 XSS',             '#ff9100', 'Cross-site scripting.'),
    'CommandInjection'        : ('💉 CMDi',            '#ff9100', 'Command injection.'),
    'Backdoor_Malware'        : ('🦠 Malware',         '#ff1744', 'Backdoor malware detected.'),
    'BrowserHijacking'        : ('🦠 Malware',         '#ff1744', 'Browser hijacking.'),
    'Uploading_Attack'        : ('🦠 Malware',         '#ff1744', 'Malicious upload attempt.'),
}

def get_attack_info(label):
    return ATTACK_INFO.get(label, (f'⚠️ Attack', '#ff1744', 'Unknown attack type.'))

# ─────────────────────────────────────────────────────────────
# PREDICTION HELPER
# ─────────────────────────────────────────────────────────────
def predict_dataframe(df_input):
    """
    Takes a raw uploaded DataFrame, aligns features,
    scales, predicts binary + maps to attack label name.
    Returns df_input with added prediction columns.
    """
    # Encode Protocol Type if present
    if 'Protocol Type' in df_input.columns and proto_enc is not None:
        known = set(proto_enc.classes_)
        df_input['Protocol Type'] = df_input['Protocol Type'].apply(
            lambda x: x if str(x) in known else proto_enc.classes_[0]
        )
        df_input['Protocol Type'] = proto_enc.transform(df_input['Protocol Type'].astype(str))

    # Align to training feature order — fill missing with 0
    X = pd.DataFrame(columns=features)
    for col in features:
        if col in df_input.columns:
            X[col] = df_input[col].values
        else:
            X[col] = 0

    X = X.astype(float)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_scaled = scaler.transform(X)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0)

    binary_preds = model.predict(X_scaled)
    probas       = model.predict_proba(X_scaled)
    confidence   = np.max(probas, axis=1) * 100

    # Map binary prediction to label name
    label_names = []
    for pred in binary_preds:
        label_names.append('Benign_Final' if pred == 0 else 'Attack')

    df_out = df_input.copy()
    df_out['_binary_pred'] = binary_preds
    df_out['_label']       = label_names
    df_out['_confidence']  = confidence.round(2)
    return df_out, X_scaled

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ IDS Navigation")
    page = st.radio("", [
        "📊 Dashboard",
        "📁 CSV Traffic Analyser",
        "🔍 Manual Prediction",
        "📈 Model Performance"
    ], label_visibility="collapsed")

    st.markdown("---")
    if MODEL_LOADED:
        st.markdown("### Model Status")
        st.success(f"✅ {metadata['best_model_name']} Loaded")
        st.markdown(f"""
        <div class="sidebar-info">
        <b>Model:</b> {metadata['best_model_name']}<br>
        <b>F1 Score:</b> {metadata['best_f1']}%<br>
        <b>Recall:</b> {metadata['best_recall']}%<br>
        <b>Features:</b> {metadata['n_features']}<br>
        <b>Classes:</b> {metadata['n_classes']}<br>
        <b>Dataset:</b> CICIoT2023
        </div>
        """, unsafe_allow_html=True)
    else:
        st.error("❌ Model not loaded")

    st.markdown("---")
    st.markdown("""
    <div class="sidebar-info">
    <b>COM763</b> Advanced Machine Learning<br>
    Wrexham University<br><br>
    <b>Project:</b> AI Network Intrusion Detection System
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🛡️ AI Network Intrusion Detection System</h1>
    <p>Real-Time Cybersecurity Monitoring Powered by Machine Learning | CICIoT2023 Dataset</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_LOADED:
    st.error(f"❌ Model files not found. Ensure all .pkl files and model_metadata.json are present.\n\nError: {LOAD_ERROR}")
    st.stop()

# ═════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ═════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.markdown("## 📊 System Dashboard")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="label">🤖 Model</div>
            <div class="value blue" style="font-size:1.2rem">{metadata['best_model_name']}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card">
            <div class="label">🎯 F1 Score</div>
            <div class="value green">{metadata['best_f1']}%</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card">
            <div class="label">🔍 Recall</div>
            <div class="value green">{metadata['best_recall']}%</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card">
            <div class="label">📦 Train Samples</div>
            <div class="value blue" style="font-size:1.3rem">{metadata['train_rows']:,}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.markdown("### 🟢 System Status")
        st.markdown('<div class="status-safe">🛡️ SYSTEM ONLINE<br><span style="font-size:0.9rem;font-weight:400">AI Model Active & Ready</span></div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.metric("Features Used",    metadata['n_features'])
        st.metric("Attack Classes",   metadata['n_classes'])
        st.metric("Test Set Records", f"{metadata['test_rows']:,}")
        st.metric("Train/Test Split", "80% / 20%")

    with col_b:
        st.markdown("### 📡 Attack Category Distribution")
        cat_data = {
            'Category':     ['DDoS (12 types)', 'DoS (4 types)', 'Mirai Botnet', 'Reconnaissance', 'Web Attacks', 'MITM', 'Malware', 'Brute Force / Other', 'Benign'],
            'Records':      [153000, 51000, 45000, 14262, 9000, 6000, 7252, 6000, 12000],
        }
        cat_df = pd.DataFrame(cat_data)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#0e1117')
        colors = ['#ff1744','#ff1744','#ff1744','#ff9100','#ff9100','#ff9100','#e91e63','#ff9100','#00c853']
        bars = ax.barh(cat_df['Category'], cat_df['Records'], color=colors, edgecolor='#222')
        ax.set_xlabel('Records', color='#adb5bd')
        ax.set_title('CICIoT2023 Traffic by Category', color='white', fontweight='bold')
        ax.tick_params(colors='#adb5bd', labelsize=9)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
        for spine in ax.spines.values(): spine.set_edgecolor('#333')
        for bar, val in zip(bars, cat_df['Records']):
            ax.text(val+300, bar.get_y()+bar.get_height()/2, f'{val:,}', va='center', color='#adb5bd', fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.markdown("### 💡 How to Use This System")
    u1, u2, u3 = st.columns(3)
    with u1:
        st.info("**📁 CSV Traffic Analyser**\n\nUpload any CSV file of network flows. The AI analyses every row and shows a threat dashboard with attack breakdown, confidence scores, and a downloadable results report.")
    with u2:
        st.info("**🔍 Manual Prediction**\n\nEnter individual flow features manually or load a pre-set scenario (DDoS, Port Scan, Brute Force, Normal). Get instant prediction with confidence score.")
    with u3:
        st.info("**📈 Model Performance**\n\nView accuracy, precision, recall and F1 scores for all 4 trained models. Understand why Recall is the critical metric for intrusion detection.")

# ═════════════════════════════════════════════════════════════
# PAGE 2 — CSV TRAFFIC ANALYSER
# ═════════════════════════════════════════════════════════════
elif page == "📁 CSV Traffic Analyser":
    st.markdown("## 📁 CSV Network Traffic Analyser")
    st.markdown("Upload a CSV file of network flows. The model will **classify every row** and generate a full threat report.")

    # --- Format guide ---
    with st.expander("📋 Expected CSV Format — click to expand"):
        st.markdown("""
        Your CSV should contain network flow features. The model uses these columns:

        | Column | Type | Example |
        |---|---|---|
        | `Header_Length` | int | 40 |
        | `Protocol Type` | string | TCP |
        | `Time_To_Live` | int | 64 |
        | `Rate` | float | 100.5 |
        | `syn_flag_number` | int (0/1) | 1 |
        | `ack_flag_number` | int (0/1) | 1 |
        | `syn_count` | int | 5 |
        | `Tot sum` | float | 1500.0 |
        | `IAT` | float | 0.001 |
        | ... | ... | ... |

        **Missing columns** are filled with 0 automatically.
        You can also upload a **sample from CICIoT2023** directly — just drop the `label`/`source_folder`/`source_file` columns first.
        """)

        # Sample CSV download
        sample_data = pd.DataFrame([
            {'Header_Length':40,'Protocol Type':'TCP','Time_To_Live':64,'Rate':50.0,
             'fin_flag_number':0,'syn_flag_number':1,'rst_flag_number':0,'psh_flag_number':0,
             'ack_flag_number':1,'ece_flag_number':0,'cwr_flag_number':0,
             'ack_count':10,'syn_count':1,'fin_count':0,'rst_count':0,
             'HTTP':0,'HTTPS':1,'DNS':0,'Telnet':0,'SMTP':0,'SSH':0,'IRC':0,
             'TCP':1,'UDP':0,'DHCP':0,'ARP':0,'ICMP':0,'IGMP':0,'IPv':1,'LLC':0,
             'Tot sum':800.0,'Min':40.0,'Max':1500.0,'AVG':400.0,'Std':150.0,
             'Tot size':1500.0,'IAT':0.05,'Number':8,'Variance':225.0},
            {'Header_Length':20,'Protocol Type':'TCP','Time_To_Live':128,'Rate':50000.0,
             'fin_flag_number':0,'syn_flag_number':1,'rst_flag_number':1,'psh_flag_number':0,
             'ack_flag_number':0,'ece_flag_number':0,'cwr_flag_number':0,
             'ack_count':0,'syn_count':5000,'fin_count':0,'rst_count':200,
             'HTTP':0,'HTTPS':0,'DNS':0,'Telnet':0,'SMTP':0,'SSH':0,'IRC':0,
             'TCP':1,'UDP':0,'DHCP':0,'ARP':0,'ICMP':0,'IGMP':0,'IPv':1,'LLC':0,
             'Tot sum':200000.0,'Min':20.0,'Max':60.0,'AVG':40.0,'Std':5.0,
             'Tot size':200000.0,'IAT':0.00002,'Number':5000,'Variance':25.0},
        ])
        csv_sample = sample_data.to_csv(index=False)
        st.download_button("⬇️ Download Sample CSV Template",
                           data=csv_sample,
                           file_name="sample_network_traffic.csv",
                           mime="text/csv")

    st.markdown("---")

    # --- File uploader ---
    uploaded_file = st.file_uploader(
        "📂 Upload your network traffic CSV file",
        type=["csv"],
        help="Upload a CSV with network flow features. Max 200MB."
    )

    if uploaded_file is not None:
        try:
            df_raw = pd.read_csv(uploaded_file)
            st.success(f"✅ File loaded: **{uploaded_file.name}** — {len(df_raw):,} rows, {df_raw.shape[1]} columns")

            # Drop label columns if present (from CICIoT2023)
            drop_if_present = ['label', 'source_folder', 'source_file',
                                'binary_label', 'label_encoded', 'attack_category']
            df_clean = df_raw.drop(columns=[c for c in drop_if_present if c in df_raw.columns])

            # Row limit warning
            MAX_ROWS = 50000
            if len(df_clean) > MAX_ROWS:
                st.warning(f"⚠️ File has {len(df_clean):,} rows. Analysing first {MAX_ROWS:,} for performance.")
                df_clean = df_clean.head(MAX_ROWS)

            st.markdown("### Preview (first 5 rows)")
            st.dataframe(df_clean.head(), use_container_width=True)

            st.markdown("---")

            # --- Run analysis ---
            if st.button("🚀 Run Threat Analysis"):
                progress_bar = st.progress(0, text="Preprocessing features...")
                time.sleep(0.3)
                progress_bar.progress(30, text="Scaling features...")
                time.sleep(0.2)

                df_results, _ = predict_dataframe(df_clean.copy())

                progress_bar.progress(70, text="Generating threat report...")
                time.sleep(0.2)
                progress_bar.progress(100, text="Analysis complete!")
                time.sleep(0.3)
                progress_bar.empty()

                # ── Summary metrics ──
                n_total   = len(df_results)
                n_attack  = int((df_results['_binary_pred'] == 1).sum())
                n_benign  = int((df_results['_binary_pred'] == 0).sum())
                threat_pct = n_attack / n_total * 100
                avg_conf   = df_results['_confidence'].mean()

                st.markdown("---")
                st.markdown("## 🎯 Threat Analysis Report")

                # Status banner
                if n_attack == 0:
                    st.markdown('<div class="status-safe">🛡️ ALL CLEAR — No Threats Detected</div>', unsafe_allow_html=True)
                elif threat_pct > 50:
                    st.markdown(f'<div class="status-threat">🚨 HIGH THREAT LEVEL — {threat_pct:.1f}% of traffic flagged as attack</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="status-threat">⚠️ THREATS DETECTED — {n_attack:,} suspicious flows identified</div>', unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # Top metrics
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(f"""<div class="metric-card">
                        <div class="label">📦 Total Flows Analysed</div>
                        <div class="value blue" style="font-size:1.6rem">{n_total:,}</div>
                    </div>""", unsafe_allow_html=True)
                with m2:
                    st.markdown(f"""<div class="metric-card">
                        <div class="label">✅ Benign Flows</div>
                        <div class="value green" style="font-size:1.6rem">{n_benign:,}</div>
                    </div>""", unsafe_allow_html=True)
                with m3:
                    st.markdown(f"""<div class="metric-card">
                        <div class="label">🚨 Attack Flows</div>
                        <div class="value red" style="font-size:1.6rem">{n_attack:,}</div>
                    </div>""", unsafe_allow_html=True)
                with m4:
                    st.markdown(f"""<div class="metric-card">
                        <div class="label">📊 Avg Confidence</div>
                        <div class="value orange" style="font-size:1.6rem">{avg_conf:.1f}%</div>
                    </div>""", unsafe_allow_html=True)

                st.markdown("---")

                # ── Charts ──
                ch1, ch2 = st.columns(2)

                with ch1:
                    st.markdown("#### 🥧 Benign vs Attack Split")
                    fig, ax = plt.subplots(figsize=(5, 4))
                    fig.patch.set_facecolor('#0e1117')
                    ax.set_facecolor('#0e1117')
                    ax.pie([n_benign, n_attack],
                           labels=[f'Benign\n{n_benign:,}', f'Attack\n{n_attack:,}'],
                           colors=['#00c853', '#ff1744'],
                           autopct='%1.1f%%', startangle=90,
                           wedgeprops={'edgecolor':'#222','linewidth':2},
                           textprops={'color':'white','fontsize':10})
                    ax.set_title('Traffic Classification', color='white', fontweight='bold')
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

                with ch2:
                    st.markdown("#### 📊 Confidence Score Distribution")
                    fig, ax = plt.subplots(figsize=(5, 4))
                    fig.patch.set_facecolor('#0e1117')
                    ax.set_facecolor('#0e1117')
                    attack_conf = df_results[df_results['_binary_pred']==1]['_confidence']
                    benign_conf = df_results[df_results['_binary_pred']==0]['_confidence']
                    if len(benign_conf) > 0:
                        ax.hist(benign_conf, bins=30, color='#00c853', alpha=0.7, label='Benign', edgecolor='#222')
                    if len(attack_conf) > 0:
                        ax.hist(attack_conf, bins=30, color='#ff1744', alpha=0.7, label='Attack', edgecolor='#222')
                    ax.set_xlabel('Confidence (%)', color='#adb5bd')
                    ax.set_ylabel('Number of Flows', color='#adb5bd')
                    ax.set_title('Prediction Confidence', color='white', fontweight='bold')
                    ax.tick_params(colors='#adb5bd')
                    ax.legend(facecolor='#1e1e2e', labelcolor='white')
                    for spine in ax.spines.values(): spine.set_edgecolor('#333')
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

                # ── Attack type breakdown ──
                if n_attack > 0:
                    st.markdown("---")
                    st.markdown("#### 🗂️ Detected Threat Breakdown")

                    attack_rows = df_results[df_results['_binary_pred'] == 1]
                    # For binary model just show Attack count — all flagged as "Attack"
                    threat_summary = pd.DataFrame({
                        'Classification': ['🚨 Attack Traffic', '✅ Benign Traffic'],
                        'Count':          [n_attack, n_benign],
                        'Percentage':     [f'{n_attack/n_total*100:.1f}%', f'{n_benign/n_total*100:.1f}%'],
                        'Avg Confidence': [
                            f"{attack_rows['_confidence'].mean():.1f}%" if len(attack_rows)>0 else 'N/A',
                            f"{df_results[df_results['_binary_pred']==0]['_confidence'].mean():.1f}%" if n_benign>0 else 'N/A'
                        ]
                    })
                    st.dataframe(threat_summary, use_container_width=True, hide_index=True)

                    # Confidence by class bar
                    fig, ax = plt.subplots(figsize=(7, 3))
                    fig.patch.set_facecolor('#0e1117')
                    ax.set_facecolor('#0e1117')
                    classes  = ['Benign', 'Attack']
                    avg_conf_vals = [
                        df_results[df_results['_binary_pred']==0]['_confidence'].mean() if n_benign > 0 else 0,
                        df_results[df_results['_binary_pred']==1]['_confidence'].mean() if n_attack > 0 else 0,
                    ]
                    bars = ax.bar(classes, avg_conf_vals, color=['#00c853','#ff1744'], edgecolor='#222', width=0.4)
                    ax.set_ylabel('Avg Confidence (%)', color='#adb5bd')
                    ax.set_title('Average Prediction Confidence by Class', color='white', fontweight='bold')
                    ax.tick_params(colors='#adb5bd')
                    ax.set_ylim(0, 110)
                    for bar, val in zip(bars, avg_conf_vals):
                        ax.text(bar.get_x()+bar.get_width()/2, val+1,
                                f'{val:.1f}%', ha='center', color='white', fontweight='bold')
                    for spine in ax.spines.values(): spine.set_edgecolor('#333')
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

                # ── Full results table ──
                st.markdown("---")
                st.markdown("#### 📋 Full Prediction Table")

                display_df = df_results.copy()
                display_df['Prediction'] = display_df['_binary_pred'].map({0: '✅ Benign', 1: '🚨 Attack'})
                display_df['Confidence'] = display_df['_confidence'].astype(str) + '%'
                display_df = display_df.drop(columns=['_binary_pred','_label','_confidence'])

                # Move prediction columns to front
                pred_cols  = ['Prediction', 'Confidence']
                other_cols = [c for c in display_df.columns if c not in pred_cols]
                display_df = display_df[pred_cols + other_cols]

                st.dataframe(display_df, use_container_width=True, height=350)

                # ── Download results ──
                st.markdown("---")
                st.markdown("#### ⬇️ Download Results")
                dl1, dl2 = st.columns(2)

                with dl1:
                    csv_out = display_df.to_csv(index=False)
                    st.download_button(
                        label="⬇️ Download Full Results CSV",
                        data=csv_out,
                        file_name="ids_threat_report.csv",
                        mime="text/csv"
                    )

                with dl2:
                    # Summary report
                    summary_txt = f"""AI NETWORK INTRUSION DETECTION SYSTEM — THREAT REPORT
========================================================
File Analysed    : {uploaded_file.name}
Total Flows      : {n_total:,}
Benign Flows     : {n_benign:,} ({n_benign/n_total*100:.1f}%)
Attack Flows     : {n_attack:,} ({n_attack/n_total*100:.1f}%)
Avg Confidence   : {avg_conf:.2f}%
Model            : {metadata['best_model_name']}
Model F1 Score   : {metadata['best_f1']}%
Model Recall     : {metadata['best_recall']}%
Dataset          : CICIoT2023
========================================================
COM763 Advanced Machine Learning — Wrexham University
"""
                    st.download_button(
                        label="⬇️ Download Summary Report TXT",
                        data=summary_txt,
                        file_name="ids_summary_report.txt",
                        mime="text/plain"
                    )

        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            st.info("Make sure your CSV has numeric columns matching the CICIoT2023 feature format.")

    else:
        st.markdown("""
        <div class="upload-box">
            <h3 style="color:#00d4ff">📂 Upload a CSV file to begin analysis</h3>
            <p style="color:#adb5bd">Supports any network flow CSV with CICIoT2023-compatible features.<br>
            Missing columns are auto-filled with 0. Max 50,000 rows per analysis.</p>
        </div>
        """, unsafe_allow_html=True)
        st.info("💡 **Tip:** You can use a sample slice from the CICIoT2023 dataset CSV files directly — just upload one of the original .csv files from the dataset folder.")

# ═════════════════════════════════════════════════════════════
# PAGE 3 — MANUAL PREDICTION
# ═════════════════════════════════════════════════════════════
elif page == "🔍 Manual Prediction":
    st.markdown("## 🔍 Manual Traffic Prediction")
    st.markdown("Enter individual network flow features or load a pre-set scenario.")

    DEFAULTS = {
        'Header_Length':40,'Protocol Type':'TCP','Time_To_Live':64,'Rate':100.0,
        'fin_flag_number':0,'syn_flag_number':1,'rst_flag_number':0,'psh_flag_number':0,
        'ack_flag_number':1,'ece_flag_number':0,'cwr_flag_number':0,
        'ack_count':5,'syn_count':1,'fin_count':0,'rst_count':0,
        'HTTP':0,'HTTPS':0,'DNS':0,'Telnet':0,'SMTP':0,'SSH':0,'IRC':0,
        'TCP':1,'UDP':0,'DHCP':0,'ARP':0,'ICMP':0,'IGMP':0,'IPv':1,'LLC':0,
        'Tot sum':500.0,'Min':40.0,'Max':1500.0,'AVG':300.0,'Std':150.0,
        'Tot size':1500.0,'IAT':0.01,'Number':10,'Variance':225.0,
    }

    SCENARIOS = {
        "Normal Web Browsing":        {'Rate':50.0,'syn_flag_number':1,'ack_flag_number':1,'syn_count':1,'ack_count':10,'HTTPS':1,'TCP':1,'Tot sum':800.0,'AVG':400.0,'IAT':0.05,'Number':8},
        "DDoS SYN Flood Attack":      {'Rate':50000.0,'syn_flag_number':1,'ack_flag_number':0,'syn_count':5000,'ack_count':0,'TCP':1,'Tot sum':200000.0,'AVG':40.0,'IAT':0.00002,'Number':5000,'rst_flag_number':1,'rst_count':200},
        "Port Scan / Reconnaissance": {'Rate':500.0,'syn_flag_number':1,'rst_flag_number':1,'syn_count':100,'rst_count':100,'TCP':1,'Tot sum':6000.0,'AVG':60.0,'IAT':0.002,'Number':100},
        "Brute Force Attack":         {'Rate':200.0,'syn_flag_number':1,'ack_flag_number':1,'syn_count':50,'ack_count':50,'SSH':1,'TCP':1,'Tot sum':10000.0,'AVG':200.0,'IAT':0.005,'Number':50},
        "Mirai UDP Flood":            {'Rate':100000.0,'UDP':1,'TCP':0,'syn_flag_number':0,'ack_flag_number':0,'syn_count':0,'ack_count':0,'Tot sum':500000.0,'AVG':500.0,'IAT':0.00001,'Number':10000},
    }

    scenario = st.selectbox("⚡ Load pre-set scenario:",
        ["Custom (manual input)"] + list(SCENARIOS.keys()))

    D = DEFAULTS.copy()
    if scenario != "Custom (manual input)":
        D.update(SCENARIOS[scenario])
        st.info(f"✅ Loaded: **{scenario}**")

    proto_options = list(proto_enc.classes_) if proto_enc else ['TCP','UDP','ARP','ICMP']

    with st.form("manual_form"):
        st.markdown("#### 📡 Protocol & Timing")
        c1, c2, c3 = st.columns(3)
        with c1:
            protocol_type = st.selectbox("Protocol Type", proto_options,
                index=proto_options.index(D['Protocol Type']) if D['Protocol Type'] in proto_options else 0)
            header_length = st.number_input("Header Length", value=int(D['Header_Length']), min_value=0)
        with c2:
            ttl  = st.number_input("Time To Live", value=int(D['Time_To_Live']), min_value=0, max_value=255)
            rate = st.number_input("Flow Rate (pkt/s)", value=float(D['Rate']), min_value=0.0, format="%.4f")
        with c3:
            iat      = st.number_input("IAT", value=float(D['IAT']), min_value=0.0, format="%.6f")
            variance = st.number_input("Variance", value=float(D['Variance']), min_value=0.0)

        st.markdown("#### 🚩 TCP Flags")
        f1,f2,f3,f4 = st.columns(4)
        syn_flag = f1.number_input("SYN", value=int(D['syn_flag_number']), min_value=0, max_value=1)
        ack_flag = f1.number_input("ACK", value=int(D['ack_flag_number']), min_value=0, max_value=1)
        fin_flag = f2.number_input("FIN", value=int(D['fin_flag_number']), min_value=0, max_value=1)
        rst_flag = f2.number_input("RST", value=int(D['rst_flag_number']), min_value=0, max_value=1)
        psh_flag = f3.number_input("PSH", value=int(D['psh_flag_number']), min_value=0, max_value=1)
        ece_flag = f3.number_input("ECE", value=int(D['ece_flag_number']), min_value=0, max_value=1)
        cwr_flag = f4.number_input("CWR", value=int(D['cwr_flag_number']), min_value=0, max_value=1)

        st.markdown("#### 📊 Counts & Stats")
        s1,s2,s3 = st.columns(3)
        syn_count = s1.number_input("SYN Count",  value=int(D['syn_count']),  min_value=0)
        ack_count = s1.number_input("ACK Count",  value=int(D['ack_count']),  min_value=0)
        fin_count = s1.number_input("FIN Count",  value=int(D['fin_count']),  min_value=0)
        rst_count = s1.number_input("RST Count",  value=int(D['rst_count']),  min_value=0)
        tot_sum   = s2.number_input("Tot Sum",     value=float(D['Tot sum']),  min_value=0.0)
        tot_size  = s2.number_input("Tot Size",    value=float(D['Tot size']), min_value=0.0)
        number    = s2.number_input("Num Packets", value=int(D['Number']),     min_value=0)
        pkt_min   = s3.number_input("Min Pkt",     value=float(D['Min']),      min_value=0.0)
        pkt_max   = s3.number_input("Max Pkt",     value=float(D['Max']),      min_value=0.0)
        pkt_avg   = s3.number_input("Avg Pkt",     value=float(D['AVG']),      min_value=0.0)
        pkt_std   = s3.number_input("Std Pkt",     value=float(D['Std']),      min_value=0.0)

        st.markdown("#### 🌐 Protocol Flags")
        p1,p2,p3,p4,p5 = st.columns(5)
        http  = p1.number_input("HTTP",   value=int(D['HTTP']),   min_value=0, max_value=1)
        https = p1.number_input("HTTPS",  value=int(D['HTTPS']),  min_value=0, max_value=1)
        igmp  = p1.number_input("IGMP",   value=int(D['IGMP']),   min_value=0, max_value=1)
        dns   = p2.number_input("DNS",    value=int(D['DNS']),    min_value=0, max_value=1)
        ssh   = p2.number_input("SSH",    value=int(D['SSH']),    min_value=0, max_value=1)
        smtp  = p2.number_input("SMTP",   value=int(D['SMTP']),   min_value=0, max_value=1)
        tcp_f = p3.number_input("TCP",    value=int(D['TCP']),    min_value=0, max_value=1)
        udp_f = p3.number_input("UDP",    value=int(D['UDP']),    min_value=0, max_value=1)
        telnet= p3.number_input("Telnet", value=int(D['Telnet']), min_value=0, max_value=1)
        icmp  = p4.number_input("ICMP",   value=int(D['ICMP']),   min_value=0, max_value=1)
        arp   = p4.number_input("ARP",    value=int(D['ARP']),    min_value=0, max_value=1)
        irc   = p4.number_input("IRC",    value=int(D['IRC']),    min_value=0, max_value=1)
        ipv   = p5.number_input("IPv",    value=int(D['IPv']),    min_value=0, max_value=1)
        dhcp  = p5.number_input("DHCP",   value=int(D['DHCP']),   min_value=0, max_value=1)
        llc   = p5.number_input("LLC",    value=int(D['LLC']),    min_value=0, max_value=1)

        submitted = st.form_submit_button("🔍 Analyse This Flow")

    if submitted:
        try:
            proto_enc_val = proto_enc.transform([protocol_type])[0] if proto_enc else 0
        except:
            proto_enc_val = 0

        input_dict = {
            'Header_Length':header_length,'Protocol Type':proto_enc_val,'Time_To_Live':ttl,
            'Rate':rate,'fin_flag_number':fin_flag,'syn_flag_number':syn_flag,
            'rst_flag_number':rst_flag,'psh_flag_number':psh_flag,'ack_flag_number':ack_flag,
            'ece_flag_number':ece_flag,'cwr_flag_number':cwr_flag,'ack_count':ack_count,
            'syn_count':syn_count,'fin_count':fin_count,'rst_count':rst_count,
            'HTTP':http,'HTTPS':https,'DNS':dns,'Telnet':telnet,'SMTP':smtp,'SSH':ssh,
            'IRC':irc,'TCP':tcp_f,'UDP':udp_f,'DHCP':dhcp,'ARP':arp,'ICMP':icmp,
            'IGMP':igmp,'IPv':ipv,'LLC':llc,'Tot sum':tot_sum,'Min':pkt_min,
            'Max':pkt_max,'AVG':pkt_avg,'Std':pkt_std,'Tot size':tot_size,
            'IAT':iat,'Number':number,'Variance':variance,
        }

        X_in = np.array([[input_dict.get(f, 0) for f in features]])
        X_in = np.nan_to_num(X_in, nan=0.0)
        X_scaled = scaler.transform(X_in)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0)

        pred   = model.predict(X_scaled)[0]
        probas = model.predict_proba(X_scaled)[0]
        conf   = max(probas) * 100

        st.markdown("---")
        st.markdown("## 🎯 Result")
        r1, r2 = st.columns([2, 1])
        with r1:
            if pred == 0:
                st.markdown('<div class="result-benign"><h3>✅ BENIGN TRAFFIC — No Threat Detected</h3><p>This network flow shows normal traffic behaviour. No attack signatures found.</p></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="result-attack"><h3>🚨 ATTACK TRAFFIC DETECTED</h3><p>This network flow matches attack traffic patterns. Immediate investigation recommended.</p></div>', unsafe_allow_html=True)
            st.progress(int(conf))
            mc1, mc2 = st.columns(2)
            mc1.metric("Confidence", f"{conf:.2f}%")
            mc2.metric("Classification", "✅ Benign" if pred == 0 else "🚨 Attack")
        with r2:
            fig, ax = plt.subplots(figsize=(4, 4))
            fig.patch.set_facecolor('#0e1117')
            ax.set_facecolor('#0e1117')
            colors_p = ['#00c853','#ff1744'] if pred==0 else ['#ff1744','#00c853']
            ax.pie(probas, labels=['Attack','Benign'], colors=colors_p,
                   autopct='%1.1f%%', startangle=90,
                   wedgeprops={'edgecolor':'#333','linewidth':2},
                   textprops={'color':'white','fontsize':10})
            ax.set_title('Class Probability', color='white', fontweight='bold')
            st.pyplot(fig)
            plt.close()

# ═════════════════════════════════════════════════════════════
# PAGE 4 — MODEL PERFORMANCE
# ═════════════════════════════════════════════════════════════
elif page == "📈 Model Performance":
    st.markdown("## 📈 Model Performance Analysis")
    st.markdown("Evaluation on held-out test set — **57,879 records (20% of CICIoT2023)**.")

    all_results = metadata.get('all_results', {})

    if all_results:
        st.markdown("### 📊 Model Comparison Table")
        res_df = pd.DataFrame(all_results).T.reset_index()
        res_df.columns = ['Model','Accuracy (%)','Precision (%)','Recall (%)','F1 Score (%)','ROC-AUC (%)','Train Time (s)']
        res_df = res_df.sort_values('F1 Score (%)', ascending=False)

        def highlight_best(row):
            if row['Model'] == metadata['best_model_name']:
                return ['background-color:#003300;color:#00c853']*len(row)
            return ['']*len(row)

        st.dataframe(res_df.style.apply(highlight_best, axis=1), use_container_width=True, hide_index=True)
        st.success(f"🏆 Selected: **{metadata['best_model_name']}** — F1: {metadata['best_f1']}% | Recall: {metadata['best_recall']}%")

        st.markdown("---")
        st.markdown("### 📊 Performance Chart")
        metrics_plot = ['Accuracy','Precision','Recall','F1 Score']
        model_names  = list(all_results.keys())
        x = np.arange(len(model_names))
        w = 0.18
        clr = ['#4daf4a','#377eb8','#ff7f00','#e41a1c']

        fig, ax = plt.subplots(figsize=(12, 5))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#0e1117')
        for i, (metric, color) in enumerate(zip(metrics_plot, clr)):
            vals = [float(all_results[m].get(metric, 0)) for m in model_names]
            bars = ax.bar(x+i*w, vals, w, label=metric, color=color, alpha=0.85, edgecolor='#333')
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                        f'{val:.1f}', ha='center', va='bottom', color='white', fontsize=7.5, fontweight='bold')
        ax.set_xticks(x+w*1.5)
        ax.set_xticklabels(model_names, color='white', fontsize=11)
        ax.set_ylabel('Score (%)', color='#adb5bd')
        ax.set_ylim(0, 115)
        ax.set_title('All Models — Performance Comparison', color='white', fontsize=12, fontweight='bold')
        ax.tick_params(colors='#adb5bd')
        ax.legend(fontsize=9, facecolor='#1e1e2e', labelcolor='white')
        ax.axhline(y=90, color='gray', linestyle='--', alpha=0.4)
        for spine in ax.spines.values(): spine.set_edgecolor('#333')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    best = all_results.get(metadata['best_model_name'], {})
    st.markdown("### 🏆 Best Model Metrics")
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("✅ Accuracy",  f"{best.get('Accuracy','N/A')}%")
    m2.metric("🎯 Precision", f"{best.get('Precision','N/A')}%")
    m3.metric("🔍 Recall",    f"{best.get('Recall','N/A')}%", delta="Primary IDS metric")
    m4.metric("⚖️ F1 Score",  f"{best.get('F1 Score','N/A')}%")

    st.markdown("---")
    st.markdown("### 📖 Why These Metrics Matter in Cybersecurity")
    st.markdown("""
    | Metric | IDS Importance |
    |---|---|
    | **Recall** | ⭐ Most critical — a missed attack (False Negative) means the attacker succeeds undetected |
    | **Precision** | High precision = fewer false alarms for the security team to investigate |
    | **F1 Score** | Harmonic mean of Precision + Recall — primary model selection criterion |
    | **Accuracy** | Overall correctness — can be misleading with 24.5:1 class imbalance |
    | **ROC-AUC** | Overall discriminative ability across all classification thresholds |

    > The Random Forest model achieves **{recall}% Recall** — meaning it correctly flags **{recall}% of all real attacks** in the test set.
    """.format(recall=metadata['best_recall']))
