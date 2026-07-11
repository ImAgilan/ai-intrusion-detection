"""
COM763 Advanced Machine Learning — Portfolio Task 1
AI-Based Real-Time Network Intrusion Detection System
Streamlit Web Application — app.py

Author  : Aruchunan Agilan (Agi)
Model   : Random Forest  |  F1: 97.24%  |  Recall: 94.86%
Dataset : CICIoT2023
"""

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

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
        padding: 2rem 2.5rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .main-header h1 { color: #00d4ff; font-size: 2.2rem; margin: 0; }
    .main-header p  { color: #adb5bd; margin: 0.4rem 0 0; font-size: 1rem; }

    .metric-card {
        background: #1e1e2e;
        border: 1px solid #2d2d44;
        border-radius: 10px;
        padding: 1.2rem 1rem;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .metric-card .label { color: #adb5bd; font-size: 0.85rem; margin-bottom: 0.3rem; }
    .metric-card .value { font-size: 2rem; font-weight: 700; }
    .metric-card .value.green  { color: #00c853; }
    .metric-card .value.red    { color: #ff1744; }
    .metric-card .value.blue   { color: #00d4ff; }
    .metric-card .value.orange { color: #ff9100; }

    .status-safe   { background:#003300; border:2px solid #00c853;
                     border-radius:10px; padding:1rem 1.5rem;
                     color:#00c853; font-size:1.5rem; font-weight:700;
                     text-align:center; }
    .status-threat { background:#330000; border:2px solid #ff1744;
                     border-radius:10px; padding:1rem 1.5rem;
                     color:#ff1744; font-size:1.5rem; font-weight:700;
                     text-align:center; }

    .result-attack { background:#1a0000; border-left:5px solid #ff1744;
                     border-radius:8px; padding:1rem 1.5rem; margin:1rem 0; }
    .result-benign { background:#001a00; border-left:5px solid #00c853;
                     border-radius:8px; padding:1rem 1.5rem; margin:1rem 0; }
    .result-attack h3 { color:#ff1744; margin:0 0 0.3rem; }
    .result-benign h3 { color:#00c853; margin:0 0 0.3rem; }
    .result-attack p, .result-benign p { color:#ccc; margin:0; font-size:0.9rem; }

    .sidebar-info { background:#1e1e2e; border-radius:8px;
                    padding:0.8rem; font-size:0.82rem; color:#adb5bd; }

    div[data-testid="stSelectbox"] label,
    div[data-testid="stNumberInput"] label { color: #ccc !important; }
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff, #0099cc);
        color: #000; font-weight: 700; border: none;
        border-radius: 8px; padding: 0.6rem 2rem; font-size: 1rem;
        width: 100%; cursor: pointer;
    }
    .stButton > button:hover { opacity: 0.9; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# LOAD ARTIFACTS
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI model...")
def load_artifacts():
    model         = joblib.load('model.pkl')
    scaler        = joblib.load('scaler.pkl')
    encoder       = joblib.load('encoder.pkl')
    features      = joblib.load('features.pkl')
    proto_enc     = joblib.load('proto_encoder.pkl')
    with open('model_metadata.json') as f:
        metadata  = json.load(f)
    return model, scaler, encoder, features, proto_enc, metadata

try:
    model, scaler, encoder, features, proto_enc, metadata = load_artifacts()
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    LOAD_ERROR   = str(e)

# ─────────────────────────────────────────────────────────────
# ATTACK CATEGORY MAPPING
# ─────────────────────────────────────────────────────────────
ATTACK_SEVERITY = {
    'Benign_Final'           : ('✅ Normal Traffic',      'green',  'No threat detected.'),
    'DDoS-ACK_Fragmentation' : ('⚠️ DDoS Attack',         'red',    'Distributed Denial of Service via ACK Fragmentation.'),
    'DDoS-ICMP_Flood'        : ('⚠️ DDoS Attack',         'red',    'ICMP Flood — overwhelms target with ping packets.'),
    'DDoS-ICMP_Fragmentation': ('⚠️ DDoS Attack',         'red',    'Fragmented ICMP packets to evade detection.'),
    'DDoS-PSHACK_FLOOD'      : ('⚠️ DDoS Attack',         'red',    'PSH+ACK flood targeting TCP connections.'),
    'DDoS-RSTFINFLOOD'       : ('⚠️ DDoS Attack',         'red',    'RST/FIN flood to terminate victim connections.'),
    'DDoS-SYN_Flood'         : ('⚠️ DDoS Attack',         'red',    'SYN flood exhausts TCP half-open connection table.'),
    'DDoS-SynonymousIP_Flood': ('⚠️ DDoS Attack',         'red',    'DDoS with spoofed/synonymous IP addresses.'),
    'DDoS-TCP_Flood'         : ('⚠️ DDoS Attack',         'red',    'High-volume TCP packet flood.'),
    'DDoS-UDP_Flood'         : ('⚠️ DDoS Attack',         'red',    'UDP flood saturates network bandwidth.'),
    'DDoS-UDP_Fragmentation' : ('⚠️ DDoS Attack',         'red',    'Fragmented UDP packets bypass firewall rules.'),
    'DDoS-HTTP_Flood'        : ('⚠️ DDoS Attack',         'red',    'HTTP GET/POST flood targeting web servers.'),
    'DDoS-SlowLoris'         : ('⚠️ DDoS Attack',         'red',    'Slow HTTP attack keeping connections open.'),
    'DoS-SYN_Flood'          : ('⚠️ DoS Attack',          'red',    'Single-source SYN flood.'),
    'DoS-TCP_Flood'          : ('⚠️ DoS Attack',          'red',    'Single-source TCP flood.'),
    'DoS-UDP_Flood'          : ('⚠️ DoS Attack',          'red',    'Single-source UDP flood.'),
    'DoS-HTTP_Flood'         : ('⚠️ DoS Attack',          'red',    'HTTP flood from single source.'),
    'Mirai-greeth_flood'     : ('🦠 Mirai Botnet',        'red',    'Mirai botnet GRE Ethernet flood.'),
    'Mirai-greip_flood'      : ('🦠 Mirai Botnet',        'red',    'Mirai botnet GRE IP flood.'),
    'Mirai-udpplain'         : ('🦠 Mirai Botnet',        'red',    'Mirai botnet plain UDP flood.'),
    'MITM-ArpSpoofing'       : ('🔓 MITM Attack',         'orange', 'ARP spoofing to intercept network traffic.'),
    'DNS_Spoofing'           : ('🔓 DNS Spoofing',        'orange', 'Poisoning DNS cache to redirect traffic.'),
    'Recon-HostDiscovery'    : ('🔍 Reconnaissance',      'orange', 'Host discovery scan mapping the network.'),
    'Recon-OSScan'           : ('🔍 Reconnaissance',      'orange', 'OS fingerprinting scan.'),
    'Recon-PortScan'         : ('🔍 Reconnaissance',      'orange', 'Port scan identifying open services.'),
    'Recon-PingSweep'        : ('🔍 Reconnaissance',      'orange', 'Ping sweep across IP range.'),
    'VulnerabilityScan'      : ('🔍 Reconnaissance',      'orange', 'Automated vulnerability scanner detected.'),
    'DictionaryBruteForce'   : ('🔑 Brute Force',         'orange', 'Dictionary-based credential brute force.'),
    'SqlInjection'           : ('💉 Web Attack',          'orange', 'SQL injection attempt against web application.'),
    'XSS'                    : ('💉 Web Attack',          'orange', 'Cross-site scripting attack.'),
    'CommandInjection'       : ('💉 Web Attack',          'orange', 'OS command injection attempt.'),
    'Backdoor_Malware'       : ('🦠 Malware',             'red',    'Backdoor malware communication detected.'),
    'BrowserHijacking'       : ('🦠 Malware',             'red',    'Browser hijacking malware activity.'),
    'Uploading_Attack'       : ('🦠 Malware',             'red',    'Malicious file upload attempt.'),
}

def get_attack_info(label_name):
    return ATTACK_SEVERITY.get(label_name, (f'⚠️ {label_name}', 'red', 'Unknown attack type detected.'))

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ IDS Navigation")
    page = st.radio("", ["📊 Dashboard", "🔍 Predict Traffic", "📈 Model Performance"], label_visibility="collapsed")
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
        <b>Train rows:</b> {metadata['train_rows']:,}<br>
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
    <b>Project:</b> AI-Based Real-Time Network Intrusion Detection System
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

# ═════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ═════════════════════════════════════════════════════════════
if page == "📊 Dashboard":

    if not MODEL_LOADED:
        st.error(f"Model files not found. Ensure model.pkl, scaler.pkl, encoder.pkl, features.pkl, proto_encoder.pkl, model_metadata.json are in the same directory.\n\nError: {LOAD_ERROR}")
        st.stop()

    st.markdown("## 📊 System Dashboard")

    # --- Top metrics ---
    all_results = metadata.get('all_results', {})
    rf_metrics  = all_results.get('Random Forest', {})

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="metric-card">
            <div class="label">🤖 Selected Model</div>
            <div class="value blue" style="font-size:1.3rem">{metadata['best_model_name']}</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="metric-card">
            <div class="label">🎯 F1 Score</div>
            <div class="value green">{metadata['best_f1']}%</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="metric-card">
            <div class="label">🔍 Recall (Attack Detection)</div>
            <div class="value green">{metadata['best_recall']}%</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="metric-card">
            <div class="label">📦 Training Samples</div>
            <div class="value blue" style="font-size:1.4rem">{metadata['train_rows']:,}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # --- System status + Dataset info ---
    col_a, col_b = st.columns([1, 2])

    with col_a:
        st.markdown("### 🟢 System Status")
        st.markdown('<div class="status-safe">🛡️ SYSTEM ONLINE<br><span style="font-size:0.9rem;font-weight:400">AI Model Active & Ready</span></div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.metric("Features Used",     metadata['n_features'])
        st.metric("Attack Classes",    metadata['n_classes'])
        st.metric("Test Set Size",     f"{metadata['test_rows']:,} records")
        st.metric("Train/Test Split",  "80% / 20%")

    with col_b:
        st.markdown("### 📡 CICIoT2023 Dataset — Attack Category Overview")
        category_data = {
            'Category':      ['DDoS', 'DoS', 'Mirai Botnet', 'Reconnaissance', 'Web Attacks', 'MITM', 'Malware', 'Other', 'Benign'],
            'Record Count':  [153000, 51000, 45000, 14262, 9000, 6000, 7252, 9000, 12000],
            'Threat Level':  ['Critical', 'Critical', 'Critical', 'Medium', 'Medium', 'Medium', 'High', 'Medium', 'None']
        }
        cat_df = pd.DataFrame(category_data)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#0e1117')
        colors = ['#ff1744','#ff1744','#ff1744','#ff9100','#ff9100','#ff9100','#e91e63','#ff9100','#00c853']
        bars = ax.barh(cat_df['Category'], cat_df['Record Count'], color=colors, edgecolor='#333')
        ax.set_xlabel('Number of Records', color='#adb5bd', fontsize=10)
        ax.set_title('Traffic Distribution by Category', color='white', fontsize=11, fontweight='bold')
        ax.tick_params(colors='#adb5bd', labelsize=9)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
        for spine in ax.spines.values(): spine.set_edgecolor('#333')
        for bar, val in zip(bars, cat_df['Record Count']):
            ax.text(val + 500, bar.get_y() + bar.get_height()/2,
                    f'{val:,}', va='center', color='#adb5bd', fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # --- Attack types table ---
    st.markdown("### 🗂️ Attack Types Monitored (CICIoT2023 — 34 Classes)")
    attack_table = pd.DataFrame([
        {'Category': 'DDoS',          'Attack Types': 'ACK Fragmentation, ICMP Flood, ICMP Fragmentation, PSHACK Flood, RSTFIN Flood, SYN Flood, SynonymousIP Flood, TCP Flood, UDP Flood, UDP Fragmentation, HTTP Flood, SlowLoris'},
        {'Category': 'DoS',           'Attack Types': 'SYN Flood, TCP Flood, UDP Flood, HTTP Flood'},
        {'Category': 'Mirai Botnet',  'Attack Types': 'greeth_flood, greip_flood, udpplain'},
        {'Category': 'Reconnaissance','Attack Types': 'Host Discovery, OS Scan, Port Scan, Ping Sweep, Vulnerability Scan'},
        {'Category': 'Web Attacks',   'Attack Types': 'SQL Injection, XSS, Command Injection'},
        {'Category': 'MITM',          'Attack Types': 'ARP Spoofing'},
        {'Category': 'Malware',       'Attack Types': 'Backdoor Malware, Browser Hijacking, Uploading Attack'},
        {'Category': 'Other',         'Attack Types': 'DNS Spoofing, Dictionary Brute Force'},
        {'Category': 'Benign',        'Attack Types': 'Normal network traffic'},
    ])
    st.dataframe(attack_table, use_container_width=True, hide_index=True)

# ═════════════════════════════════════════════════════════════
# PAGE 2 — PREDICTION
# ═════════════════════════════════════════════════════════════
elif page == "🔍 Predict Traffic":

    if not MODEL_LOADED:
        st.error("Model files not found. Please check your directory.")
        st.stop()

    st.markdown("## 🔍 Network Traffic Analyser")
    st.markdown("Enter network flow features below to classify traffic as **Benign** or an **Attack type**.")

    # --- Feature defaults for demo ---
    FEATURE_DEFAULTS = {
        'Header_Length'    : 40,
        'Protocol Type'    : 'TCP',
        'Time_To_Live'     : 64,
        'Rate'             : 100.0,
        'fin_flag_number'  : 0,
        'syn_flag_number'  : 1,
        'rst_flag_number'  : 0,
        'psh_flag_number'  : 0,
        'ack_flag_number'  : 1,
        'ece_flag_number'  : 0,
        'cwr_flag_number'  : 0,
        'ack_count'        : 5,
        'syn_count'        : 1,
        'fin_count'        : 0,
        'rst_count'        : 0,
        'HTTP'             : 0,
        'HTTPS'            : 0,
        'DNS'              : 0,
        'Telnet'           : 0,
        'SMTP'             : 0,
        'SSH'              : 0,
        'IRC'              : 0,
        'TCP'              : 1,
        'UDP'              : 0,
        'DHCP'             : 0,
        'ARP'              : 0,
        'ICMP'             : 0,
        'IGMP'             : 0,
        'IPv'              : 1,
        'LLC'              : 0,
        'Tot sum'          : 500.0,
        'Min'              : 40.0,
        'Max'              : 1500.0,
        'AVG'              : 300.0,
        'Std'              : 150.0,
        'Tot size'         : 1500.0,
        'IAT'              : 0.01,
        'Number'           : 10,
        'Variance'         : 225.0,
    }

    # --- Quick scenario loader ---
    st.markdown("### ⚡ Quick Scenario Loader")
    scenario = st.selectbox("Load a pre-set traffic scenario:",
        ["Custom (manual input)", "Normal Web Browsing", "DDoS SYN Flood Attack", "Port Scan / Reconnaissance", "Brute Force Attack"])

    scenarios = {
        "Normal Web Browsing": {
            'Rate': 50.0, 'syn_flag_number': 1, 'ack_flag_number': 1,
            'syn_count': 1, 'ack_count': 10, 'HTTPS': 1, 'TCP': 1,
            'Tot sum': 800.0, 'AVG': 400.0, 'IAT': 0.05, 'Number': 8
        },
        "DDoS SYN Flood Attack": {
            'Rate': 50000.0, 'syn_flag_number': 1, 'ack_flag_number': 0,
            'syn_count': 5000, 'ack_count': 0, 'TCP': 1,
            'Tot sum': 200000.0, 'AVG': 40.0, 'IAT': 0.00002, 'Number': 5000,
            'rst_flag_number': 1, 'rst_count': 200
        },
        "Port Scan / Reconnaissance": {
            'Rate': 500.0, 'syn_flag_number': 1, 'rst_flag_number': 1,
            'syn_count': 100, 'rst_count': 100, 'TCP': 1,
            'Tot sum': 6000.0, 'AVG': 60.0, 'IAT': 0.002, 'Number': 100
        },
        "Brute Force Attack": {
            'Rate': 200.0, 'syn_flag_number': 1, 'ack_flag_number': 1,
            'syn_count': 50, 'ack_count': 50, 'SSH': 1, 'TCP': 1,
            'Tot sum': 10000.0, 'AVG': 200.0, 'IAT': 0.005, 'Number': 50
        },
    }

    if scenario != "Custom (manual input)":
        for k, v in scenarios[scenario].items():
            FEATURE_DEFAULTS[k] = v
        st.info(f"✅ Scenario loaded: **{scenario}**. Values pre-filled below. Click Analyse to predict.")

    st.markdown("---")
    st.markdown("### 🛠️ Feature Input")

    # --- Build input form ---
    proto_options = list(proto_enc.classes_) if proto_enc else ['TCP', 'UDP', 'ARP', 'ICMP', 'IGMP', 'LLC', 'IPv', 'DHCP', 'DNS']

    with st.form("prediction_form"):
        st.markdown("#### 📡 Protocol & Timing")
        c1, c2, c3 = st.columns(3)
        with c1:
            protocol_type = st.selectbox("Protocol Type",
                options=proto_options,
                index=proto_options.index('TCP') if 'TCP' in proto_options else 0)
            header_length = st.number_input("Header Length (bytes)", value=int(FEATURE_DEFAULTS['Header_Length']), min_value=0)
        with c2:
            ttl  = st.number_input("Time To Live (TTL)", value=int(FEATURE_DEFAULTS['Time_To_Live']), min_value=0, max_value=255)
            rate = st.number_input("Flow Rate (packets/sec)", value=float(FEATURE_DEFAULTS['Rate']), min_value=0.0, format="%.4f")
        with c3:
            iat      = st.number_input("Inter-Arrival Time (IAT)", value=float(FEATURE_DEFAULTS['IAT']), min_value=0.0, format="%.6f")
            variance = st.number_input("Packet Length Variance", value=float(FEATURE_DEFAULTS['Variance']), min_value=0.0)

        st.markdown("#### 🚩 TCP Flags")
        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            syn_flag = st.number_input("SYN Flag",  value=int(FEATURE_DEFAULTS['syn_flag_number']), min_value=0, max_value=1)
            ack_flag = st.number_input("ACK Flag",  value=int(FEATURE_DEFAULTS['ack_flag_number']), min_value=0, max_value=1)
        with fc2:
            fin_flag = st.number_input("FIN Flag",  value=int(FEATURE_DEFAULTS['fin_flag_number']), min_value=0, max_value=1)
            rst_flag = st.number_input("RST Flag",  value=int(FEATURE_DEFAULTS['rst_flag_number']), min_value=0, max_value=1)
        with fc3:
            psh_flag = st.number_input("PSH Flag",  value=int(FEATURE_DEFAULTS['psh_flag_number']), min_value=0, max_value=1)
            ece_flag = st.number_input("ECE Flag",  value=int(FEATURE_DEFAULTS['ece_flag_number']), min_value=0, max_value=1)
        with fc4:
            cwr_flag = st.number_input("CWR Flag",  value=int(FEATURE_DEFAULTS['cwr_flag_number']), min_value=0, max_value=1)

        st.markdown("#### 📊 Packet Counts & Statistics")
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            syn_count = st.number_input("SYN Count",  value=int(FEATURE_DEFAULTS['syn_count']), min_value=0)
            ack_count = st.number_input("ACK Count",  value=int(FEATURE_DEFAULTS['ack_count']), min_value=0)
            fin_count = st.number_input("FIN Count",  value=int(FEATURE_DEFAULTS['fin_count']), min_value=0)
            rst_count = st.number_input("RST Count",  value=int(FEATURE_DEFAULTS['rst_count']), min_value=0)
        with sc2:
            tot_sum  = st.number_input("Tot Sum (bytes)",  value=float(FEATURE_DEFAULTS['Tot sum']),  min_value=0.0)
            tot_size = st.number_input("Tot Size (bytes)", value=float(FEATURE_DEFAULTS['Tot size']), min_value=0.0)
            number   = st.number_input("Number of Packets",value=int(FEATURE_DEFAULTS['Number']),     min_value=0)
        with sc3:
            pkt_min = st.number_input("Min Packet Size", value=float(FEATURE_DEFAULTS['Min']), min_value=0.0)
            pkt_max = st.number_input("Max Packet Size", value=float(FEATURE_DEFAULTS['Max']), min_value=0.0)
            pkt_avg = st.number_input("Avg Packet Size", value=float(FEATURE_DEFAULTS['AVG']), min_value=0.0)
            pkt_std = st.number_input("Std Packet Size", value=float(FEATURE_DEFAULTS['Std']), min_value=0.0)

        st.markdown("#### 🌐 Protocol Flags (Binary)")
        pf1, pf2, pf3, pf4, pf5 = st.columns(5)
        http  = pf1.number_input("HTTP",  value=int(FEATURE_DEFAULTS['HTTP']),  min_value=0, max_value=1)
        https = pf1.number_input("HTTPS", value=int(FEATURE_DEFAULTS['HTTPS']), min_value=0, max_value=1)
        dns   = pf2.number_input("DNS",   value=int(FEATURE_DEFAULTS['DNS']),   min_value=0, max_value=1)
        ssh   = pf2.number_input("SSH",   value=int(FEATURE_DEFAULTS['SSH']),   min_value=0, max_value=1)
        tcp_f = pf3.number_input("TCP",   value=int(FEATURE_DEFAULTS['TCP']),   min_value=0, max_value=1)
        udp_f = pf3.number_input("UDP",   value=int(FEATURE_DEFAULTS['UDP']),   min_value=0, max_value=1)
        icmp  = pf4.number_input("ICMP",  value=int(FEATURE_DEFAULTS['ICMP']),  min_value=0, max_value=1)
        arp   = pf4.number_input("ARP",   value=int(FEATURE_DEFAULTS['ARP']),   min_value=0, max_value=1)
        ipv   = pf5.number_input("IPv",   value=int(FEATURE_DEFAULTS['IPv']),   min_value=0, max_value=1)
        dhcp  = pf5.number_input("DHCP",  value=int(FEATURE_DEFAULTS['DHCP']),  min_value=0, max_value=1)
        igmp  = pf1.number_input("IGMP",  value=int(FEATURE_DEFAULTS['IGMP']),  min_value=0, max_value=1)
        smtp  = pf2.number_input("SMTP",  value=int(FEATURE_DEFAULTS['SMTP']),  min_value=0, max_value=1)
        telnet= pf3.number_input("Telnet",value=int(FEATURE_DEFAULTS['Telnet']),min_value=0, max_value=1)
        irc   = pf4.number_input("IRC",   value=int(FEATURE_DEFAULTS['IRC']),   min_value=0, max_value=1)
        llc   = pf5.number_input("LLC",   value=int(FEATURE_DEFAULTS['LLC']),   min_value=0, max_value=1)

        submitted = st.form_submit_button("🔍 Analyse Traffic")

    # --- Run prediction ---
    if submitted:
        # Encode protocol
        try:
            proto_encoded = proto_enc.transform([protocol_type])[0] if proto_enc else 0
        except Exception:
            proto_encoded = 0

        # Build input dict matching feature order
        input_values = {
            'Header_Length'  : header_length,
            'Protocol Type'  : proto_encoded,
            'Time_To_Live'   : ttl,
            'Rate'           : rate,
            'fin_flag_number': fin_flag,
            'syn_flag_number': syn_flag,
            'rst_flag_number': rst_flag,
            'psh_flag_number': psh_flag,
            'ack_flag_number': ack_flag,
            'ece_flag_number': ece_flag,
            'cwr_flag_number': cwr_flag,
            'ack_count'      : ack_count,
            'syn_count'      : syn_count,
            'fin_count'      : fin_count,
            'rst_count'      : rst_count,
            'HTTP'           : http,
            'HTTPS'          : https,
            'DNS'            : dns,
            'Telnet'         : telnet,
            'SMTP'           : smtp,
            'SSH'            : ssh,
            'IRC'            : irc,
            'TCP'            : tcp_f,
            'UDP'            : udp_f,
            'DHCP'           : dhcp,
            'ARP'            : arp,
            'ICMP'           : icmp,
            'IGMP'           : igmp,
            'IPv'            : ipv,
            'LLC'            : llc,
            'Tot sum'        : tot_sum,
            'Min'            : pkt_min,
            'Max'            : pkt_max,
            'AVG'            : pkt_avg,
            'Std'            : pkt_std,
            'Tot size'       : tot_size,
            'IAT'            : iat,
            'Number'         : number,
            'Variance'       : variance,
        }

        # Align to model's feature order
        input_row = np.array([[input_values.get(f, 0) for f in features]])
        input_row = np.nan_to_num(input_row, nan=0.0, posinf=0.0, neginf=0.0)
        input_scaled = scaler.transform(input_row)
        input_scaled = np.nan_to_num(input_scaled, nan=0.0)

        # Binary prediction
        binary_pred   = model.predict(input_scaled)[0]
        binary_proba  = model.predict_proba(input_scaled)[0]
        confidence    = max(binary_proba) * 100

        # Multi-class prediction
        try:
            from joblib import load as jload
            mc_model = jload('model.pkl')
            mc_pred_int = mc_model.predict(input_scaled)[0]
            # binary model — map to label name
            if binary_pred == 0:
                label_name = 'Benign_Final'
            else:
                # Use most confident non-benign class from encoder
                label_name = encoder.classes_[mc_pred_int] if mc_pred_int < len(encoder.classes_) else 'Attack'
        except Exception:
            label_name = 'Benign_Final' if binary_pred == 0 else 'Attack'

        attack_label, severity_color, description = get_attack_info(label_name)

        st.markdown("---")
        st.markdown("## 🎯 Prediction Result")

        r1, r2 = st.columns([2, 1])

        with r1:
            if binary_pred == 0:
                st.markdown(f"""<div class="result-benign">
                    <h3>✅ NORMAL TRAFFIC — No Threat Detected</h3>
                    <p>This network flow has been classified as <b>benign</b>. No attack signatures detected.</p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""<div class="result-attack">
                    <h3>🚨 {attack_label} DETECTED</h3>
                    <p>{description}</p>
                </div>""", unsafe_allow_html=True)

            # Confidence bar
            st.markdown("#### Confidence Score")
            st.progress(int(confidence))
            col_conf1, col_conf2 = st.columns(2)
            col_conf1.metric("Prediction Confidence", f"{confidence:.2f}%")
            col_conf2.metric("Traffic Classification",
                             "✅ Benign" if binary_pred == 0 else "🚨 Attack")

        with r2:
            # Confidence pie
            fig, ax = plt.subplots(figsize=(4, 4))
            fig.patch.set_facecolor('#0e1117')
            ax.set_facecolor('#0e1117')
            colors_pie = ['#00c853', '#ff1744'] if binary_pred == 0 else ['#ff1744', '#00c853']
            ax.pie(binary_proba, labels=['Attack', 'Benign'],
                   colors=colors_pie, autopct='%1.1f%%',
                   startangle=90,
                   wedgeprops={'edgecolor': '#333', 'linewidth': 2},
                   textprops={'color': 'white', 'fontsize': 10})
            ax.set_title('Class Probability', color='white', fontweight='bold')
            st.pyplot(fig)
            plt.close()

        # Input summary
        with st.expander("📋 Input Feature Summary"):
            inp_df = pd.DataFrame({
                'Feature': list(input_values.keys()),
                'Value':   list(input_values.values())
            })
            st.dataframe(inp_df, use_container_width=True, hide_index=True)

# ═════════════════════════════════════════════════════════════
# PAGE 3 — MODEL PERFORMANCE
# ═════════════════════════════════════════════════════════════
elif page == "📈 Model Performance":

    if not MODEL_LOADED:
        st.error("Model files not found.")
        st.stop()

    st.markdown("## 📈 Model Performance Analysis")
    st.markdown("Evaluation results on the **held-out test set** (20% of CICIoT2023 — 57,879 records).")

    all_results = metadata.get('all_results', {})

    # --- Metrics table ---
    st.markdown("### 📊 Model Comparison Table")
    if all_results:
        res_df = pd.DataFrame(all_results).T.reset_index()
        res_df.columns = ['Model', 'Accuracy (%)', 'Precision (%)', 'Recall (%)', 'F1 Score (%)', 'ROC-AUC (%)', 'Train Time (s)']
        res_df = res_df.sort_values('F1 Score (%)', ascending=False)

        # Highlight best model
        def highlight_best(row):
            if row['Model'] == metadata['best_model_name']:
                return ['background-color: #003300; color: #00c853'] * len(row)
            return [''] * len(row)

        styled = res_df.style.apply(highlight_best, axis=1)
        st.dataframe(styled, use_container_width=True, hide_index=True)

        st.info(f"🏆 **Selected Model: {metadata['best_model_name']}** — Highest F1 Score ({metadata['best_f1']}%) and Recall ({metadata['best_recall']}%)")

    st.markdown("---")

    # --- Metric bar chart ---
    st.markdown("### 📊 Performance Comparison Chart")
    if all_results:
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
        model_names     = list(all_results.keys())
        x   = np.arange(len(model_names))
        w   = 0.18
        clr = ['#4daf4a', '#377eb8', '#ff7f00', '#e41a1c']

        fig, ax = plt.subplots(figsize=(12, 5))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#0e1117')

        for i, (metric, color) in enumerate(zip(metrics_to_plot, clr)):
            vals = [float(all_results[m].get(metric, 0)) for m in model_names]
            bars = ax.bar(x + i * w, vals, w, label=metric, color=color, alpha=0.85, edgecolor='#333')
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                        f'{val:.1f}', ha='center', va='bottom',
                        color='white', fontsize=7.5, fontweight='bold')

        ax.set_xticks(x + w * 1.5)
        ax.set_xticklabels(model_names, color='white', fontsize=11)
        ax.set_ylabel('Score (%)', color='#adb5bd')
        ax.set_ylim(0, 115)
        ax.set_title('Model Performance — All Metrics', color='white', fontsize=12, fontweight='bold')
        ax.tick_params(colors='#adb5bd')
        ax.legend(fontsize=9, facecolor='#1e1e2e', labelcolor='white')
        ax.axhline(y=90, color='gray', linestyle='--', alpha=0.4)
        for spine in ax.spines.values(): spine.set_edgecolor('#333')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # --- Key metrics highlighted ---
    st.markdown("### 🏆 Best Model — Key Metrics")
    best = all_results.get(metadata['best_model_name'], {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("✅ Accuracy",  f"{best.get('Accuracy', 'N/A')}%")
    m2.metric("🎯 Precision", f"{best.get('Precision', 'N/A')}%")
    m3.metric("🔍 Recall",    f"{best.get('Recall', 'N/A')}%",  delta="Primary IDS metric")
    m4.metric("⚖️ F1 Score",  f"{best.get('F1 Score', 'N/A')}%")

    st.markdown("---")

    # --- Why these metrics matter ---
    st.markdown("### 📖 Metric Interpretation for Cybersecurity")
    st.markdown("""
    | Metric | Definition | Importance in IDS |
    |---|---|---|
    | **Accuracy** | % of all predictions correct | General indicator — can be misleading with imbalanced data |
    | **Precision** | Of all flagged attacks, how many were real? | High precision = fewer false alarms for security team |
    | **Recall** | Of all real attacks, how many were caught? | ⭐ **Most critical** — missing attacks (False Negatives) is dangerous |
    | **F1 Score** | Harmonic mean of Precision and Recall | Overall balance — primary model selection criterion |
    | **ROC-AUC** | Area under the ROC curve | Classifier's overall discriminative ability |

    > **Key insight:** In a Network Intrusion Detection System, a **False Negative** (missed attack) is far more costly than a **False Positive** (false alarm).  
    > Therefore **Recall** is prioritised — the Random Forest model achieves **{recall}% Recall**, meaning it correctly detects {recall}% of all real attacks.
    """.format(recall=metadata['best_recall']))

    st.markdown("---")
    st.markdown("### 📁 Saved Model Files")
    files_info = [
        ('model.pkl',            'Primary Random Forest model for predictions'),
        ('scaler.pkl',           'StandardScaler — normalises input features'),
        ('encoder.pkl',          'LabelEncoder — maps integer predictions to class names'),
        ('proto_encoder.pkl',    'LabelEncoder — encodes Protocol Type string input'),
        ('features.pkl',         'Ordered list of 33 feature column names'),
        ('model_metadata.json',  'Performance metrics and model configuration'),
    ]
    files_df = pd.DataFrame(files_info, columns=['File', 'Purpose'])
    st.dataframe(files_df, use_container_width=True, hide_index=True)
