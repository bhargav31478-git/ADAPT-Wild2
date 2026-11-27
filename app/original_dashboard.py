
import os
import json
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ================================================================
# CONFIG
# ================================================================

st.set_page_config(
    page_title="ADAPT-Wild | CCT",
    page_icon="🦊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================================================================
# PATHS
# ================================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_FILE = os.path.join(
    BASE_DIR,
    "CCT_dashboard_data.json"
)

# ================================================================
# LOAD DATA
# ================================================================

@st.cache_data
def load_data():

    with open(DATA_FILE, "r") as f:
        return json.load(f)


data = load_data()

kpi = data["kpis"]

species_df = pd.DataFrame(
    data["species_metrics"]
)

confusion_df = pd.DataFrame(
    data["confusion_matrix"]
)

ablation_df = pd.DataFrame(
    data["ablation"]
)

confidence_df = pd.DataFrame(
    data["confidence_bins"]
)

routing_df = pd.DataFrame(
    data["routing_thresholds"]
)

temporal_length_df = pd.DataFrame(
    data["temporal_by_sequence_length"]
)

pipeline_df = pd.DataFrame(
    data["pipeline"]
)

# ================================================================
# SIDEBAR
# ================================================================

st.sidebar.title("🦊 ADAPT-Wild")

st.sidebar.caption(
    "Wildlife Camera-Trap Research Platform"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Overview",
        "📊 Performance",
        "🐾 Species Analysis",
        "🎯 Confidence & Routing",
        "🧪 Experiments",
        "🔬 Pipeline Status"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Dataset: Caltech Camera Traps (CCT)"
)

st.sidebar.caption(
    "CCT experiment frozen • Seed 20260928"
)

# ================================================================
# HEADER
# ================================================================

st.title("ADAPT-Wild")

st.caption(
    "Adaptive Wildlife Species Detection and Analysis"
)

st.markdown(
    "### Caltech Camera Traps (CCT)"
)

# ================================================================
# OVERVIEW
# ================================================================

if page == "🏠 Overview":

    st.subheader("Research Overview")

    # ============================================================
    # HERO
    # ============================================================

    st.markdown("""
    <div style="
        background:linear-gradient(135deg,#0f172a,#1d4ed8);
        padding:30px 34px;
        border-radius:18px;
        margin-bottom:24px;
        color:white;
    ">
        <div style="
            font-size:13px;
            font-weight:700;
            color:#bfdbfe;
            letter-spacing:1px;
        ">
            ADAPT-WILD • CCT RESEARCH
        </div>

        <div style="
            font-size:32px;
            font-weight:800;
            margin-top:7px;
        ">
            Caltech Camera Traps
        </div>

        <div style="
            font-size:15px;
            color:#dbeafe;
            margin-top:8px;
        ">
            Wildlife detection, species classification,
            confidence analysis and temporal aggregation
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ============================================================
    # KPI CARDS
    # ============================================================

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown("""
        <div class="card">
            <div class="card-title">TEST IMAGES</div>
            <div class="card-value">1,730</div>
            <div class="card-sub">1,523 unique sequences</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="card">
            <div class="card-title">FRAME ACCURACY</div>
            <div class="card-value">94.16%</div>
            <div class="card-sub">ResNet-50 baseline</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="card">
            <div class="card-title">TEMPORAL ACCURACY</div>
            <div class="card-value">94.75%</div>
            <div class="card-sub">+0.59 percentage points</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="card">
            <div class="card-title">PROJECT STATUS</div>
            <div class="card-value">FROZEN</div>
            <div class="card-sub">CCT experiment preserved</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # ============================================================
    # PERFORMANCE + FINDINGS
    # ============================================================

    left, right = st.columns([1.5, 1])

    with left:

        st.markdown("""
        <div class="section">
        """, unsafe_allow_html=True)

        st.markdown("### Overall Performance")

        perf_df = pd.DataFrame({
            "Method": [
                "Frame-level ResNet-50",
                "Temporal Majority Voting",
                "Temporal Confidence-Weighted"
            ],
            "Accuracy (%)": [
                94.1618,
                94.7472,
                94.7472
            ]
        })

        st.bar_chart(
            perf_df.set_index("Method"),
            y="Accuracy (%)"
        )

        st.caption(
            "Frozen CCT test-set evaluation."
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with right:

        st.markdown("""
        <div class="section">
        """, unsafe_allow_html=True)

        st.markdown("### Key Findings")

        st.success(
            "Temporal aggregation improved accuracy "
            "from 94.16% to 94.75%."
        )

        st.info(
            "Improvement: +0.59 percentage points."
        )

        st.warning(
            "VLM verification is blocked by the available "
            "API quota. No VLM result is reported."
        )

        st.markdown("</div>", unsafe_allow_html=True)

    # ============================================================
    # SEQUENCE ANALYSIS
    # ============================================================

    st.markdown("""
    <div class="section">
    """, unsafe_allow_html=True)

    st.markdown("### Sequence-Length Analysis")

    sequence_df = pd.DataFrame({
        "Sequence Length": [1, 2, 3],
        "Sequences": [1330, 179, 14],
        "Majority Accuracy (%)": [
            94.3609,
            97.2067,
            100.0000
        ],
        "Weighted Accuracy (%)": [
            94.3609,
            97.2067,
            100.0000
        ]
    })

    st.dataframe(
        sequence_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("</div>", unsafe_allow_html=True)

    # ============================================================
    # PIPELINE STATUS
    # ============================================================

    st.markdown("""
    <div class="section">
    """, unsafe_allow_html=True)

    st.markdown("### ADAPT-Wild Research Pipeline")

    pipeline = [
        "CCT Dataset",
        "Frozen Split",
        "MegaDetector V6",
        "ResNet-50",
        "Baseline Evaluation",
        "Confidence Analysis",
        "Adaptive Routing",
        "Temporal Aggregation",
        "Ablation",
        "Final Evaluation",
        "Error Analysis",
        "Experiment Freeze"
    ]

    cols = st.columns(4)

    for i, step in enumerate(pipeline):
        with cols[i % 4]:
            st.success("✓ " + step)

    st.markdown("""
    <div style="
        margin-top:16px;
        padding:13px 16px;
        border-radius:10px;
        background:#fff7ed;
        border:1px solid #fed7aa;
        color:#9a3412;
        font-size:13px;
    ">
        ⚠️ <b>VLM Verification:</b>
        currently blocked by the available API quota.
        No VLM results are included in the reported CCT evaluation.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)
elif page == "📊 Performance":

    st.header("📊 CCT Performance")

    c1, c2, c3 = st.columns(3)

    baseline = data["baseline"]

    with c1:
        st.metric(
            "Accuracy",
            f"{baseline.get('accuracy', 0) * 100:.2f}%"
        )

    with c2:
        st.metric(
            "Macro F1",
            f"{baseline.get('macro_f1', 0) * 100:.2f}%"
        )

    with c3:
        st.metric(
            "Weighted F1",
            f"{baseline.get('weighted_f1', 0) * 100:.2f}%"
        )

    st.divider()

    st.subheader("Baseline vs Temporal Aggregation")

    comparison = pd.DataFrame({
        "Method": [
            "Frame-level",
            "Temporal Majority",
            "Temporal Weighted"
        ],
        "Accuracy": [
            kpi["baseline_accuracy"],
            kpi["temporal_accuracy"],
            kpi["temporal_weighted_accuracy"]
        ]
    })

    fig = px.bar(
        comparison,
        x="Method",
        y="Accuracy",
        text="Accuracy"
    )

    fig.update_yaxes(
        tickformat=".0%"
    )

    fig.update_traces(
        texttemplate="%{text:.2%}",
        textposition="outside"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Sequence-Length Performance")

    if not temporal_length_df.empty:

        st.dataframe(
            temporal_length_df,
            use_container_width=True,
            hide_index=True
        )

# ================================================================
# SPECIES ANALYSIS
# ================================================================

elif page == "🐾 Species Analysis":

    st.header("🐾 Species-Level Analysis")

    if not species_df.empty:

        st.dataframe(
            species_df,
            use_container_width=True,
            hide_index=True
        )

        # Try to identify accuracy column
        accuracy_col = None

        for col in [
            "accuracy",
            "recall",
            "f1-score",
            "f1"
        ]:

            if col in species_df.columns:
                accuracy_col = col
                break

        if accuracy_col:

            chart_df = species_df.copy()

            fig = px.bar(
                chart_df,
                x="true_species",
                y=accuracy_col,
                title="Per-Species Performance"
            )

            fig.update_xaxes(
                tickangle=-45
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.subheader("Confusion Matrix")

    if not confusion_df.empty:

        # Try to identify matrix structure
        numeric_cols = confusion_df.select_dtypes(
            include="number"
        ).columns.tolist()

        if len(confusion_df.columns) > 1:

            st.dataframe(
                confusion_df,
                use_container_width=True,
                hide_index=True
            )

# ================================================================
# CONFIDENCE & ROUTING
# ================================================================

elif page == "🎯 Confidence & Routing":

    st.header("🎯 Confidence & Adaptive Routing")

    st.info(
        "Routing analysis was performed on the validation set. "
        "It is not a replacement for the frozen test evaluation."
    )

    # ------------------------------------------------------------
    # CONFIDENCE DISTRIBUTION
    # ------------------------------------------------------------

    if not confidence_df.empty:

        st.subheader(
            "Validation Confidence Analysis"
        )

        st.dataframe(
            confidence_df,
            use_container_width=True,
            hide_index=True
        )

        numeric_accuracy = None

        for col in [
            "accuracy",
            "Accuracy"
        ]:

            if col in confidence_df.columns:
                numeric_accuracy = col
                break

        if numeric_accuracy:

            fig = px.line(
                confidence_df,
                x=confidence_df.columns[0],
                y=numeric_accuracy,
                markers=True,
                title="Accuracy by Confidence Bin"
            )

            fig.update_yaxes(
                tickformat=".0%"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # ------------------------------------------------------------
    # ROUTING
    # ------------------------------------------------------------

    if not routing_df.empty:

        st.subheader(
            "Adaptive Routing Threshold Analysis"
        )

        st.dataframe(
            routing_df,
            use_container_width=True,
            hide_index=True
        )

        # Find threshold column
        threshold_col = None

        for col in routing_df.columns:

            if "threshold" in col.lower():

                threshold_col = col
                break

        if threshold_col:

            acc_col = None

            for col in routing_df.columns:

                if "local" in col.lower() and "acc" in col.lower():
                    acc_col = col
                    break

                if col.lower() == "accuracy":
                    acc_col = col
                    break

            if acc_col:

                fig = px.line(
                    routing_df,
                    x=threshold_col,
                    y=acc_col,
                    markers=True,
                    title="Local Prediction Accuracy vs Threshold"
                )

                fig.update_yaxes(
                    tickformat=".0%"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

    st.warning(
        "VLM fallback is currently unavailable because "
        "the Gemini Free Tier API quota was exhausted. "
        "No fabricated VLM results are shown."
    )

# ================================================================
# EXPERIMENTS
# ================================================================

elif page == "🧪 Experiments":

    st.header("🧪 CCT Experiments")

    if not ablation_df.empty:

        st.dataframe(
            ablation_df,
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Experiment Interpretation")

    st.write(
        """
        The frame-level ResNet-50 baseline achieved the frozen
        CCT test result. Temporal aggregation was evaluated on
        the same frozen test predictions and produced an observed
        improvement of approximately 0.59 percentage points.

        Adaptive routing thresholds were analyzed using the
        validation set and therefore should not be interpreted
        as direct test-set performance.

        VLM verification was not included because the available
        Gemini Free Tier quota prevented completion of the pilot.
        """
    )

# ================================================================
# PIPELINE STATUS
# ================================================================

elif page == "🔬 Pipeline Status":

    st.header("🔬 ADAPT-Wild Pipeline")

    st.write(
        "Current CCT research pipeline status"
    )

    status_display = pipeline_df.copy()

    status_display["display_status"] = (
        status_display["status"]
        .map({
            "completed": "✅ Completed",
            "frozen": "🔒 Frozen",
            "blocked_by_free_tier_api_quota":
                "⚠️ Blocked by API quota"
        })
        .fillna(status_display["status"])
    )

    st.dataframe(
        status_display[
            ["stage", "display_status"]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Reproducibility")

    r1, r2, r3 = st.columns(3)

    with r1:
        st.metric(
            "Random Seed",
            "20260928"
        )

    with r2:
        st.metric(
            "Frozen Test Images",
            "1,730"
        )

    with r3:
        st.metric(
            "Test Sequences",
            "1,523"
        )

    st.success(
        "CCT experiment freeze is complete."
    )

# ================================================================
# FOOTER
# ================================================================

st.divider()

st.caption(
    "ADAPT-Wild • CCT Research Dashboard • "
    "Caltech Camera Traps • Reproducibility seed: 20260928"
)
