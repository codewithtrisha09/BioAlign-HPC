
import streamlit as st
import pandas as pd
import plotly.express as px
import json
from pathlib import Path

from alignment_service import search, ROOT

st.set_page_config(
    page_title="BioAlign-HPC",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 BioAlign-HPC")
st.caption(
    "High-performance biological sequence alignment "
    "| CPU • SIMD • CUDA • Machine Learning"
)

st.sidebar.title("BioAlign-HPC")
st.sidebar.caption("Version 5.0")

page = st.sidebar.radio(
    "Navigation",
    [
        "Sequence Search",
        "Performance Dashboard",
        "Intelligent Scheduler",
        "About"
    ]
)

st.sidebar.divider()
st.sidebar.write("Developed by Trisha Shetty")


if page == "Sequence Search":

    st.header("Biological Sequence Search")

    matrix = st.selectbox(
        "Scoring matrix",
        ["BLOSUM62", "PAM250", "DNA"]
    )

    mode = st.selectbox(
        "Execution mode",
        [
            "Performance",
            "Intelligent",
            "Scalar",
            "OpenMP",
            "SIMD"
        ]
    )

    c1, c2, c3 = st.columns(3)

    go = c1.number_input(
        "Gap opening penalty",
        1, 100, 11
    )

    ge = c2.number_input(
        "Gap extension penalty",
        1, 100, 1
    )

    top_k = c3.slider(
        "Top matches", 1, 20, 5
    )

    if matrix == "DNA":

        example_q = ">query\nACGTACGTACGT"

        example_db = (
            ">target_1\nACGTACGTACGT\n"
            ">target_2\nACGTTACGTACGT\n"
            ">target_3\nTTTTGGGGCCCC"
        )

    else:

        example_q = ">query\nHEAGAWGHEE"

        example_db = (
            ">protein_1\nPAWHEAE\n"
            ">protein_2\nHEAGAWGHEE\n"
            ">protein_3\nPLEASANTLY"
        )

    left, right = st.columns(2)

    with left:

        query_file = st.file_uploader(
            "Upload query FASTA",
            type=["fasta", "fa", "faa", "fna"]
        )

        query_text = st.text_area(
            "Or paste query FASTA",
            value=example_q,
            height=180,
            key=f"query_{matrix}"
        )

    with right:

        database_file = st.file_uploader(
            "Upload database FASTA",
            type=["fasta", "fa", "faa", "fna"]
        )

        database_text = st.text_area(
            "Or paste database FASTA",
            value=example_db,
            height=180,
            key=f"database_{matrix}"
        )

    if st.button(
        "Run Alignment",
        type="primary",
        width="stretch"
    ):

        try:

            if query_file:
                query_text = query_file.getvalue().decode()

            if database_file:
                database_text = (
                    database_file.getvalue().decode()
                )

            with st.spinner(
                "Executing sequence alignment..."
            ):

                st.session_state["result"] = search(
                    query_text,
                    database_text,
                    matrix,
                    mode,
                    int(go),
                    int(ge),
                    int(top_k)
                )

        except Exception as error:

            st.session_state.pop("result", None)
            st.error(str(error))

    if "result" in st.session_state:

        result = st.session_state["result"]

        st.success("Alignment completed successfully")

        st.caption(
            f"Result scoring matrix: {result['matrix']}"
        )

        if result["warning"]:
            st.warning(result["warning"])

        a, b, c, d = st.columns(4)

        a.metric("Backend", result["backend"])

        b.metric(
            "Sequences",
            result["database_size"]
        )

        c.metric(
            "Compute time",
            f"{result['compute_seconds']:.4f} s"
        )

        d.metric(
            "Total time",
            f"{result['total_seconds']:.4f} s"
        )

        df = pd.DataFrame(result["hits"])

        st.subheader("Ranked Biological Matches")

        st.dataframe(
            df.drop(columns=["alignment"]),
            width="stretch",
            hide_index=True
        )

        fig = px.bar(
            df,
            x="target",
            y="score",
            color="identity",
            title="Top Alignment Scores",
            color_continuous_scale="Viridis"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.subheader("Alignment Visualization")

        for hit in result["hits"]:

            with st.expander(
                f"#{hit['rank']} — "
                f"{hit['target']} | "
                f"Score: {hit['score']}"
            ):

                st.code(
                    hit["alignment"],
                    language=None
                )

        if result["predictions"]:

            st.subheader("Predicted Backend Runtimes")

            prediction_df = pd.DataFrame(
                result["predictions"]
            )

            st.plotly_chart(
                px.bar(
                    prediction_df,
                    x="backend",
                    y="predicted_seconds"
                ),
                width="stretch"
            )

        st.download_button(
            "Download CSV Results",
            df.drop(columns=["alignment"])
              .to_csv(index=False),
            "bioalign_results.csv",
            "text/csv"
        )

        st.download_button(
            "Download Complete JSON Report",
            json.dumps(result, indent=4),
            "bioalign_report.json",
            "application/json"
        )


elif page == "Performance Dashboard":

    st.header("Experimental Performance Dashboard")

    summary_path = (
        ROOT / "V3/results/final_summary.json"
    )

    if summary_path.exists():

        summary = json.loads(
            summary_path.read_text()
        )

        a, b, c = st.columns(3)

        a.metric(
            "GPU speedup vs V2",
            f"{summary['gpu_speedup_vs_v2']:.2f}x"
        )

        b.metric(
            "GPU workspace reduction",
            f"{summary['gpu_workspace_reduction']:.2f}%"
        )

        c.metric(
            "SIMD peak speedup",
            f"{summary['simd_peak_speedup']:.2f}x"
        )

    benchmark = (
        ROOT / "V3/results/final_benchmark.csv"
    )

    if benchmark.exists():

        df = pd.read_csv(benchmark)

        st.plotly_chart(
            px.line(
                df,
                x="size",
                y="compute_seconds",
                color="backend",
                markers=True,
                title="CPU and GPU Computation Time"
            ),
            width="stretch"
        )

        st.plotly_chart(
            px.line(
                df,
                x="size",
                y="gcups",
                color="backend",
                markers=True,
                title="Computational Throughput"
            ),
            width="stretch"
        )

        st.dataframe(df, hide_index=True)

    graphs = ROOT / "V3/results/graphs"

    for name in [
        "final_gpu_optimization.png",
        "final_simd_comparison.png",
        "final_traceback_memory.png",
        "final_adaptive_batching.png"
    ]:

        path = graphs / name

        if path.exists():
            st.image(str(path))

    st.info(
        "These are recorded Colab benchmark results, "
        "not measurements of the current deployment server."
    )


elif page == "Intelligent Scheduler":

    st.header("ML-Based Adaptive Execution")

    summary = json.loads(
        (
            ROOT /
            "V4/results/final_v4_summary.json"
        ).read_text()
    )

    a, b, c = st.columns(3)

    a.metric(
        "Selected model",
        summary["selected_model"]
    )

    b.metric(
        "Selection accuracy",
        f"{summary['selection_accuracy_percent']:.1f}%"
    )

    c.metric(
        "Mean regret",
        f"{summary['mean_regret_percent']:.2f}%"
    )

    st.warning(
        "The experimental ML scheduler did not "
        "outperform static SIMD on independent tests. "
        "Performance mode is therefore preferred."
    )

    path = (
        ROOT / "V4/results/independent_evaluation.csv"
    )

    if path.exists():

        df = pd.read_csv(path)

        st.dataframe(df, hide_index=True)

        st.plotly_chart(
            px.bar(
                df,
                x="workload",
                y="regret_percent",
                title="Scheduling Regret"
            ),
            width="stretch"
        )

    for name in [
        "model_comparison.png",
        "final_scheduler_comparison.png",
        "independent_predictions.png"
    ]:

        path = ROOT / "V4/results/graphs" / name

        if path.exists():
            st.image(str(path))


else:

    st.header("About BioAlign-HPC")

    st.markdown("""
    BioAlign-HPC is a heterogeneous computing framework
    for exact local biological sequence alignment.

    ### Project evolution

    - V2: Affine-gap alignment and biological scoring.
    - V3: SIMD, CUDA and memory optimization.
    - V4: ML-based runtime prediction and scheduling.
    - V5: Interactive application and REST API.

    ### Technologies

    C++, CUDA, OpenMP, AVX2 SIMD, Python,
    Scikit-learn, FastAPI, Streamlit and Plotly.

    ### Limitations

    The public demonstration uses bounded workloads.
    GPU availability depends on the execution environment.
    ML predictions are hardware-specific.

    This is an educational and research prototype,
    not a clinically validated diagnostic tool.
    """)

st.divider()
st.caption(
    "BioAlign-HPC V5 | Developed by Trisha Shetty"
)
