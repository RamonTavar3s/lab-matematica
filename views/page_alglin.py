import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp

from core.alglin import analisar_matriz_2x2, gerar_malha_transformada

PRESETS = {
    "Personalizada": [[1.0, 0.0], [0.0, 1.0]],
    "Cisalhamento Horizontal": [[1.0, 1.0], [0.0, 1.0]],
    "Rotação 45° (sem autovetores reais)": [[0.71, -0.71], [0.71, 0.71]],
    "Reflexão no eixo x": [[1.0, 0.0], [0.0, -1.0]],
    "Projeção no eixo x (singular)": [[1.0, 0.0], [0.0, 0.0]],
    "Colapso na reta y = x (det = 0)": [[1.0, 1.0], [1.0, 1.0]],
}


def render():
    st.title("Laboratório Interativo — Álgebra Linear 2D")

    with st.sidebar:
        st.header("Matriz da Transformação T")
        preset = st.selectbox("Exemplos prontos", list(PRESETS.keys()))
        base = PRESETS[preset]

        c1, c2 = st.columns(2)
        a11 = c1.number_input("a₁₁", value=base[0][0], step=0.5, format="%.2f", key=f"a11_{preset}")
        a12 = c2.number_input("a₁₂", value=base[0][1], step=0.5, format="%.2f", key=f"a12_{preset}")
        a21 = c1.number_input("a₂₁", value=base[1][0], step=0.5, format="%.2f", key=f"a21_{preset}")
        a22 = c2.number_input("a₂₂", value=base[1][1], step=0.5, format="%.2f", key=f"a22_{preset}")

        mostrar_autovetores = st.checkbox("Mostrar direções de autovetores", value=True)
        mostrar_nucleo = st.checkbox("Destacar núcleo ker(T)", value=True)

    A = np.array([[a11, a12], [a21, a22]], dtype=float)
    info = analisar_matriz_2x2(A)
    (xo, yo), (xt, yt) = gerar_malha_transformada(A, limite=5)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xo, y=yo, mode="lines", line=dict(color="rgba(180,180,180,0.35)", width=1), name="Malha original"))
    fig.add_trace(go.Scatter(x=xt, y=yt, mode="lines", line=dict(color="rgba(56,189,248,0.55)", width=1.5), name="Malha transformada"))

    quad = A @ np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]])
    cor_area = "rgba(34,197,94,0.22)" if float(info["det"]) >= 0 else "rgba(239,68,68,0.22)"
    fig.add_trace(go.Scatter(x=quad[0], y=quad[1], fill="toself", fillcolor=cor_area, line=dict(color="rgba(255,255,255,0.4)", width=1), name="Área unitária (|det|)"))

    e1_t, e2_t = A[:, 0], A[:, 1]
    fig.add_trace(go.Scatter(x=[0, e1_t[0]], y=[0, e1_t[1]], mode="lines+markers", line=dict(color="#ef4444", width=4), name="T(e₁)"))
    fig.add_trace(go.Scatter(x=[0, e2_t[0]], y=[0, e2_t[1]], mode="lines+markers", line=dict(color="#22c55e", width=4), name="T(e₂)"))

    if mostrar_autovetores:
        for idx, (lam, vec) in enumerate(info["auto_reais"], start=1):
            fig.add_trace(go.Scatter(
                x=[-6 * vec[0], 6 * vec[0]],
                y=[-6 * vec[1], 6 * vec[1]],
                mode="lines",
                line=dict(color="#f59e0b", width=2, dash="dash"),
                name=f"Autoespaço λ{idx} = {lam:.2f}",
            ))

    if mostrar_nucleo and info["nucleo"]:
        for vec_sym in info["nucleo"]:
            v = np.array(vec_sym.evalf(), dtype=float).flatten()
            v = v / np.linalg.norm(v)
            fig.add_trace(go.Scatter(
                x=[-6 * v[0], 6 * v[0]],
                y=[-6 * v[1], 6 * v[1]],
                mode="lines",
                line=dict(color="#a855f7", width=3, dash="dot"),
                name="Núcleo ker(T)",
            ))

    fig.update_layout(
        height=600,
        xaxis=dict(range=[-5.5, 5.5], zeroline=True, zerolinewidth=2),
        yaxis=dict(range=[-5.5, 5.5], zeroline=True, zerolinewidth=2, scaleanchor="x", scaleratio=1),
        margin=dict(l=20, r=20, t=20, b=20),
    )

    col_graf, col_info = st.columns([2, 1])

    with col_graf:
        st.plotly_chart(fig, use_container_width=True)

    with col_info:
        st.subheader("Propriedades Algébricas")
        st.latex(r"A = " + sp.latex(info["sym"]))
        st.latex(rf"\det(A) = {sp.latex(info['det'])} \quad | \quad \text{{posto}}(A) = {info['posto']}")

        if float(info["det"]) < 0:
            st.caption("Determinante negativo: a transformação inverte a orientação do plano.")
        elif info["det"] == 0:
            st.caption("Determinante nulo: o espaço colapsa para uma reta ou para a origem.")

        st.markdown("**Núcleo $\\ker(T)$:**")
        if info["nucleo"]:
            base_ker = ", ".join(sp.latex(v) for v in info["nucleo"])
            st.latex(rf"\operatorname{{ger}}\left\{{{base_ker}\right\}}")
        else:
            st.latex(r"\{\mathbf{0}\}")

        st.markdown("**Imagem $\\operatorname{Im}(T)$:**")
        if info["imagem"]:
            base_im = ", ".join(sp.latex(v) for v in info["imagem"])
            st.latex(rf"\operatorname{{ger}}\left\{{{base_im}\right\}}")
        else:
            st.latex(r"\{\mathbf{0}\}")

        st.markdown("**Autovalores:**")
        if info["auto_reais"]:
            for idx, (lam, _) in enumerate(info["auto_reais"], start=1):
                st.latex(rf"\lambda_{idx} = {lam:.3f}")
        else:
            st.write("Autovalores complexos conjugados (há rotação, sem direções reais invariantes).")
