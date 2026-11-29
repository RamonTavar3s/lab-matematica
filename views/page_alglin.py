import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp

from core.alglin import (
    analisar_matriz_2x2,
    analisar_vetor_2d,
    gerar_malha_transformada,
    interpolar_matriz,
)

PRESETS = {
    "Personalizada": [[1.0, 0.0], [0.0, 1.0]],
    "Simétrica (autovetores ortogonais)": [[2.0, 1.0], [1.0, 2.0]],
    "Cisalhamento Horizontal": [[1.0, 1.0], [0.0, 1.0]],
    "Rotação 45° (sem autovetores reais)": [[0.71, -0.71], [0.71, 0.71]],
    "Reflexão no eixo x": [[1.0, 0.0], [0.0, -1.0]],
    "Projeção no eixo x (singular)": [[1.0, 0.0], [0.0, 0.0]],
    "Colapso na reta y = x (det = 0)": [[1.0, 1.0], [1.0, 1.0]],
}


def _montar_figura(
    M_atual: np.ndarray,
    info_alvo: dict,
    vetor_v: np.ndarray,
    mostrar_autovetores: bool,
    mostrar_nucleo: bool,
    mostrar_vetor: bool,
    mostrar_decomposicao: bool,
) -> go.Figure:
    (xo, yo), (xt, yt) = gerar_malha_transformada(M_atual, limite=5)
    det_atual = float(np.linalg.det(M_atual))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xo,
            y=yo,
            mode="lines",
            line=dict(color="rgba(180,180,180,0.30)", width=1),
            name="Malha original",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xt,
            y=yt,
            mode="lines",
            line=dict(color="rgba(56,189,248,0.55)", width=1.5),
            name="Malha transformada",
        )
    )

    quad = M_atual @ np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]])
    cor_area = "rgba(34,197,94,0.22)" if det_atual >= -1e-9 else "rgba(239,68,68,0.25)"
    fig.add_trace(
        go.Scatter(
            x=quad[0],
            y=quad[1],
            fill="toself",
            fillcolor=cor_area,
            line=dict(color="rgba(255,255,255,0.45)", width=1),
            name="Área unitária (|det|)",
        )
    )

    e1_t, e2_t = M_atual[:, 0], M_atual[:, 1]
    fig.add_trace(
        go.Scatter(
            x=[0, e1_t[0]],
            y=[0, e1_t[1]],
            mode="lines+markers",
            line=dict(color="#ef4444", width=4),
            name="T(e₁)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, e2_t[0]],
            y=[0, e2_t[1]],
            mode="lines+markers",
            line=dict(color="#22c55e", width=4),
            name="T(e₂)",
        )
    )

    if mostrar_autovetores:
        for idx, (lam, vec) in enumerate(info_alvo["auto_reais"], start=1):
            fig.add_trace(
                go.Scatter(
                    x=[-6.5 * vec[0], 6.5 * vec[0]],
                    y=[-6.5 * vec[1], 6.5 * vec[1]],
                    mode="lines",
                    line=dict(color="#f59e0b", width=2, dash="dash"),
                    name=f"Autoespaço λ{idx} = {lam:.2f}",
                )
            )

    if mostrar_nucleo and info_alvo["nucleo"]:
        for vec_sym in info_alvo["nucleo"]:
            v_ker = np.array(vec_sym.evalf(), dtype=float).flatten()
            v_ker = v_ker / np.linalg.norm(v_ker)
            fig.add_trace(
                go.Scatter(
                    x=[-6.5 * v_ker[0], 6.5 * v_ker[0]],
                    y=[-6.5 * v_ker[1], 6.5 * v_ker[1]],
                    mode="lines",
                    line=dict(color="#a855f7", width=3, dash="dot"),
                    name="Núcleo ker(T)",
                )
            )

    if mostrar_vetor:
        Tv_atual = M_atual @ vetor_v
        fig.add_trace(
            go.Scatter(
                x=[0, vetor_v[0]],
                y=[0, vetor_v[1]],
                mode="lines+markers",
                line=dict(color="#94a3b8", width=2.5, dash="dash"),
                marker=dict(size=[4, 8]),
                name="Vetor original v",
            )
        )

        if mostrar_decomposicao:
            p1 = vetor_v[0] * e1_t
            p2 = Tv_atual
            fig.add_trace(
                go.Scatter(
                    x=[0, p1[0]],
                    y=[0, p1[1]],
                    mode="lines",
                    line=dict(color="#fca5a5", width=2, dash="dot"),
                    name="x·T(e₁)",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[p1[0], p2[0]],
                    y=[p1[1], p2[1]],
                    mode="lines",
                    line=dict(color="#86efac", width=2, dash="dot"),
                    name="y·T(e₂)",
                )
            )

        fig.add_trace(
            go.Scatter(
                x=[0, Tv_atual[0]],
                y=[0, Tv_atual[1]],
                mode="lines+markers",
                line=dict(color="#ec4899", width=4),
                marker=dict(size=[5, 10]),
                name="Imagem T(v)",
            )
        )

    fig.update_layout(
        height=600,
        xaxis=dict(range=[-6.0, 6.0], zeroline=True, zerolinewidth=2),
        yaxis=dict(
            range=[-6.0, 6.0],
            zeroline=True,
            zerolinewidth=2,
            scaleanchor="x",
            scaleratio=1,
        ),
        margin=dict(l=20, r=20, t=20, b=20),
    )
    return fig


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

        st.divider()
        st.subheader("Animação contínua M(s)")
        s_val = st.slider("Progresso s (0 = Identidade, 1 = Matriz A)", 0.0, 1.0, 1.0, 0.05)
        animar = st.button("▶ Animar transformação (0 → 1)", use_container_width=True)

        st.divider()
        st.subheader("Vetor livre v = (x, y)")
        mostrar_vetor = st.checkbox("Testar vetor livre v", value=True)
        v1, v2 = st.columns(2)
        vx = v1.number_input("x", value=1.0, step=0.5, format="%.2f", disabled=not mostrar_vetor)
        vy = v2.number_input("y", value=1.0, step=0.5, format="%.2f", disabled=not mostrar_vetor)
        mostrar_decomposicao = st.checkbox(
            "Mostrar combinação x·T(e₁) + y·T(e₂)",
            value=True,
            disabled=not mostrar_vetor,
        )

        st.divider()
        mostrar_autovetores = st.checkbox("Mostrar direções de autovetores", value=True)
        mostrar_nucleo = st.checkbox("Destacar núcleo ker(T)", value=True)

    A = np.array([[a11, a12], [a21, a22]], dtype=float)
    vetor_v = np.array([vx, vy], dtype=float)
    info = analisar_matriz_2x2(A)

    col_graf, col_info = st.columns([2, 1])

    with col_graf:
        plot_box = st.empty()
        if animar:
            for idx, passo in enumerate(np.linspace(0.0, 1.0, 21)):
                M_passo = interpolar_matriz(A, float(passo))
                fig_passo = _montar_figura(
                    M_passo,
                    info,
                    vetor_v,
                    mostrar_autovetores,
                    mostrar_nucleo,
                    mostrar_vetor,
                    mostrar_decomposicao,
                )
                plot_box.plotly_chart(fig_passo, use_container_width=True, key=f"alglin_anim_{idx}")
                time.sleep(0.05)
        else:
            M_atual = interpolar_matriz(A, float(s_val))
            fig = _montar_figura(
                M_atual,
                info,
                vetor_v,
                mostrar_autovetores,
                mostrar_nucleo,
                mostrar_vetor,
                mostrar_decomposicao,
            )
            plot_box.plotly_chart(fig, use_container_width=True, key="alglin_estatico")

            if s_val < 1.0:
                det_s = float(np.linalg.det(M_atual))
                st.caption(
                    f"Estado intermediário M({s_val:.2f}) = (1 - s)I + sA  |  det(M(s)) = {det_s:.3f}"
                )

    with col_info:
        st.subheader("Propriedades de A")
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

        if mostrar_vetor:
            st.divider()
            st.subheader("Ação no Vetor v")
            v_info = analisar_vetor_2d(A, vetor_v)
            vx_s, vy_s = v_info["v_sym"][0], v_info["v_sym"][1]
            sinal_y = "-" if vy_s < 0 else "+"
            vy_abs = sp.Abs(vy_s)

            st.latex(
                rf"T(\mathbf{{v}}) = {sp.latex(vx_s)}{sp.latex(v_info['e1_sym'])} "
                rf"{sinal_y} {sp.latex(vy_abs)}{sp.latex(v_info['e2_sym'])} "
                rf"= {sp.latex(v_info['Tv_sym'])}"
            )

            if v_info["v_nulo"]:
                st.caption("Vetor nulo sempre é levado na origem (e por definição não é autovetor).")
            elif v_info["esta_no_nucleo"]:
                st.info("Vetor pertence ao núcleo ker(T) — ou seja, é autovetor com λ = 0.")
            elif v_info["eh_autovetor"]:
                st.success(f"Autovetor detectado! T(v) = ({v_info['lambda_auto']})·v.")
