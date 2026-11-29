import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp

from core.calculo import analisar_parametrica, analisar_polar, gerar_conica_polar

PRESETS_PARAM = {
    "Cicloide": ("t - sen(t)", "1 - cos(t)", 0.0, 6.28),
    "Astroide": ("cos(t)^3", "sen(t)^3", 0.0, 6.28),
    "Lissajous (2:3)": ("sen(2*t)", "sen(3*t)", 0.0, 6.28),
    "Parábola parametrizada": ("t^2 - 1", "t^3 - 3*t", -2.5, 2.5),
}

PRESETS_POLAR = {
    "Cardioide: 1 + cos(θ)": ("1 + cos(theta)", 0.0, 2.0),
    "Círculo polar: 2*cos(θ)": ("2*cos(theta)", 0.0, 1.0),
    "Rosa de 4 pétalas: cos(2θ)": ("cos(2*theta)", 0.0, 2.0),
    "Limaçon com laço: 1 + 2*cos(θ)": ("1 + 2*cos(theta)", 0.0, 2.0),
    "Espiral de Arquimedes: 0.3*θ": ("0.3*theta", 0.0, 4.0),
}


def _aba_parametricas():
    col_ctrl, col_graf = st.columns([1, 2])

    with col_ctrl:
        preset = st.selectbox("Exemplos prontos", list(PRESETS_PARAM.keys()))
        x_def, y_def, tmin_def, tmax_def = PRESETS_PARAM[preset]

        x_str = st.text_input("x(t)", value=x_def, key=f"px_{preset}")
        y_str = st.text_input("y(t)", value=y_def, key=f"py_{preset}")

        c1, c2 = st.columns(2)
        t_min = c1.number_input("t mínimo", value=tmin_def, step=0.5, key=f"tmin_{preset}")
        t_max = c2.number_input("t máximo", value=tmax_def, step=0.5, key=f"tmax_{preset}")

        if t_max <= t_min:
            st.error("O valor de t máximo deve ser maior que t mínimo.")
            return

        t0 = st.slider(
            "Ponto atual t₀",
            min_value=float(t_min),
            max_value=float(t_max),
            value=float((t_min + t_max) / 2.0),
            step=0.05,
        )
        escala_vec = st.slider("Escala visual do vetor tangente", 0.2, 2.0, 0.8, 0.1)

    try:
        res = analisar_parametrica(x_str, y_str, t_min, t_max, t0)
    except Exception as err:
        st.error(f"Não foi possível interpretar a fórmula: {err}")
        return

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res["x_vals"], y=res["y_vals"], mode="lines", line=dict(color="#38bdf8", width=3), name="Curva (x(t), y(t))"))

    if res["x0"] is not None and res["y0"] is not None:
        fig.add_trace(go.Scatter(x=[res["x0"]], y=[res["y0"]], mode="markers", marker=dict(color="#f59e0b", size=11), name=f"P(t₀ = {t0:.2f})"))

        if res["dx0"] is not None and res["dy0"] is not None:
            vx, vy = res["dx0"], res["dy0"]
            norma = np.hypot(vx, vy)
            if norma > 1e-9:
                ux, uy = (vx / norma) * escala_vec, (vy / norma) * escala_vec
                fig.add_trace(go.Scatter(
                    x=[res["x0"], res["x0"] + ux],
                    y=[res["y0"], res["y0"] + uy],
                    mode="lines+markers",
                    line=dict(color="#ef4444", width=3),
                    marker=dict(size=[1, 8]),
                    name="Direção tangente",
                ))

    fig.update_layout(
        height=540,
        xaxis=dict(zeroline=True, zerolinewidth=1.5),
        yaxis=dict(zeroline=True, zerolinewidth=1.5, scaleanchor="x", scaleratio=1),
        margin=dict(l=20, r=20, t=20, b=20),
    )

    with col_graf:
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Comprimento de arco L", f"{res['comprimento']:.4f}" if np.isfinite(res["comprimento"]) else "Indefinido")
    m2.metric("Inclinação dy/dx em t₀", f"{res['dy_dx_val']:.4f}" if res["dy_dx_val"] is not None else "Vertical / Indef.")
    m3.metric("Concavidade d²y/dx² em t₀", f"{res['d2y_dx2_val']:.4f}" if res["d2y_dx2_val"] is not None else "Indefinida")

    with st.expander("Expressões simbólicas (derivadas paramétricas)", expanded=True):
        st.latex(rf"\frac{{dx}}{{dt}} = {sp.latex(res['dx_expr'])} \qquad \frac{{dy}}{{dt}} = {sp.latex(res['dy_expr'])}")
        if res["dy_dx_expr"] is not None:
            st.latex(rf"\frac{{dy}}{{dx}} = {sp.latex(res['dy_dx_expr'])}")
        if res["d2y_dx2_expr"] is not None:
            st.latex(rf"\frac{{d^2y}}{{dx^2}} = \frac{{\frac{{d}}{{dt}}(dy/dx)}}{{dx/dt}} = {sp.latex(res['d2y_dx2_expr'])}")


def _aba_polares():
    col_ctrl, col_graf = st.columns([1, 2])

    with col_ctrl:
        preset = st.selectbox("Exemplos prontos", list(PRESETS_POLAR.keys()))
        r_def, th_min_pi, th_max_pi = PRESETS_POLAR[preset]

        r_str = st.text_input("r(θ) — use 'theta' ou 'θ'", value=r_def, key=f"pr_{preset}")
        th_min_mult = st.slider("θ mínimo (múltiplos de π)", 0.0, 2.0, float(th_min_pi), 0.1, key=f"thmin_{preset}")
        th_max_mult = st.slider("θ máximo (múltiplos de π)", 0.2, 4.0, float(th_max_pi), 0.1, key=f"thmax_{preset}")

        if th_max_mult <= th_min_mult:
            st.error("θ máximo deve ser maior que θ mínimo.")
            return

        th0_mult = st.slider(
            "Ângulo atual θ₀ (múltiplos de π)",
            min_value=float(th_min_mult),
            max_value=float(th_max_mult),
            value=float(th_min_mult + 0.25 * (th_max_mult - th_min_mult)),
            step=0.05,
        )

    th_min = th_min_mult * np.pi
    th_max = th_max_mult * np.pi
    th0 = th0_mult * np.pi

    try:
        res = analisar_polar(r_str, th_min, th_max, th0)
    except Exception as err:
        st.error(f"Não foi possível interpretar r(θ): {err}")
        return

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res["x_vals"], y=res["y_vals"], mode="lines", line=dict(color="#a855f7", width=3), name="Curva polar"))

    if res["x0"] is not None and res["y0"] is not None and res["r0"] is not None:
        estilo = "solid" if res["r0"] >= 0 else "dash"
        rotulo_raio = f"Raio r(θ₀) = {res['r0']:.2f}" + (" (refletido)" if res["r0"] < 0 else "")
        fig.add_trace(go.Scatter(
            x=[0, res["x0"]],
            y=[0, res["y0"]],
            mode="lines+markers",
            line=dict(color="#f59e0b", width=2.5, dash=estilo),
            marker=dict(size=[5, 10]),
            name=rotulo_raio,
        ))

    fig.update_layout(
        height=540,
        xaxis=dict(zeroline=True, zerolinewidth=1.5),
        yaxis=dict(zeroline=True, zerolinewidth=1.5, scaleanchor="x", scaleratio=1),
        margin=dict(l=20, r=20, t=20, b=20),
    )

    with col_graf:
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Comprimento de arco L", f"{res['comprimento']:.4f}" if np.isfinite(res["comprimento"]) else "Indefinido")
    m2.metric("Área varrida ½∫r² dθ", f"{res['area']:.4f}" if np.isfinite(res["area"]) else "Indefinida")
    m3.metric("Raio r(θ₀)", f"{res['r0']:.4f}" if res["r0"] is not None else "Indefinido")

    st.caption("Dica: se o intervalo [θ_min, θ_max] percorrer a curva mais de uma vez (como 2·cos(θ) em [0, 2π]), a integral de área e o comprimento contam o trecho repetido em dobro.")
    st.latex(rf"r(\theta) = {sp.latex(res['r_expr'])} \qquad \frac{{dr}}{{d\theta}} = {sp.latex(res['dr_expr'])}")


def _aba_conicas():
    col_ctrl, col_graf = st.columns([1, 2])

    with col_ctrl:
        e = st.slider("Excentricidade (e)", 0.10, 2.50, 0.70, 0.05)
        d = st.slider("Distância do foco à diretriz (d)", 0.50, 5.00, 2.00, 0.25)
        orientacao = st.radio("Função trigonométrica", ["cos", "sin"], horizontal=True)
        sinal_txt = st.radio("Sinal no denominador (1 ± e·f(θ))", ["+", "-"], horizontal=True)
        sinal = 1 if sinal_txt == "+" else -1

        res = gerar_conica_polar(e, d, orientacao, sinal)
        st.subheader(res["tipo"])
        st.latex(res["eq_latex"])
        st.latex(rf"\text{{Foco: }} (0, 0) \quad | \quad \text{{Diretriz: }} {res['dir_eixo']} = {res['dir_valor']:.2f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res["x"], y=res["y"], mode="lines", line=dict(color="#22c55e", width=3), name=res["tipo"]))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(color="#ef4444", size=11, symbol="star"), name="Foco (0, 0)"))

    lim = 10.0
    if res["dir_eixo"] == "x":
        fig.add_trace(go.Scatter(x=[res["dir_valor"], res["dir_valor"]], y=[-lim, lim], mode="lines", line=dict(color="#f59e0b", width=2, dash="dash"), name=f"Diretriz x = {res['dir_valor']:.2f}"))
    else:
        fig.add_trace(go.Scatter(x=[-lim, lim], y=[res["dir_valor"], res["dir_valor"]], mode="lines", line=dict(color="#f59e0b", width=2, dash="dash"), name=f"Diretriz y = {res['dir_valor']:.2f}"))

    fig.update_layout(
        height=560,
        xaxis=dict(range=[-lim, lim], zeroline=True, zerolinewidth=1.5),
        yaxis=dict(range=[-lim, lim], zeroline=True, zerolinewidth=1.5, scaleanchor="x", scaleratio=1),
        margin=dict(l=20, r=20, t=20, b=20),
    )

    with col_graf:
        st.plotly_chart(fig, use_container_width=True)


def render():
    st.title("Laboratório Interativo — Cálculo II")
    tab_param, tab_polar, tab_conica = st.tabs(
        ["Curvas Paramétricas", "Curvas Polares", "Cônicas Polares"]
    )

    with tab_param:
        _aba_parametricas()
    with tab_polar:
        _aba_polares()
    with tab_conica:
        _aba_conicas()
