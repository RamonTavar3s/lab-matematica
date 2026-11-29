# Laboratório Interativo de Matemática

Aplicação web em Python (Streamlit, Plotly, SymPy e NumPy) para visualização geométrica e análise simbólica de conteúdos de graduação em Física e Matemática.

## Módulos atuais

- **Álgebra Linear 2D:** deformação da malha cartesiana, área do quadrado unitário (`|det A|`), imagem da base canônica, autoespaços reais e núcleo `ker(T)`.
- **Cálculo II:** curvas paramétricas com vetor tangente e derivadas simbólicas (`dy/dx`, `d2y/dx2`), curvas polares com área e comprimento de arco, e explorador de cônicas polares por excentricidade.

## Executar localmente
@'
import numpy as np
import streamlit as st
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

t, theta = sp.symbols("t theta", real=True)

SIMBOLOS_SEGUROS = {
    "t": t,
    "theta": theta,
    "pi": sp.pi,
    "e": sp.E,
    "E": sp.E,
    "sin": sp.sin,
    "sen": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "tg": sp.tan,
    "sec": sp.sec,
    "csc": sp.csc,
    "cot": sp.cot,
    "sinh": sp.sinh,
    "senh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "sqrt": sp.sqrt,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "Abs": sp.Abs,
    "abs": sp.Abs,
}

TRANSFORMACOES = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def parse_expressao(texto: str) -> sp.Expr:
    texto_limpo = texto.strip().replace("θ", "theta")
    return parse_expr(
        texto_limpo,
        local_dict=SIMBOLOS_SEGUROS,
        transformations=TRANSFORMACOES,
    )


def avaliar_array(expr: sp.Expr, var: sp.Symbol, valores: np.ndarray) -> np.ndarray:
    valores = np.asarray(valores, dtype=float)
    fn = sp.lambdify(var, expr, modules=["numpy"])
    with np.errstate(divide="ignore", invalid="ignore"):
        res = fn(valores)
    if np.ndim(res) == 0:
        arr = np.full_like(valores, res, dtype=float)
    else:
        res_arr = np.asarray(res)
        if np.iscomplexobj(res_arr):
            arr = np.where(np.isclose(res_arr.imag, 0.0, atol=1e-9), res_arr.real, np.nan)
        else:
            arr = res_arr.astype(float)
    return arr


def avaliar_ponto(expr: sp.Expr, var: sp.Symbol, valor: float):
    if expr is None:
        return None
    try:
        sub = expr.subs(var, valor)
        if sub.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
            sub = sp.limit(expr, var, valor)
        num = complex(sub.evalf())
        if abs(num.imag) < 1e-7 and np.isfinite(num.real):
            return float(num.real)
    except Exception:
        return None
    return None


def integrar_trapezio(y: np.ndarray, x: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(x)
    if np.sum(mask) < 2:
        return float("nan")
    trap_fn = getattr(np, "trapezoid", None) or np.trapz
    return float(trap_fn(y[mask], x[mask]))


@st.cache_data(show_spinner=False)
def _base_parametrica(x_str: str, y_str: str, t_min: float, t_max: float) -> dict:
    x_expr = parse_expressao(x_str)
    y_expr = parse_expressao(y_str)

    dx_expr = sp.diff(x_expr, t)
    dy_expr = sp.diff(y_expr, t)

    dy_dx_expr = sp.simplify(dy_expr / dx_expr) if dx_expr != 0 else None
    d2y_dx2_expr = (
        sp.simplify(sp.diff(dy_dx_expr, t) / dx_expr)
        if dy_dx_expr is not None and dx_expr != 0
        else None
    )

    t_grid = np.linspace(t_min, t_max, 800)
    x_vals = avaliar_array(x_expr, t, t_grid)
    y_vals = avaliar_array(y_expr, t, t_grid)

    t_fine = np.linspace(t_min, t_max, 2000)
    dx_fine = avaliar_array(dx_expr, t, t_fine)
    dy_fine = avaliar_array(dy_expr, t, t_fine)
    comprimento = integrar_trapezio(np.sqrt(dx_fine**2 + dy_fine**2), t_fine)

    return {
        "x_expr": x_expr,
        "y_expr": y_expr,
        "dx_expr": dx_expr,
        "dy_expr": dy_expr,
        "dy_dx_expr": dy_dx_expr,
        "d2y_dx2_expr": d2y_dx2_expr,
        "x_vals": x_vals,
        "y_vals": y_vals,
        "comprimento": comprimento,
    }


def analisar_parametrica(x_str: str, y_str: str, t_min: float, t_max: float, t0: float) -> dict:
    base = _base_parametrica(x_str, y_str, t_min, t_max)
    return {
        **base,
        "x0": avaliar_ponto(base["x_expr"], t, t0),
        "y0": avaliar_ponto(base["y_expr"], t, t0),
        "dx0": avaliar_ponto(base["dx_expr"], t, t0),
        "dy0": avaliar_ponto(base["dy_expr"], t, t0),
        "dy_dx_val": avaliar_ponto(base["dy_dx_expr"], t, t0),
        "d2y_dx2_val": avaliar_ponto(base["d2y_dx2_expr"], t, t0),
    }


@st.cache_data(show_spinner=False)
def _base_polar(r_str: str, th_min: float, th_max: float) -> dict:
    r_expr = parse_expressao(r_str)
    dr_expr = sp.diff(r_expr, theta)

    th_grid = np.linspace(th_min, th_max, 1000)
    r_vals = avaliar_array(r_expr, theta, th_grid)
    x_vals = r_vals * np.cos(th_grid)
    y_vals = r_vals * np.sin(th_grid)

    th_fine = np.linspace(th_min, th_max, 2000)
    r_fine = avaliar_array(r_expr, theta, th_fine)
    dr_fine = avaliar_array(dr_expr, theta, th_fine)

    comprimento = integrar_trapezio(np.sqrt(r_fine**2 + dr_fine**2), th_fine)
    area = 0.5 * integrar_trapezio(r_fine**2, th_fine)

    return {
        "r_expr": r_expr,
        "dr_expr": dr_expr,
        "x_vals": x_vals,
        "y_vals": y_vals,
        "comprimento": comprimento,
        "area": area,
    }


def analisar_polar(r_str: str, th_min: float, th_max: float, th0: float) -> dict:
    base = _base_polar(r_str, th_min, th_max)
    r0 = avaliar_ponto(base["r_expr"], theta, th0)
    x0 = r0 * np.cos(th0) if r0 is not None else None
    y0 = r0 * np.sin(th0) if r0 is not None else None
    return {
        **base,
        "r0": r0,
        "x0": x0,
        "y0": y0,
    }


@st.cache_data(show_spinner=False)
def gerar_conica_polar(e: float, d: float, orientacao: str, sinal: int) -> dict:
    th = np.linspace(0.0, 2.0 * np.pi, 1800)
    trig = np.cos(th) if orientacao == "cos" else np.sin(th)
    denom = 1.0 + sinal * e * trig

    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(np.abs(denom) > 1.5e-2, (e * d) / denom, np.nan)
    r = np.where(np.abs(r) <= 25.0, r, np.nan)

    x = r * np.cos(th)
    y = r * np.sin(th)

    if np.isclose(e, 1.0, atol=1e-6):
        tipo = "Parábola (e = 1)"
    elif e < 1.0:
        tipo = "Elipse (0 < e < 1)"
    else:
        tipo = "Hipérbole (e > 1)"

    sinal_txt = "+" if sinal > 0 else "-"
    func_txt = r"\cos\theta" if orientacao == "cos" else r"\sin\theta"
    eq_latex = rf"r(\theta) = \frac{{{e * d:.2f}}}{{1 {sinal_txt} {e:.2f}{func_txt}}}"

    dir_valor = sinal * d
    dir_eixo = "x" if orientacao == "cos" else "y"

    return {
        "x": x,
        "y": y,
        "tipo": tipo,
        "eq_latex": eq_latex,
        "dir_eixo": dir_eixo,
        "dir_valor": dir_valor,
    }
