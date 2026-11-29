import numpy as np
import streamlit as st
import sympy as sp


@st.cache_data(show_spinner=False)
def analisar_matriz_2x2(matriz: np.ndarray) -> dict:
    M_sym = sp.Matrix(
        [[sp.nsimplify(float(val), rational=True) for val in row] for row in matriz]
    )

    det = M_sym.det()
    posto = M_sym.rank()
    nucleo = M_sym.nullspace()
    imagem = M_sym.columnspace()

    autovalores, autovetores = np.linalg.eig(matriz)
    auto_reais = []
    for i, val in enumerate(autovalores):
        if np.isclose(val.imag, 0.0, atol=1e-9):
            v = autovetores[:, i].real
            norma = np.linalg.norm(v)
            if norma > 1e-12:
                auto_reais.append((float(val.real), v / norma))

    return {
        "sym": M_sym,
        "det": det,
        "posto": posto,
        "nucleo": nucleo,
        "imagem": imagem,
        "autovalores_np": autovalores,
        "auto_reais": auto_reais,
    }


def interpolar_matriz(matriz: np.ndarray, s: float) -> np.ndarray:
    return (1.0 - s) * np.eye(2) + s * matriz


@st.cache_data(show_spinner=False)
def analisar_vetor_2d(matriz: np.ndarray, vetor: np.ndarray) -> dict:
    M_sym = sp.Matrix(
        [[sp.nsimplify(float(val), rational=True) for val in row] for row in matriz]
    )
    v_sym = sp.Matrix([sp.nsimplify(float(val), rational=True) for val in vetor])
    Tv_sym = M_sym * v_sym

    v_nulo = v_sym[0] == 0 and v_sym[1] == 0
    esta_no_nucleo = Tv_sym[0] == 0 and Tv_sym[1] == 0

    eh_autovetor = False
    lambda_auto = None
    if not v_nulo:
        det_colinear = sp.simplify(v_sym[0] * Tv_sym[1] - v_sym[1] * Tv_sym[0])
        if det_colinear == 0:
            eh_autovetor = True
            lambda_auto = (
                sp.simplify(Tv_sym[0] / v_sym[0])
                if v_sym[0] != 0
                else sp.simplify(Tv_sym[1] / v_sym[1])
            )

    return {
        "v_sym": v_sym,
        "Tv_sym": Tv_sym,
        "e1_sym": M_sym[:, 0],
        "e2_sym": M_sym[:, 1],
        "v_nulo": v_nulo,
        "esta_no_nucleo": esta_no_nucleo,
        "eh_autovetor": eh_autovetor,
        "lambda_auto": lambda_auto,
    }


@st.cache_data(show_spinner=False)
def gerar_malha_transformada(matriz: np.ndarray, limite: int = 5):
    coords = np.arange(-limite, limite + 1, 1)
    t = np.linspace(-limite, limite, 60)

    x_orig, y_orig = [], []
    x_trans, y_trans = [], []

    for c in coords:
        for xs, ys in [(np.full_like(t, c), t), (t, np.full_like(t, c))]:
            pts = np.vstack([xs, ys])
            pts_t = matriz @ pts

            x_orig.extend(xs.tolist() + [None])
            y_orig.extend(ys.tolist() + [None])
            x_trans.extend(pts_t[0].tolist() + [None])
            y_trans.extend(pts_t[1].tolist() + [None])

    return (x_orig, y_orig), (x_trans, y_trans)
