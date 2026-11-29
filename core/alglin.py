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
