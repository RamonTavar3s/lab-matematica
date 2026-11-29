import streamlit as st

from views import page_alglin, page_calculo

st.set_page_config(page_title="Lab de Matemática", layout="wide")

with st.sidebar:
    st.title("Navegação")
    pagina = st.radio(
        "Escolha o módulo:",
        ["Álgebra Linear 2D", "Cálculo II"],
    )
    st.divider()

if pagina == "Álgebra Linear 2D":
    page_alglin.render()
else:
    page_calculo.render()
