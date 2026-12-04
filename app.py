from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

CAMINHO_MODELO = Path("modelo/modelo_previnad.pkl")
VERDE = "#0F6B5A"
VERMELHO = "#B3261E"

st.set_page_config(page_title="PrevInad", layout="wide")

st.markdown(
    """
<style>
[data-testid="stSidebar"][aria-expanded="true"] { min-width: 430px !important; }
.block-container { padding-top: 2rem; }
</style>
""",
    unsafe_allow_html=True,
)

ROTULOS = {
    "idade": "Idade",
    "renda_mensal": "Renda mensal",
    "qtd_dependentes": "Dependentes",
    "uso_limite_credito": "Uso do limite de crédito",
    "razao_endividamento": "Razão de endividamento",
    "qtd_emprestimos_abertos": "Empréstimos e linhas abertos",
    "qtd_emprestimos_imobiliarios": "Empréstimos imobiliários",
    "qtd_atrasos_30_59_dias": "Atrasos de 30 a 59 dias",
    "qtd_atrasos_60_89_dias": "Atrasos de 60 a 89 dias",
    "qtd_atrasos_90_dias": "Atrasos de 90 dias ou mais",
}

PADRAO = {
    "idade": 40,
    "renda_mensal": 5000,
    "qtd_dependentes": 0,
    "uso_limite_credito": 0.30,
    "razao_endividamento": 0.40,
    "qtd_emprestimos_abertos": 5,
    "qtd_emprestimos_imobiliarios": 1,
    "qtd_atrasos_30_59_dias": 0,
    "qtd_atrasos_60_89_dias": 0,
    "qtd_atrasos_90_dias": 0,
}

PERFIL_BAIXO = {
    "idade": 45,
    "renda_mensal": 8000,
    "qtd_dependentes": 1,
    "uso_limite_credito": 0.10,
    "razao_endividamento": 0.25,
    "qtd_emprestimos_abertos": 6,
    "qtd_emprestimos_imobiliarios": 1,
    "qtd_atrasos_30_59_dias": 0,
    "qtd_atrasos_60_89_dias": 0,
    "qtd_atrasos_90_dias": 0,
}

PERFIL_ALTO = {
    "idade": 28,
    "renda_mensal": 2500,
    "qtd_dependentes": 3,
    "uso_limite_credito": 1.10,
    "razao_endividamento": 0.90,
    "qtd_emprestimos_abertos": 9,
    "qtd_emprestimos_imobiliarios": 0,
    "qtd_atrasos_30_59_dias": 3,
    "qtd_atrasos_60_89_dias": 2,
    "qtd_atrasos_90_dias": 2,
}

for chave, valor in PADRAO.items():
    st.session_state.setdefault(chave, valor)


def aplicar_perfil(perfil):
    for chave, valor in perfil.items():
        st.session_state[chave] = valor


@st.cache_resource
def carregar_artefato():
    """Carrega o dicionário salvo pelo treino: modelo, colunas e limiar."""
    if not CAMINHO_MODELO.exists():
        return None
    return joblib.load(CAMINHO_MODELO)


def pct(x):
    return f"{x * 100:.1f}".replace(".", ",") + "%"


def escore(x, casas=2):
    return f"{x:.{casas}f}".replace(".", ",")


def contribuicoes(modelo, dados):
    """Peso de cada campo na previsão (valores SHAP calculados pelo próprio XGBoost)."""
    try:
        import xgboost as xgb

        resultado = modelo.get_booster().predict(xgb.DMatrix(dados), pred_contribs=True)
        return dict(zip(dados.columns, resultado[0][:-1]))
    except Exception:
        return None


def formatar_valor(coluna, valor):
    if coluna == "renda_mensal":
        return "R$ " + f"{valor:,.0f}".replace(",", ".")
    if isinstance(valor, float):
        return f"{valor:.2f}".replace(".", ",")
    return str(valor)


def cartao_resultado(prob, limiar):
    alerta = prob >= limiar
    cor = VERMELHO if alerta else VERDE
    fundo = "#FDECEA" if alerta else "#E6F4EF"
    titulo = "Alerta de inadimplência" if alerta else "Sem alerta de inadimplência"
    texto = (
        "O escore passou do limiar do modelo. Vale revisar o caso e oferecer renegociação antes do atraso."
        if alerta
        else "O escore está abaixo do limiar do modelo."
    )
    preenchido = min(prob, 1.0) * 100
    marca = min(limiar, 1.0) * 100
    return (
        f'<div style="background:{fundo};border-left:8px solid {cor};border-radius:12px;padding:22px 26px;">'
        f'<div style="color:{cor};font-weight:700;font-size:1.1rem;">{titulo}</div>'
        f'<div style="color:#44514D;font-size:0.9rem;margin-top:8px;">Escore de risco (0 a 1)</div>'
        f'<div style="color:{cor};font-weight:800;font-size:3.4rem;line-height:1.1;margin:0 0 2px 0;">{escore(prob)}</div>'
        f'<div style="color:#44514D;margin-bottom:18px;">{texto}</div>'
        f'<div style="position:relative;height:16px;background:#D5DFDB;border-radius:8px;">'
        f'<div style="width:{preenchido}%;height:16px;background:{cor};border-radius:8px;"></div>'
        f'<div style="position:absolute;left:{marca}%;top:-7px;width:3px;height:30px;background:#1F2A27;"></div>'
        f"</div>"
        f'<div style="position:relative;height:22px;font-size:0.85rem;color:#44514D;margin-top:10px;">'
        f'<span style="position:absolute;left:{marca}%;transform:translateX(-50%);white-space:nowrap;">limiar do modelo: {escore(limiar, 3)}</span>'
        f"</div>"
        f"</div>"
    )


def barras_fatores(pesos, valores, quantidade=4):
    principais = sorted(pesos.items(), key=lambda item: abs(item[1]), reverse=True)[:quantidade]
    maior = max(abs(v) for _, v in principais) or 1.0
    linhas = []
    for coluna, peso in principais:
        sobe = peso > 0
        cor = VERMELHO if sobe else VERDE
        sentido = "aumenta o risco" if sobe else "reduz o risco"
        largura = abs(peso) / maior * 100
        rotulo = f"{ROTULOS[coluna]}: {formatar_valor(coluna, valores[coluna])}"
        linhas.append(
            f'<div style="margin-bottom:14px;">'
            f'<div style="display:flex;justify-content:space-between;font-size:0.95rem;">'
            f'<span>{rotulo}</span><span style="color:{cor};font-weight:600;">{sentido}</span></div>'
            f'<div style="height:10px;background:#E3EBE8;border-radius:5px;margin-top:4px;">'
            f'<div style="width:{largura}%;height:10px;background:{cor};border-radius:5px;"></div></div>'
            f"</div>"
        )
    return "".join(linhas)


artefato = carregar_artefato()

st.markdown(
    f'<h1 style="color:{VERDE};margin-bottom:0;">PrevInad</h1>'
    '<p style="color:#5B6B66;font-size:1.1rem;margin-top:0;">'
    "Alerta precoce de inadimplência com aprendizado de máquina</p>",
    unsafe_allow_html=True,
)

if artefato is None:
    st.error(f"Arquivo do modelo não encontrado em {CAMINHO_MODELO}. Rode `git pull` e confira a pasta modelo.")
    st.stop()

modelo = artefato["modelo"]
colunas = artefato["colunas"]
limiar = float(artefato["limiar"])

# ---------- Barra lateral ----------
st.sidebar.header("Perfil do cliente")
st.sidebar.caption("Preencha os campos. O resultado muda sozinho a cada ajuste.")

col_a, col_b = st.sidebar.columns(2)
col_a.button("Perfil de baixo risco", on_click=aplicar_perfil, args=(PERFIL_BAIXO,))
col_b.button("Perfil de alto risco", on_click=aplicar_perfil, args=(PERFIL_ALTO,))

st.sidebar.subheader("Dados pessoais e renda")
st.sidebar.slider("Idade", 18, 100, key="idade", help="Idade do cliente em anos completos.")
st.sidebar.number_input(
    "Renda mensal (R$)", 0, 200000, step=500, key="renda_mensal", help="Renda mensal bruta, antes dos descontos."
)
st.sidebar.slider(
    "Dependentes", 0, 10, key="qtd_dependentes", help="Pessoas que dependem financeiramente do cliente, como filhos e cônjuge."
)

st.sidebar.subheader("Crédito")
st.sidebar.slider(
    "Uso do limite de crédito",
    0.0,
    1.5,
    step=0.05,
    key="uso_limite_credito",
    help="Parte do limite de cartões e linhas de crédito que já está usada. 0,30 é 30% do limite, 1,00 é o limite todo.",
)
st.sidebar.slider(
    "Razão de endividamento",
    0.0,
    3.0,
    step=0.05,
    key="razao_endividamento",
    help="Quanto da renda mensal vai para dívidas e despesas fixas. 0,40 é 40% da renda.",
)
st.sidebar.slider(
    "Empréstimos e linhas de crédito abertos",
    0,
    30,
    key="qtd_emprestimos_abertos",
    help="Quantos empréstimos (como financiamento de carro) e linhas de crédito (como cartões) estão ativos.",
)
st.sidebar.slider(
    "Empréstimos imobiliários",
    0,
    10,
    key="qtd_emprestimos_imobiliarios",
    help="Financiamentos e linhas de crédito ligados a imóveis.",
)

st.sidebar.subheader("Histórico de atrasos")
st.sidebar.slider(
    "Atrasos de 30 a 59 dias", 0, 10, key="qtd_atrasos_30_59_dias", help="Vezes que o cliente atrasou de 30 a 59 dias nos últimos dois anos."
)
st.sidebar.slider(
    "Atrasos de 60 a 89 dias", 0, 10, key="qtd_atrasos_60_89_dias", help="Vezes que o cliente atrasou de 60 a 89 dias nos últimos dois anos."
)
st.sidebar.slider(
    "Atrasos de 90 dias ou mais", 0, 10, key="qtd_atrasos_90_dias", help="Vezes que o cliente atrasou 90 dias ou mais nos últimos dois anos."
)

valores = {coluna: st.session_state[coluna] for coluna in ROTULOS}
# As colunas precisam estar na mesma ordem usada no treino.
dados = pd.DataFrame([valores])[colunas]
prob = float(modelo.predict_proba(dados)[0][1])

# ---------- Página principal ----------
aba_simulador, aba_guia, aba_modelo = st.tabs(["Simulador", "Guia dos campos", "Sobre o modelo"])

with aba_simulador:
    st.markdown(cartao_resultado(prob, limiar), unsafe_allow_html=True)

    pesos = contribuicoes(modelo, dados)
    if pesos:
        st.subheader("O que mais pesou nesta previsão")
        st.markdown(barras_fatores(pesos, valores), unsafe_allow_html=True)
        st.caption(
            "Cada barra mostra o quanto o campo empurrou a previsão para cima (vermelho) ou para baixo (verde), "
            "em relação ao risco médio da base de treino."
        )

    with st.expander("Dados enviados ao modelo"):
        st.dataframe(dados)

with aba_guia:
    st.subheader("Como preencher cada campo")
    st.markdown(
        """
| Campo | O que é | Como preencher |
|---|---|---|
| Idade | Idade do cliente em anos completos. | De 18 a 100. |
| Renda mensal | Quanto o cliente ganha por mês, antes dos descontos. | Em reais. |
| Dependentes | Pessoas que dependem financeiramente do cliente, como filhos e cônjuge. | 0 se não houver. |
| Uso do limite de crédito | Parte do limite de cartões e linhas de crédito que já está usada. | 0,30 é 30% do limite. 1,00 é o limite todo. Acima de 1, passou do limite. |
| Razão de endividamento | Quanto da renda mensal vai para pagar dívidas e despesas fixas. | 0,40 é 40% da renda. Acima de 1, os compromissos são maiores que a renda. |
| Empréstimos e linhas abertos | Empréstimos (como financiamento de carro) e linhas de crédito (como cartões) ainda ativos. | Conte cada um. |
| Empréstimos imobiliários | Financiamentos e linhas de crédito ligados a imóveis. | 0 se não houver. |
| Atrasos de 30 a 59 dias | Quantas vezes o cliente atrasou um pagamento de 30 a 59 dias nos últimos dois anos. | 0 se nunca atrasou. |
| Atrasos de 60 a 89 dias | Quantas vezes atrasou de 60 a 89 dias nos últimos dois anos. | 0 se nunca atrasou. |
| Atrasos de 90 dias ou mais | Quantas vezes atrasou 90 dias ou mais nos últimos dois anos. | 0 se nunca atrasou. |
"""
    )
    st.caption("Os botões de perfil de baixo e alto risco, na lateral, preenchem todos os campos de uma vez.")

with aba_modelo:
    st.subheader("Sobre o modelo")
    st.markdown(
        f"""
O PrevInad usa um modelo XGBoost treinado com o conjunto Give Me Some Credit, do Kaggle (2011). Ele calcula um
escore de risco de o cliente atrasar 90 dias ou mais nos dois anos seguintes. O escore ordena os clientes por risco,
mas não é uma probabilidade calibrada, porque o treino usou pesos de classe.

O limiar do modelo é {escore(limiar, 3)}. Acima dele, o cliente entra em alerta. No conjunto de teste, esse limiar
detecta cerca de 79% dos inadimplentes e sinaliza cerca de 27% dos clientes. Com um limiar menor o modelo pega mais
inadimplentes, mas gera mais alertas indevidos.

Os dados são de 2011 e não há garantia de que representem o consumidor brasileiro de hoje. O escore apoia a revisão
feita por uma pessoa e não decide crédito sozinho.
"""
    )

st.caption("Protótipo da disciplina SIN 323, UFV. O escore de risco apoia uma revisão humana e não decide crédito sozinho.")