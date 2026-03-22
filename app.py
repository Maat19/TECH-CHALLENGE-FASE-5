import streamlit as st
import pandas as pd
import pickle

# =========================
# CONFIG
# =========================
st.set_page_config(page_title="Risco de Defasagem", layout="centered")

st.title("📊 Previsão de Risco de Defasagem")

st.markdown("""
Este modelo estima a **probabilidade de um aluno entrar em defasagem** com base em indicadores acadêmicos, comportamentais e psicossociais.

👉 O objetivo é permitir **ações preventivas antecipadas**.
""")

# =========================
# LOAD MODEL
# =========================
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# =========================
# INPUTS
# =========================
st.subheader("📥 Insira os dados do aluno")

st.markdown("### 📘 Indicadores")

ida = st.slider(
    "IDA (Desempenho Acadêmico)",
    0.0, 10.0, 5.0,
    help="Representa o desempenho escolar do aluno. Valores maiores indicam melhor desempenho."
)

ieg = st.slider(
    "IEG (Engajamento)",
    0.0, 10.0, 5.0,
    help="Mede o nível de participação e envolvimento nas atividades."
)

iaa = st.slider(
    "IAA (Autoavaliação)",
    0.0, 10.0, 5.0,
    help="Reflete como o próprio aluno percebe seu desempenho."
)

ips = st.slider(
    "IPS (Aspectos Psicossociais)",
    0.0, 10.0, 5.0,
    help="Relaciona-se ao contexto emocional e social do aluno."
)

ipp = st.slider(
    "IPP (Aspectos Psicopedagógicos)",
    0.0, 10.0, 5.0,
    help="Avalia dificuldades cognitivas e de aprendizagem."
)

ipv = st.slider(
    "IPV (Ponto de Virada)",
    0.0, 10.0, 5.0,
    help="Indica mudanças importantes na trajetória do aluno."
)

# =========================
# PREDIÇÃO
# =========================
if st.button("🔍 Prever risco"):
    
    input_data = pd.DataFrame({
        'ida': [ida],
        'ieg': [ieg],
        'iaa': [iaa],
        'ips': [ips],
        'ipp': [ipp],
        'ipv': [ipv]
    })
    
    prob = model.predict_proba(input_data)[0][1]

    # Classificação
    if prob < 0.3:
        nivel = "🟢 Baixo"
        interpretacao = "O aluno apresenta baixo risco de defasagem. O acompanhamento pode ser contínuo, sem necessidade de intervenção imediata."
        
    elif prob < 0.7:
        nivel = "🟡 Médio"
        interpretacao = "O aluno apresenta sinais de atenção. Recomenda-se monitoramento mais próximo e possíveis ações preventivas."
        
    else:
        nivel = "🔴 Alto"
        interpretacao = "O aluno apresenta alto risco de defasagem. Recomenda-se intervenção imediata com suporte pedagógico e psicossocial."

    # =========================
    # RESULTADO
    # =========================
    st.subheader("📊 Resultado")

    col1, col2 = st.columns(2)

    col1.metric("Probabilidade de risco", f"{prob:.2%}")
    col2.metric("Nível de risco", nivel)

    st.progress(float(prob))

    st.markdown("### 🧠 Interpretação")
    st.write(interpretacao)

# =========================
# INFO
# =========================
st.markdown("---")

st.markdown("### 📌 O que significa o risco?")

st.markdown("""
- 🟢 **Baixo risco:** aluno com bom desempenho e estabilidade  
- 🟡 **Médio risco:** sinais de alerta — atenção necessária  
- 🔴 **Alto risco:** alta probabilidade de defasagem — intervenção urgente  
""")

st.markdown("### ℹ️ Sobre o modelo")

st.write("""
Este modelo utiliza algoritmos de machine learning para identificar padrões nos dados dos alunos,
permitindo prever situações de risco e apoiar a tomada de decisão educacional.
""")