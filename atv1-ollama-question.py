import streamlit as st
import requests
import json
import datetime
from io import BytesIO

st.set_page_config(page_title="Gerador de Questões com Ollama", layout="wide")
st.title("Gerador de Questões (Ollama)")
st.markdown(
    "Informe um tema e gere avaliações **Múltipla escolha**, **Dissertativas** ou **Desafio prático**, com quantidade configurável."
)

model = "llama3"
temperature = 0.7     # criatividade moderada
top_p = 0.95          # controle de variedade
max_tokens = 1024     # tamanho máximo aproximado da resposta

OLLAMA_URL = "http://localhost:11434/api/chat"

col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    tema = st.text_input("Tema das questões", placeholder="Ex.: Estruturas de repetição em Python")
with col2:
    dificuldade = st.selectbox("Nível de dificuldade", ["Fácil", "Intermediário", "Difícil"], index=1)
with col3:
    tipo_avaliacao = st.selectbox(
        "Tipo de avaliação",
        ["Múltipla escolha", "Dissertativas", "Desafio prático"],
        index=0
    )

qtde_questoes = st.number_input(
    "Quantidade de questões",
    min_value=1,
    max_value=10,
    value=3 if tipo_avaliacao == "Múltipla escolha" else 2 if tipo_avaliacao == "Dissertativas" else 1,
    step=1
)

instrucoes_extra = st.text_area(
    "Instruções adicionais (opcional)",
    placeholder="Ex.: focar em while/for, evitar listas, contexto acadêmico, etc."
)

gerar_btn = st.button("Gerar questões")

SYSTEM_PROMPT = """Você é um gerador de avaliações para cursos de tecnologia.
Produza conteúdo claro, objetivo e **em português brasileiro**.
Siga rigorosamente o formato pedido e **não inclua explicações fora da estrutura**.
"""

def prompt_mult_escolha(qtde: int) -> str:
    return f"""
## Parte — Múltipla Escolha ({qtde} questões)
- Gere **exatamente {qtde} questões**.
- Cada questão com **enunciado**, 4 alternativas **A-D** e **apenas uma correta**.
- Evite alternativas triviais ou claramente falsas.
- Ao final, traga o **Gabarito** no formato: `1) B  2) D  3) A ...`.
""".strip()

def prompt_dissertativas(qtde: int) -> str:
    return f"""
## Parte — Dissertativas ({qtde} questões)
- Gere **exatamente {qtde} questões**.
- Para cada questão, inclua **respostas esperadas** em bullet points (objetivas).
- Inclua **critérios de correção** breves: clareza, domínio do conceito, exemplos.
""".strip()

def prompt_desafio(qtde: int) -> str:
    return f"""
## Parte — Desafio Prático ({qtde} exercício(s))
- Gere **exatamente {qtde} desafio(s)**.
- Inclua: **descrição do problema**, **requisitos**, **critérios de avaliação** (rubrica com 4–5 itens)
  e **exemplo de entrada/saída**.
- Liste **dicas/armadilhas** comuns (breve).
""".strip()

def montar_prompt_usuario(tema: str, dificuldade: str, instrucoes: str, tipo: str, qtde: int) -> str:
    extra = f"\nObservações do docente: {instrucoes.strip()}" if instrucoes.strip() else ""

    if tipo == "Múltipla escolha":
        corpo = prompt_mult_escolha(qtde)
    elif tipo == "Dissertativas":
        corpo = prompt_dissertativas(qtde)
    else:
        corpo = prompt_desafio(qtde)

    return f"""
        Gere uma avaliação sobre o tema **{tema}** com *nível {dificuldade}* contendo **apenas** a seção abaixo:
        
        {corpo}
        
        ### Restrições de formatação
        - Use **apenas Markdown**.
        - **Não** inclua nenhuma outra seção além da solicitada.
        - **Não** explique sobre si mesmo.
        - **Não** inclua código de correção automática.
        - **Não** repita conteúdo.
        
        {extra}
        """.strip()

def stream_ollama_chat(model: str, system_prompt: str, user_prompt: str,
                       temperature: float, top_p: float, max_tokens: int):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": True,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": max_tokens
        }
    }

    with requests.post(
        OLLAMA_URL,
        headers={"Content-Type": "application/json"},
        json=payload,
        stream=True,
        timeout=600
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("message"):
                    content = obj["message"].get("content", "")
                    if content:
                        yield content
                if obj.get("done"):
                    break
            except json.JSONDecodeError:
                continue

if gerar_btn:
    if not tema.strip():
        st.warning("Digite um tema para gerar as questões.")
    else:
        st.subheader("Resultado")
        placeholder = st.empty()
        acumulado = ""

        user_prompt = montar_prompt_usuario(tema, dificuldade, instrucoes_extra, tipo_avaliacao, qtde_questoes)

        try:
            for chunk in stream_ollama_chat(
                model=model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=temperature,
                top_p=top_p,
                max_tokens=int(max_tokens),
            ):
                acumulado += chunk
                placeholder.markdown(acumulado)
        except requests.exceptions.RequestException as e:
            st.error(f"Erro ao chamar Ollama: {e}")

        if acumulado.strip():
            st.success("Geração concluída!")

            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"avaliacao_{tipo_avaliacao.lower().replace(' ', '_')}_{qtde_questoes}q_{ts}.md"
            buffer = BytesIO(acumulado.encode("utf-8"))

            st.download_button(
                label="Baixar .md",
                data=buffer,
                file_name=filename,
                mime="text/markdown"
            )

            with st.expander("Ver prompt enviado (para auditoria)"):
                st.code(user_prompt, language="markdown")

st.caption("Modelo: llama3 | Temperature=0.7 | Top-p=0.95 | Máx. 1024 tokens")
