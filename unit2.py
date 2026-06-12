# =============================================================================
# AGENTE DE IA PARA ANÁLISE DE FILMES (2009–2019) — VERSÃO CORRIGIDA
# =============================================================================
# Correções aplicadas:
#   1. Modelo trocado para granite3.3:8b (suporte real a tool use)
#   2. Loop agêntico com múltiplas rodadas (max_iterations)
#   3. Histórico montado corretamente com role "tool" e tool_call_id
#   4. Validação de argumentos sem sobrescrever o que o LLM decidiu
#   5. Fallback informativo quando nenhuma tool é chamada
#   6. Chat interativo com memória de turno (histórico acumulado)
# =============================================================================

# ── CÉLULA 1 — Instalação ────────────────────────────────────────────────────
# Execute antes no terminal: pip install ollama pandas kagglehub rich

# ── CÉLULA 2 — Imports e configuração ────────────────────────────────────────

import sys
import threading
import subprocess
import os
import sqlite3
import time
import json
import re
import inspect
import pandas as pd
import kagglehub
from ollama import chat
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

# CORREÇÃO: Força UTF-8 no console do Windows para evitar erros de encoding com Rich
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# Usa o console do Rich diretamente (evita problemas com o legacy Windows terminal)
console = Console(force_terminal=True)
print = console.print

# CORREÇÃO: qwen2.5:3b é muito mais rápido (1.9GB) e tem bom suporte a tool use.
# granite3.3:8b funciona mas é lento para rodar localmente.
# Alternativas: qwen2.5:7b (melhor qualidade, mais lento), llama3.2:3b
MODEL = "qwen2.5:3b"
DB_NAME = "filmes.db"

def _start_ollama():
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

thread = threading.Thread(target=_start_ollama, daemon=True)
thread.start()
time.sleep(3)

print(Panel(f"[bold green]Modelo:[/] {MODEL}\n[bold green]Banco:[/] {DB_NAME}", title="Configuração"))

# ── CÉLULA 3 — Download e limpeza do dataset ─────────────────────────────────

def clean_cinema_data(df: pd.DataFrame) -> pd.DataFrame:
    # Remove colunas fantasmas geradas por índices antigos
    df = df.drop(columns=[c for c in df.columns if "Unnamed" in c], errors="ignore")

    # Padroniza o nome das colunas
    expected_cols = [
        "ano_exibicao", "titulo", "genero", "paises_produtores",
        "nacionalidade", "distribuidora", "origem_distribuidora",
        "publico", "renda"
    ]
    if len(df.columns) == len(expected_cols):
        df.columns = expected_cols
    else:
        print(f"[yellow]Aviso: CSV tem {len(df.columns)} colunas, esperava {len(expected_cols)}. Usando nomes originais.[/]")
        # Tenta mapear pelos nomes originais conhecidos
        col_map = {}
        for col in df.columns:
            cl = col.lower()
            if "ano" in cl: col_map[col] = "ano_exibicao"
            elif "tulo" in cl or "obra" in cl and "tulo" in cl: col_map[col] = "titulo"
            elif "nero" in cl: col_map[col] = "genero"
            elif "produtor" in cl or "pa" in cl and "produtor" in cl: col_map[col] = "paises_produtores"
            elif "nacionalidade" in cl: col_map[col] = "nacionalidade"
            elif "distribuidora" in cl and "origem" not in cl: col_map[col] = "distribuidora"
            elif "origem" in cl: col_map[col] = "origem_distribuidora"
            elif "blico" in cl: col_map[col] = "publico"
            elif "renda" in cl: col_map[col] = "renda"
        df = df.rename(columns=col_map)

    # Limpeza de texto e remoção de encodings quebrados comuns (latin1 vs utf-8)
    texto_cols = ["titulo", "genero", "paises_produtores",
                  "nacionalidade", "distribuidora", "origem_distribuidora"]
    
    for col in texto_cols:
        # Garante que é string, remove espaços e normaliza caracteres
        df[col] = df[col].fillna("").astype(str).str.strip()
        
        # Corrige as deformações de caracteres acentuados mais críticas para o LLM encontrar os dados
        df[col] = df[col].str.replace("FicA§A£o", "Ficcao", case=False, regex=False)
        df[col] = df[col].str.replace("FicA§A_o", "Ficcao", case=False, regex=False)
        df[col] = df[col].str.replace("AnimaA§A£o", "Animacao", case=False, regex=False)
        df[col] = df[col].str.replace("AnimaA§A_o", "Animacao", case=False, regex=False)
        df[col] = df[col].str.replace("DocumentA¡rio", "Documentario", case=False, regex=False)
        df[col] = df[col].str.replace("ComA©dia", "Comedia", case=False, regex=False)

    # Conversão e limpeza da coluna Público
    df["publico"] = pd.to_numeric(df["publico"], errors="coerce").fillna(0).astype(int)

    # Conversão e limpeza da coluna Renda
    df["renda"] = pd.to_numeric(df["renda"], errors="coerce").fillna(0)

    # Conversão do Ano de Exibição
    df["ano_exibicao"] = pd.to_numeric(df["ano_exibicao"], errors="coerce").fillna(0).astype(int)
    
    return df


print("Baixando dataset...")
path = kagglehub.dataset_download("pedrothiago/anlise-dos-filmes-exibidos-2009-a-2019")
csv_files = [f for f in os.listdir(path) if f.endswith(".csv")]
if not csv_files:
    raise FileNotFoundError("Nenhum CSV encontrado.")

# CORREÇÃO: Carrega o arquivo bruto (CSV com vírgula, coluna de índice na posição 0)
df_raw = pd.read_csv(os.path.join(path, csv_files[0]), encoding="latin1", index_col=0)
df_clean = clean_cinema_data(df_raw)
print(f"[green]Dataset carregado:[/] {len(df_clean):,} registros")

# ── CÉLULA 4 — Persistência SQLite ───────────────────────────────────────────

# CORREÇÃO: Usando context manager para garantir fechamento da conexão
with sqlite3.connect(DB_NAME) as conn:
    df_clean.to_sql("filmes", conn, if_exists="replace", index=False)
    total = conn.execute("SELECT COUNT(*) FROM filmes").fetchone()[0]

print(f"[green]Banco criado:[/] {DB_NAME} — {total:,} registros")
print(f"Anos: {df_clean['ano_exibicao'].min()}–{df_clean['ano_exibicao'].max()}")
print(f"Títulos únicos: {df_clean['titulo'].nunique():,}")
print(f"Renda total: R$ {df_clean['renda'].sum():,.2f}")

# ── CÉLULA 5 — Ferramentas SQL ───────────────────────────────────────────────

def _run_query(query: str, params: tuple = ()) -> str:
    conn = sqlite3.connect(DB_NAME)
    try:
        result = pd.read_sql_query(query, conn, params=params)
        if result.empty:
            return "Nenhum resultado encontrado para esta consulta."
        # Limita em 20 linhas para não estourar o contexto do LLM
        if len(result) > 20:
            result = result.head(20)
        return result.to_string(index=False)
    except Exception as e:
        return f"Erro na consulta SQL: {str(e)}"
    finally:
        conn.close()


def top_filmes_por_faturamento(limite: int = 5) -> str:
    """Retorna os filmes com maior faturamento (renda)."""
    limite = max(1, min(int(limite), 10))
    return _run_query("""
        SELECT titulo, ano_exibicao, genero, nacionalidade,
               ROUND(renda,2) AS renda, publico
        FROM filmes ORDER BY renda DESC LIMIT ?
    """, (limite,))


def top_filmes_por_publico(limite: int = 5) -> str:
    """Retorna os filmes com maior público."""
    limite = max(1, min(int(limite), 10))
    return _run_query("""
        SELECT titulo, ano_exibicao, genero, nacionalidade,
               publico, ROUND(renda,2) AS renda
        FROM filmes ORDER BY publico DESC LIMIT ?
    """, (limite,))


def buscar_filmes_por_genero(genero: str, nacionalidade: str = None, limite: int = 10) -> str:
    """Busca filmes por gênero. Aceita filtro opcional de nacionalidade."""
    limite = max(1, min(int(limite), 20))
    # CORREÇÃO: Removido walrus operator redundante
    if nacionalidade:
        return _run_query("""
            SELECT titulo, ano_exibicao, genero, nacionalidade,
                   publico, ROUND(renda,2) AS renda
            FROM filmes WHERE genero LIKE ? AND nacionalidade LIKE ?
            ORDER BY renda DESC LIMIT ?
        """, (f"%{genero}%", f"%{nacionalidade}%", limite))
    return _run_query("""
        SELECT titulo, ano_exibicao, genero, nacionalidade,
               publico, ROUND(renda,2) AS renda
        FROM filmes WHERE genero LIKE ?
        ORDER BY renda DESC LIMIT ?
    """, (f"%{genero}%", limite))


def estatisticas_por_ano(ano: int = None) -> str:
    """Retorna estatísticas agregadas por ano. Se ano=None, retorna todos os anos."""
    if ano is not None:
        ano = int(ano)
        if not (2009 <= ano <= 2019):
            return f"Ano {ano} fora do intervalo disponível (2009–2019)."
        return _run_query("""
            SELECT COUNT(*) AS total_filmes,
                   SUM(publico) AS total_publico,
                   ROUND(SUM(renda),2) AS renda_total,
                   ROUND(AVG(renda),2) AS renda_media
            FROM filmes WHERE ano_exibicao = ?
        """, (ano,))
    return _run_query("""
        SELECT ano_exibicao, COUNT(*) AS total_filmes,
               SUM(publico) AS total_publico,
               ROUND(SUM(renda),2) AS renda_total
        FROM filmes GROUP BY ano_exibicao ORDER BY ano_exibicao
    """)


def buscar_por_distribuidora(distribuidora: str, limite: int = 10) -> str:
    """Busca filmes de uma distribuidora específica."""
    limite = max(1, min(int(limite), 20))
    return _run_query("""
        SELECT titulo, ano_exibicao, genero,
               publico, ROUND(renda,2) AS renda
        FROM filmes WHERE distribuidora LIKE ?
        ORDER BY renda DESC LIMIT ?
    """, (f"%{distribuidora}%", limite))


def listar_generos_disponiveis() -> str:
    """Lista todos os gêneros presentes no banco com contagem de filmes."""
    return _run_query("""
        SELECT genero, COUNT(*) AS quantidade_filmes
        FROM filmes GROUP BY genero ORDER BY quantidade_filmes DESC
    """)


def comparar_nacional_vs_estrangeiro(ano: int = None) -> str:
    """Compara filmes brasileiros vs estrangeiros em público e renda."""
    if ano is not None:
        return _run_query("""
            SELECT nacionalidade, COUNT(*) AS total_filmes,
                   SUM(publico) AS total_publico,
                   ROUND(SUM(renda),2) AS renda_total
            FROM filmes WHERE ano_exibicao = ?
            GROUP BY nacionalidade ORDER BY renda_total DESC
        """, (int(ano),))
    return _run_query("""
        SELECT nacionalidade, COUNT(*) AS total_filmes,
               SUM(publico) AS total_publico,
               ROUND(SUM(renda),2) AS renda_total
        FROM filmes GROUP BY nacionalidade ORDER BY renda_total DESC
    """)


TOOLS_REGISTRY = {
    "top_filmes_por_faturamento":    top_filmes_por_faturamento,
    "top_filmes_por_publico":        top_filmes_por_publico,
    "buscar_filmes_por_genero":      buscar_filmes_por_genero,
    "estatisticas_por_ano":          estatisticas_por_ano,
    "buscar_por_distribuidora":      buscar_por_distribuidora,
    "listar_generos_disponiveis":    listar_generos_disponiveis,
    "comparar_nacional_vs_estrangeiro": comparar_nacional_vs_estrangeiro,
}

TOOLS = list(TOOLS_REGISTRY.values())
print("[green]Ferramentas registradas:[/]", list(TOOLS_REGISTRY.keys()))

# ── CÉLULA 6 — Loop agêntico Ultra Protegido (Planning, Tool Use e Fallbacks) ──

# SYSTEM_PROMPT blindado contra geração de tags estruturadas falsas
SYSTEM_PROMPT = """Você é um analista de dados especializado em cinema brasileiro.

Sempre que receber uma pergunta, siga estes passos estritos de Raciocínio (Planning):
1. PLANEJAMENTO: Escreva em texto puro e direto qual ferramenta você vai usar e por quê.
2. AÇÃO: Invoque a ferramenta necessária nativamente através do sistema. NÃO crie tags como <Action>, <Planning>, <p> ou blocos de código JSON no texto simulando a chamada.
3. RESPOSTA FINAL: Aguarde o retorno do sistema. Baseie sua resposta estritamente nos dados numéricos reais entregues pela ferramenta.

Nunca invente filmes, números, faturamentos ou gêneros. Se a ferramenta retornar 'Nenhum resultado encontrado' ou dados vazios, diga apenas que não encontrou registros."""


def run_agent(pergunta: str, historico: list = None, max_iterations: int = 5) -> tuple[str, list]:
    """
    Executa o loop agêntico com interceptador avançado de tags/JSON em texto puro
    e validação dinâmica de argumentos para evitar falhas de execução com o Granite.
    """
    if historico is None:
        historico = []

    print(Panel(f"[bold]{pergunta}[/]", title="[cyan]Pergunta"))
    historico.append({"role": "user", "content": pergunta})

    # Definição das ferramentas mapeadas para o formato Ollama
    ollama_tools = [
        {
            'type': 'function',
            'function': {
                'name': name,
                # CORREÇÃO: __doc__ (dunder) em vez de _doc_ (single underscore)
                'description': func.__doc__ or "Ferramenta de consulta ao banco de dados.",
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'limite': {'type': 'integer', 'description': 'Quantidade de linhas a retornar.'},
                        'genero': {'type': 'string', 'description': 'Gênero (ex: Ficcao, Animacao, Comedia) sem acentos.'},
                        'nacionalidade': {'type': 'string', 'description': 'Nacionalidade (Brasileira ou Estrangeira).'},
                        'ano': {'type': 'integer', 'description': 'Ano específico (2009 a 2019).'}
                    }
                }
            }
        } for name, func in TOOLS_REGISTRY.items()
    ]

    for iteracao in range(max_iterations):
        response = chat(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + historico,
            tools=ollama_tools,
        )

        msg = response.message
        tool_calls_detectadas = msg.tool_calls or []
        content_text = msg.content or ""

        # ── INTERCEPTADOR AVANÇADO: Captura tentativas do modelo de simular chamadas no texto ──
        if not tool_calls_detectadas and content_text:
            # Verifica se o modelo escreveu o nome de alguma ferramenta válida no texto ou dentro de tags
            for nome_f in TOOLS_REGISTRY.keys():
                if nome_f in content_text or f'"{nome_f}"' in content_text:
                    args_fala = {}
                    
                    # Captura números isolados que representem anos ou limites próximos à menção da função
                    limite_match = re.search(r'(?:"limite"|limite)[:\s=]+(\d+)', content_text, re.IGNORECASE)
                    ano_match = re.search(r'(?:"ano"|ano)[:\s=]+(\d{4})', content_text, re.IGNORECASE)
                    genero_match = re.search(r'(?:"genero"|genero)[:\s=]+["\'](.[^"\']+)["\']', content_text, re.IGNORECASE)
                    nacionalidade_match = re.search(r'(?:"nacionalidade"|nacionalidade)[:\s=]+["\'](.[^"\']+)["\']', content_text, re.IGNORECASE)
                    
                    if limite_match: args_fala['limite'] = int(limite_match.group(1))
                    if ano_match: args_fala['ano'] = int(ano_match.group(1))
                    if genero_match: args_fala['genero'] = genero_match.group(1)
                    if nacionalidade_match: args_fala['nacionalidade'] = nacionalidade_match.group(1)
                    
                    # CORREÇÃO: __init__ (dunder) em vez de _init_ (single underscore)
                    class MockFunction:
                        def __init__(self, n, a): self.name = n; self.arguments = a
                    class MockToolCall:
                        def __init__(self, n, a): self.function = MockFunction(n, a); self.id = n
                    
                    tool_calls_detectadas = [MockToolCall(nome_f, args_fala)]
                    break

        # ── PROCESSAMENTO DAS FERRAMENTAS ──
        if tool_calls_detectadas:
            historico.append({
                "role": "assistant", 
                "content": content_text, 
                "tool_calls": msg.tool_calls or []
            })
            
            for tool_call in tool_calls_detectadas:
                nome = tool_call.function.name
                args = dict(tool_call.function.arguments) if tool_call.function.arguments else {}
                tool_id = getattr(tool_call, "id", nome)

                # Limpeza de valores nulos, strings vazias ou nulas geradas pelo LLM
                args = {k: v for k, v in args.items() if v is not None and str(v).lower() not in ('none', 'null', '')}
                
                if 'limite' in args: args['limite'] = int(args['limite'])
                if 'ano' in args: args['ano'] = int(args['ano'])

                # CORREÇÃO CRUCIAL: Remove argumentos que a função de destino não aceita (Evita TypeError)
                if nome in TOOLS_REGISTRY:
                    sig = inspect.signature(TOOLS_REGISTRY[nome])
                    args = {k: v for k, v in args.items() if k in sig.parameters}

                print(f"[bold blue]⚙️ Executando Ferramenta:[/] {nome} | [blue]Args Válidos:[/] {args}")

                if nome in TOOLS_REGISTRY:
                    try:
                        resultado = TOOLS_REGISTRY[nome](**args)
                    except Exception as e:
                        resultado = f"Erro ao executar a função {nome}: {str(e)}"
                else:
                    resultado = f"Erro: Ferramenta '{nome}' não cadastrada."

                print(f"[dim]Resultado obtido do banco ({len(resultado)} caracteres)...[/]")

                # Registra o resultado real retornado do SQLite no histórico
                historico.append({
                    "role": "tool",
                    "content": resultado,
                    "tool_call_id": tool_id,
                })
                
            continue

        # ── RESPOSTA FINAL BASEADA EM DADOS REAIS ──
        # Limpeza completa de qualquer tag espúria criada pelo modelo (<p>, <Planning>, <Action>, etc.)
        resposta_limpa = re.sub(r'<[^>]*>', '', content_text)
        resposta_limpa = re.sub(r'(?:Planning|Action|Response_Final|assistant)[:\s]*', '', resposta_limpa, flags=re.IGNORECASE)
        resposta_limpa = resposta_limpa.strip()
        
        historico.append({"role": "assistant", "content": resposta_limpa})
        
        if resposta_limpa:
            print(Panel(resposta_limpa, title="[green]Resposta final"))
        else:
            print("[yellow]O modelo retornou um conteúdo vazio.[/]")
            resposta_limpa = "Não foi possível extrair dados estruturados. Tente reformular a pergunta."
            
        return resposta_limpa, historico

    # Resposta de contingência caso estoure o limite de voltas do agente
    print(f"[yellow]Limite de {max_iterations} iterações atingido. Consolidando...[/]")
    response = chat(model=MODEL, messages=[{"role": "system", "content": SYSTEM_PROMPT}] + historico)
    resposta = re.sub(r'<[^>]*>', '', response.message.content or "")
    print(Panel(resposta, title="[green]Resposta final (síntese forçada)"))
    historico.append({"role": "assistant", "content": resposta})
    
    return resposta, historico

# ── CÉLULA 7 — Testes ────────────────────────────────────────────────────────

def testar_ferramentas():
    """Testa as ferramentas diretamente (sem LLM) para verificar o banco."""
    print("\n[bold]── Teste direto das ferramentas SQL ──[/]\n")

    print("[cyan]Top 5 por faturamento:[/]")
    print(top_filmes_por_faturamento(5))

    print("\n[cyan]Filmes brasileiros de comédia:[/]")
    print(buscar_filmes_por_genero("comedia", "Brasileira", 5))

    print("\n[cyan]Estatísticas 2015:[/]")
    print(estatisticas_por_ano(2015))

    print("\n[cyan]Nacional vs Estrangeiro:[/]")
    print(comparar_nacional_vs_estrangeiro())

    print("\n[cyan]Gêneros disponíveis:[/]")
    print(listar_generos_disponiveis())


testar_ferramentas()


def testar_agente():
    """Suite de testes do agente completo."""
    perguntas = [
        "Quais são os 5 filmes com maior faturamento na base de dados?",
        "Quais são os filmes brasileiros de comédia mais bem-sucedidos?",
        "Como foi a evolução do mercado cinematográfico ano a ano?",
        "Qual a diferença de desempenho entre filmes brasileiros e estrangeiros?",
        "Me dê um resumo do ano de 2015: quantos filmes, público total e faturamento.",
        "Liste todos os gêneros disponíveis.",
    ]

    for pergunta in perguntas:
        resposta, _ = run_agent(pergunta)
        print()


testar_agente()

# ── CÉLULA 8 — Chat interativo com memória ───────────────────────────────────

def chat_interativo():
    """
    Chat interativo com memória de turno.
    CORREÇÃO: antes o histórico era descartado a cada pergunta.
    Agora o agente lembra o contexto da conversa.
    """
    print(Panel(
        "Bem-vindo ao Agente de Cinema!\n"
        "Pergunte sobre filmes exibidos no Brasil (2009–2019).\n"
        "Digite [bold]'sair'[/] para encerrar | [bold]'limpar'[/] para novo contexto",
        title="[bold cyan]Chat Interativo"
    ))

    historico_conversa = []

    while True:
        try:
            pergunta = input("\nVocê: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[yellow]Até logo![/]")
            break

        if not pergunta:
            continue

        if pergunta.lower() in ("sair", "exit", "quit"):
            print("[yellow]Até logo![/]")
            break

        if pergunta.lower() == "limpar":
            historico_conversa = []
            print("[green]Histórico limpo. Nova conversa iniciada.[/]")
            continue

        _, historico_conversa = run_agent(pergunta, historico=historico_conversa)


if __name__ == "__main__":
    chat_interativo()
