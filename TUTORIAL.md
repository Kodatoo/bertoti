# Tutorial: Agente de IA para Análise de Filmes (2009–2019)

Este projeto implementa um Agente de Inteligência Artificial local que analisa um dataset do cinema brasileiro (2009 a 2019) usando o Ollama e ferramentas SQL.

## 1. Pré-requisitos

Para rodar o agente na sua máquina, você precisa ter:
- **Python 3.8+** instalado.
- **Ollama** instalado (para rodar o modelo de IA localmente).

### Passo 1: Instalando o Ollama (Software)
O Ollama é o programa que roda a inteligência artificial localmente no seu computador.
1. Acesse o site oficial: [https://ollama.com/download](https://ollama.com/download)
2. Clique no botão **Download for Windows** e baixe o instalador.
3. Dê um duplo-clique no arquivo baixado (`OllamaSetup.exe`) e instale o programa normalmente.
4. Após instalar, o ícone do Ollama aparecerá na barra de tarefas (perto do relógio) indicando que ele está rodando.

### Passo 2: Baixando o Modelo de IA (Qwen 2.5)
Com o Ollama rodando, abra o seu terminal (cmd, PowerShell ou terminal do VS Code) e rode o comando abaixo para baixar o modelo rápido (qwen2.5:3b):
   ```bash
   ollama pull qwen2.5:3b
   ```

### Instalando as Bibliotecas Python
Abra o seu terminal (cmd, PowerShell ou terminal do VS Code) e instale as dependências:
```bash
pip install ollama pandas kagglehub rich
```

---

## 2. Como Rodar o Projeto

Após instalar tudo, abra o terminal na pasta onde o arquivo `unit2.py` está salvo e execute:

```bash
python unit2.py
```

### O que vai acontecer ao rodar?
1. O script vai iniciar o servidor do Ollama em segundo plano automaticamente.
2. Ele fará o download do dataset oficial direto do Kaggle.
3. Criará um banco de dados SQLite local (`filmes.db`) com os dados limpos.
4. Executará 6 perguntas de **teste automático** para você ver o agente chamando ferramentas (consultas SQL) sozinho e escrevendo as respostas. *(Isso leva cerca de 2 minutos)*.
5. Ao final, ele abrirá o **Chat Interativo**.

---

## 3. Usando o Chat Interativo

Quando aparecer a linha `Você: ` no terminal, o agente estará pronto!

Você pode digitar perguntas em linguagem natural, como por exemplo:
- *"Qual foi o filme com maior público em 2015?"*
- *"Quais são os gêneros que existem no banco?"*
- *"Compare o faturamento de filmes nacionais e estrangeiros."*

O agente vai ler a sua pergunta, decidir qual consulta SQL precisa fazer no banco, executar a consulta e te responder como se fosse um analista de dados.

**Comandos Especiais do Chat:**
- Digite `limpar` e aperte Enter para limpar a memória da conversa.
- Digite `sair` e aperte Enter para fechar o programa.
