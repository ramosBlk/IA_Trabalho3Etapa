# Trabalho 3ª Etapa — Inteligência Artificial

**Instituição:** Centro Universitário Presidente Antônio Carlos — UNIPAC Barbacena  
**Curso:** Ciência da Computação  
**Disciplina:** Inteligência Artificial  
**Professor:** Felipe Roncalli de Paula Carneiro  
**Data:** 12/11/2026

## Parte 1 — Pesquisa Teórica

### 1. Gargalo sequencial das redes recorrentes

Uma Rede Neural Recorrente processa uma sequência por etapas sucessivas. No instante `t`, o estado oculto depende do estado anterior `t-1` e da entrada atual:

`h_t = f(x_t, h_(t-1))`

Essa dependência cria uma cadeia temporal: a saída do passo seguinte só pode ser calculada depois que o passo anterior terminar. Embora diferentes elementos possam ser carregados em lotes, as posições da sequência não podem ser calculadas de forma totalmente independente. Essa recorrência impede o preenchimento simultâneo da maior parte das unidades de processamento da GPU.

Como GPUs são projetadas para alto paralelismo, elas precisam distribuir operações matriciais extensas entre muitos núcleos. Em uma RNN, cada passo gera uma operação curta que depende da anterior. Assim, grande parte do hardware espera resultados temporais anteriores. O problema cresce em sequências longas: além da ociosidade, surgem maior custo de latência e dificuldade de propagação de gradientes por muitas etapas. Mecanismos como LSTM e GRU reduzem parte do problema de longo prazo, mas não eliminam a recorrência nem a dependência sequencial.

### 2. Revolução dos Transformers

O artigo **“Attention Is All You Need”**, publicado em 2017, apresentou uma arquitetura baseada em mecanismos de atenção em vez de recorrência ou convolução sequencial para modelagem de sequências. A principal contribuição foi permitir que todas as posições de uma sequência fossem processadas em uma única etapa paralelizável, com relações calculadas diretamente entre pares de tokens.

O Self-Attention substituiu a propagação linear pelo estado oculto por matrizes de consultas, chaves e valores. Para cada token, o modelo pode acessar, em uma mesma operação, informações relevantes das demais posições. Isso torna a etapa mais adequada às GPUs, acelera o treinamento em grandes conjuntos de dados e facilita o aprendizado de dependências em diferentes distâncias da sequência.

O trade-off é o custo quadrático em relação ao tamanho da sequência: uma matriz de atenção considera relações entre todas as posições. Técnicas modernas incluem atenção esparsa, atenção com janela, cache de contexto e modelos com janela ou memória estendida.

### 3. Mecânica de Query, Key e Value

Cada vetor de entrada é projetado em três representações:

- **Query (Q):** representa a busca feita pelo token atual. É comparada às chaves dos demais tokens para determinar quais informações são relevantes.
- **Key (K):** representa o rótulo ou característica disponível para comparação. Informa aos demais tokens em que contexto aquele elemento pode ser útil.
- **Value (V):** contém a informação efetivamente associada ao token e que será combinada na saída.

O cálculo central é:

`Attention(Q, K, V) = softmax((QKᵀ) / √dₖ) V`

Primeiro, o produto entre consultas e chaves gera medidas de compatibilidade. Depois, a divisão por `√dₖ` estabiliza os valores antes do softmax. A distribuição resultante transforma cada compatibilidade em um peso normalizado. Por fim, esses pesos são aplicados aos vetores de valor, produzindo uma representação contextual para cada token.

### 4. Linha de montagem de um LLM

#### 4.1 Tokenização e embeddings

O texto bruto é dividido em tokens. Técnicas como Byte Pair Encoding (BPE) aprendem unidades compactas de texto a partir da frequência em um corpus. O texto pode ser representado por palavras parciais, unidades subpalavra ou outros símbolos, reduzindo o tamanho do vocabulário sem abandonar palavras pouco frequentes.

Cada token é convertido em um embedding, isto é, um vetor contínuo em alta dimensão. Camadas posteriores, especialmente os blocos Transformer, combinam esse conteúdo com informação posicional e representações contextuais. O embedding não é apenas uma tabela fixa: o modelo atualiza suas representações ao longo das camadas.

#### 4.2 Pré-treinamento

O pré-treinamento usa grande volume de textos da internet e de outros corpora. Em modelos causais, o objetivo é prever o próximo token. A otimização ajusta bilhões de parâmetros com base no erro dessa previsão.

O chamado “paradoxo do papagaio” alerta que reconhecer padrões estatísticos em dados não significa, por si só, possuir compreensão consciente ou verdade garantida. O modelo pode reproduzir linguagem coerente e também cometer erros, vieses ou inventar fatos. Nesse estágio, ele aprende gramática, conhecimento de padrões e habilidades emergentes, mas ainda não foi organizado prioritariamente como assistente seguro.

#### 4.3 Ajuste fino supervisionado (SFT)

No SFT, demonstrações curadas de perguntas e respostas são usadas para ensinar ao modelo o formato de conversa desejado. Os exemplos podem indicar como responder, explicar raciocínios, seguir instruções e utilizar estilos apropriados.

Esse processo utiliza aprendizado supervisionado: o texto ideal fornecido pelo conjunto de dados funciona como referência. Ele melhora a capacidade de seguir instruções, mas não garante necessariamente segurança ou preferência humana completa.

#### 4.4 Alinhamento por RLHF ou DPO

No RLHF, avaliadores humanos comparam respostas e ordenam suas preferências. Um modelo de recompensa aprende a representar essas preferências. Em seguida, uma política de geração é treinada por reforço para produzir respostas mais bem avaliadas, normalmente com uma restrição que evita afastamento excessivo do modelo base.

No DPO, pares de respostas preferida e não preferida são usados diretamente para ajustar o modelo, sem precisar treinar explicitamente um modelo de recompensa separado. A preferência desejada é incorporada à perda de otimização. O DPO costuma simplificar o pipeline, mas depende fortemente da qualidade e cobertura dos pares de preferência.

Ambos os métodos podem melhorar utilidade e segurança, mas não eliminam alucinações, toxicidade potencial ou resultados inesperados.

## Parte 2 — Execução Prática

### 1. Configuração do Ollama

No ambiente local, o Ollama mantém o modelo em execução por meio do serviço HTTP em `localhost:11434`. Os pesos podem ser distribuídos em formato quantizado GGUF, equilibrando uso de memória, velocidade e precisão. Como o processamento ocorre localmente, a inferência não depende de uma API corporativa e pode ser usada em rede desconectada após a instalação e o download do modelo.

Instalação e execução esperadas:

```powershell
ollama pull qwen2.5-coder:7b
ollama serve
ollama run qwen2.5-coder:7b
```

Para executar o script:

```powershell
cd "D:\Ciencias da Computação\IA_Trabalho3Etapa"
python ollama_stream.py --temperature 0.0 --top-p 0.9 --num-predict 300 --output resposta.txt
```

O script usa apenas a biblioteca padrão do Python, envia uma requisição POST ao endpoint `/api/generate`, decodifica cada linha JSON recebida em streaming e grava a resposta completa em um arquivo texto. Não é necessário instalar pacotes com `pip`.

### 2. Experimento de temperatura

Use o mesmo prompt técnico nos três cenários abaixo, alterando apenas a temperatura:

```powershell
python ollama_stream.py --temperature 0.0 --top-p 0.9 --num-predict 100 --output teste_A_temp0.txt
python ollama_stream.py --temperature 0.9 --top-p 0.9 --num-predict 100 --output teste_B_temp09.txt
python ollama_stream.py --temperature 1.5 --top-p 0.95 --num-predict 100 --output teste_C_temp15.txt
```

| Cenário | Temperatura | Top-P | Comportamento esperado |
|---|---:|---:|---|
| A | 0.0 | 0.9 | Resposta estável e direta, iniciada com instrução clara e seguida por código C organizado. |
| B | 0.9 | 0.9 | Resposta também coerente, mas com redação e estrutura ligeiramente diferentes da temperatura baixa. |
| C | 1.5 | 0.95 | Resposta mais explicativa e menos centrada no código, indicando maior diversidade na escolha dos tokens. |

Os testes foram executados localmente com o modelo `qwen2.5-coder:7b`, quantizado em GGUF Q4_K_M. As três respostas foram limitadas a 100 tokens para evitar instabilidade do hardware. Os arquivos produzidos foram `teste_A_temp0.txt`, `teste_B_temp09.txt` e `teste_C_temp15.txt`.

### 3. Interface do script

O script oferece os seguintes controles:

- `--model`: modelo Ollama utilizado.
- `--prompt`: instrução enviada ao modelo.
- `--temperature`: controla a distribuição da amostragem.
- `--top-p`: limita o conjunto de tokens pela massa acumulada de probabilidade.
- `--num-predict`: limita o número máximo de tokens previstos.
- `--output`: define o arquivo `.txt` de saída.

Se os valores forem inválidos, o programa informa o erro antes de fazer a chamada. Quando o Ollama não está ativo, o script relata que o serviço não pôde ser alcançado.

## Resultados da validação técnica

Foi criada uma suíte automatizada com testes do payload dinâmico, da gravação em arquivo e da rejeição de hiperparâmetros inválidos.

O Ollama foi instalado localmente e o modelo `qwen2.5-coder:7b` foi baixado em formato GGUF. Os cenários A, B e C foram executados pelo script e os resultados reais foram gravados nos arquivos `.txt` correspondentes. A primeira tentativa com `num_predict=300` terminou por queda da conexão com o processo do modelo; a execução com `num_predict=100` foi concluída nos três cenários.
