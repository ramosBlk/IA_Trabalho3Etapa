# Trabalho 3ª Etapa — Inteligência Artificial

![Logo do Ollama](images/ollama-logo.png)

Resumo da implementação prática e da pesquisa desenvolvida para a atividade.

## O que foi feito

- Relatório teórico sobre RNNs, Transformers, atenção Query/Key/Value e etapas de treinamento de LLMs.
- Script Python para gerar respostas em streaming usando a API local do Ollama e o modelo `qwen2.5-coder:7b`.
- Parâmetros configuráveis de temperatura, Top-P, limite de tokens, prompt e arquivo de saída.
- Três execuções para comparar temperaturas `0.0`, `0.9` e `1.5`.
- Testes automatizados para as opções de geração, a gravação da resposta e a validação de parâmetros.

O script usa somente a biblioteca padrão do Python; não é necessário instalar dependências com `pip`.

## Como executar

Com o Ollama ativo e o modelo baixado:

```powershell
python ollama_stream.py --temperature 0.2 --top-p 0.9 --num-predict 300 --output resposta.txt
```

Para executar os testes:

```powershell
python -m unittest -v test_ollama_stream.py
```

## Arquivos da atividade

- [Relatório completo](Relatorio_Trabalho_3.md)
- [Script de geração](ollama_stream.py)
- [Testes automatizados](test_ollama_stream.py)
- Respostas dos experimentos: `teste_A_temp0.txt`, `teste_B_temp09.txt` e `teste_C_temp15.txt`

Imagem oficial obtida do [site do Ollama](https://ollama.com/).
