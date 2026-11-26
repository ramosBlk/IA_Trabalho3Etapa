import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OLLAMA_URL = "http://localhost:11434/api/generate"


def validar_opcoes(temperature: float, top_p: float, num_predict: int) -> None:
    if not 0.0 <= temperature <= 2.0:
        raise ValueError("temperature deve estar entre 0.0 e 2.0")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p deve estar entre 0.0 e 1.0")
    if num_predict <= 0:
        raise ValueError("num_predict deve ser maior que zero")


def iterar_resposta(response: Iterable[bytes]) -> Iterator[str]:
    for linha in response:
        if not linha:
            continue

        dado = json.loads(linha.decode("utf-8"))
        if "error" in dado:
            raise RuntimeError(dado["error"])

        yield dado.get("response", "")


def gerar(
    prompt: str,
    model: str,
    temperature: float,
    top_p: float,
    num_predict: int,
) -> tuple[str, dict]:
    validar_opcoes(temperature, top_p, num_predict)

    payload = {
        "model": model,
        "prompt": prompt,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": num_predict,
        },
        "stream": True,
    }

    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    partes = []
    with urlopen(request, timeout=600) as response:
        for texto in iterar_resposta(response):
            partes.append(texto)
            print(texto, end="", flush=True)

    resposta = "".join(partes)
    return resposta, payload


def salvar_resposta(resposta: str, caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(resposta, encoding="utf-8")


def criar_argumentos() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gera texto com streaming pelo Ollama local."
    )
    parser.add_argument(
        "--model",
        default="qwen2.5-coder:7b",
        help="Modelo instalado no Ollama",
    )
    parser.add_argument(
        "--prompt",
        default="Escreva um algoritmo de ordenação Bubble Sort em C bem documentado.",
        help="Prompt enviado ao modelo",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--num-predict", type=int, default=300)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("resposta.txt"),
        help="Arquivo .txt onde a resposta sera salva",
    )
    return parser


def main() -> int:
    argumentos = criar_argumentos().parse_args()

    try:
        print(
            "\nIniciando geração:"
            f" modelo={argumentos.model}, temperatura={argumentos.temperature},"
            f" top_p={argumentos.top_p}, num_predict={argumentos.num_predict}\n"
        )
        resposta, _ = gerar(
            prompt=argumentos.prompt,
            model=argumentos.model,
            temperature=argumentos.temperature,
            top_p=argumentos.top_p,
            num_predict=argumentos.num_predict,
        )
        salvar_resposta(resposta, argumentos.output)
        print(f"\n\nResposta salva em: {argumentos.output.resolve()}")
        return 0

    except ValueError as erro:
        print(f"Erro de configuração: {erro}", file=sys.stderr)
    except HTTPError as erro:
        print(f"Erro HTTP do Ollama: {erro.code} {erro.reason}", file=sys.stderr)
    except URLError as erro:
        print(
            f"Erro: não foi possível conectar ao Ollama ({erro}). "
            "Execute 'ollama serve' em outro terminal.",
            file=sys.stderr,
        )
    except (RuntimeError, json.JSONDecodeError) as erro:
        print(f"Erro na resposta do Ollama: {erro}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
