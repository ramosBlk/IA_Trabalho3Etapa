import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ollama_stream


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return None

    def __iter__(self):
        return iter(
            [
                json.dumps({"response": "Olá", "done": False}).encode("utf-8"),
                json.dumps({"response": " mundo", "done": True}).encode("utf-8"),
            ]
        )


class OllamaStreamTests(unittest.TestCase):
    def test_payload_include_dynamic_sampling_options(self):
        with patch("ollama_stream.urlopen", return_value=FakeResponse()) as urlopen_mock:
            resposta, payload = ollama_stream.gerar(
                prompt="Teste",
                model="modelo-teste",
                temperature=1.5,
                top_p=0.75,
                num_predict=42,
            )

        request = urlopen_mock.call_args.args[0]
        request_payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(resposta, "Olá mundo")
        self.assertEqual(payload["stream"], True)
        self.assertEqual(payload["options"]["temperature"], 1.5)
        self.assertEqual(payload["options"]["top_p"], 0.75)
        self.assertEqual(payload["options"]["num_predict"], 42)
        self.assertEqual(request_payload, payload)

    def test_save_response_creates_output_file(self):
        with tempfile.TemporaryDirectory() as diretorio:
            caminho = Path(diretorio) / "saida" / "resposta.txt"
            ollama_stream.salvar_resposta("conteúdo de teste", caminho)

            self.assertTrue(caminho.exists())
            self.assertEqual(caminho.read_text(encoding="utf-8"), "conteúdo de teste")

    def test_invalid_sampling_options_are_rejected(self):
        with self.assertRaises(ValueError):
            ollama_stream.validar_opcoes(temperature=3.0, top_p=0.9, num_predict=100)

        with self.assertRaises(ValueError):
            ollama_stream.validar_opcoes(temperature=0.5, top_p=0.0, num_predict=100)

        with self.assertRaises(ValueError):
            ollama_stream.validar_opcoes(temperature=0.5, top_p=0.9, num_predict=0)


if __name__ == "__main__":
    unittest.main()
