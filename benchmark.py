import requests
import time
import json
import sys

# Contrato ficticio para la prueba
PROMPT_LEGAL = """Resume las cláusulas de rescisión del siguiente contrato y enlista 3 riesgos laborales principales.

CONTRATO INDIVIDUAL DE TRABAJO
Primera. El trabajador prestará servicios como analista por tiempo indefinido.
Segunda. La jornada será de 48 horas semanales; las horas adicionales se consideran incluidas en el salario.
Tercera. El empleador podrá rescindir el contrato en cualquier momento, sin expresión de causa, con un aviso de 3 días.
Cuarta. El trabajador que renuncie deberá avisar con 60 días de anticipación o pagar una penalidad de dos sueldos.
Quinta. Al término de la relación, el trabajador no podrá laborar en el sector durante 24 meses, sin compensación.
"""


def run_benchmark(model_name="llama3.1", prompt=PROMPT_LEGAL, use_cpu=False):
    url = "http://localhost:11434/api/generate"
    data = {
        "model": model_name,
        "prompt": prompt,
        "stream": True,
        "options": {"num_ctx": 8192}
    }
    if use_cpu:
        data["options"]["num_gpu"] = 0  # 0 capas en GPU

    # Precarga el modelo para no medir el tiempo de carga
    warmup = {**data, "prompt": "Hola", "stream": False,
              "options": {**data["options"], "num_predict": 1}}
    try:
        requests.post(url, json=warmup, timeout=600).raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"Error al precargar el modelo: {e}")
        return

    print(f"Iniciando benchmark para el modelo: {model_name} ({'CPU' if use_cpu else 'GPU'})...")
    start_time = time.time()

    try:
        response = requests.post(url, json=data, stream=True)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"Error al conectar con Ollama: {e}")
        return

    first_token_time = None
    tps = 0.0

    for line in response.iter_lines():
        if line:
            body = json.loads(line.decode("utf-8"))

            if first_token_time is None:
                first_token_time = time.time()

            if body.get("done"):
                eval_count = body.get("eval_count", 0)
                eval_duration_ns = body.get("eval_duration", 1)
                tps = eval_count / (eval_duration_ns / 1e9)
                break

    ttft = first_token_time - start_time if first_token_time is not None else 0.0

    print("_" * 30)
    print("Resultados del Benchmark:")
    print(f"TTFT (Time To First Token): {ttft:.4f} segundos")
    print(f"TPS (Tokens Per Second): {tps:.2f} tokens/segundo")
    print("_" * 30)


if __name__ == "__main__":
    run_benchmark(use_cpu="cpu" in sys.argv[1:])