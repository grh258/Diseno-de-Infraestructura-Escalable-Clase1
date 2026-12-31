# Dictamen técnico: Hardware para asistente RAG legal local

Elaborado por: Giancarlo Tinoco

## 1. Dimensionamiento de VRAM

VRAM ≈ (Pesos + KV Cache) × 1.20, donde el 20% es el overhead.

| Modelo | Pesos | KV Cache | Overhead | Total | RTX 3060 (12 GB) | RTX 4090 (24 GB) |
| --- | --- | --- | --- | --- | --- | --- |
| 14B FP16 | 28.0 GB | 3.0 GB | 6.2 GB | **37.2 GB** | No cabe | No cabe |
| Llama 8B Q4 | 5.6 GB | 2.0 GB | 1.52 GB | **9.12 GB** | Cabe | Cabe |
| 14B Q4 (escenario adicional) | 9.8 GB | 3.0 GB | 2.56 GB | **15.36 GB** | No cabe | Cabe |

El modelo 8B Q4 entra en 12 GB. El 14B en FP16 **no entra ni en 24 GB**: para usarlo en la RTX 4090 hay que cuantizarlo (por ejemplo, a Q4).

## 2. Resultados del laboratorio

Modelo llama3.1 (8B, Q4) en Ollama, contexto de 8192 tokens. Prueba en Google Colab con GPU NVIDIA Tesla T4 (15 360 MiB de VRAM).

| Inferencia | TTFT (s) | TPS | ¿TTFT < 3 s? | ¿TPS ≥ 15? |
| --- | --- | --- | --- | --- |
| GPU | 0.24 | 33.93 | Sí | Sí |
| CPU | 40.32 | 1.41 | No | No |

## 3. Dictamen ejecutivo

**Justificación de memoria.** En un sistema RAG, cada consulta envía al modelo la pregunta más los fragmentos recuperados de los contratos. El KV Cache guarda el estado de todos esos tokens y crece con la longitud del contexto y el número de consultas simultáneas. El overhead cubre activaciones y ejecución en CUDA. Dimensionar solo por los pesos provoca errores de memoria, descarga de capas a la CPU (mucho más lenta) o recorte del contexto, con el riesgo de omitir cláusulas relevantes.

**Análisis de rendimiento.** La GPU **cumple** ambas exigencias: 33.93 tokens/s (mínimo 15) y TTFT de 0.24 s (máximo 3 s). La CPU **no cumple**: 1.41 tokens/s y TTFT de 40.32 s. La GPU generó unas 24 veces más rápido. Con contexto de 8192, `ollama ps` reportó 5.9 GB en GPU (100 % GPU) y 6.3 GB en CPU (100 % CPU), por debajo de los 9.12 GB teóricos.

**Veredicto.** Se recomienda el **servidor con GPU de 12 GB (RTX 3060)** con Ollama y llama3.1 8B Q4 para un piloto de uso individual: requiere 9.12 GB y deja 2.88 GB libres, a menor costo que la opción de 24 GB.

Se debe optar por **24 GB** si se necesita un modelo 14B, contextos mayores o varios abogados consultando a la vez. Con 8k por usuario y la regla del caso, dos consultas simultáneas requieren 11.52 GB (casi sin margen) y tres, 13.92 GB.

**Condiciones antes de comprar:** la prueba se hizo en una Tesla T4, no en una RTX 3060, por lo que se deben confirmar TPS y TTFT en la tarjeta a comprar. Se midió con un contrato corto: repetir con documentos extensos, que elevarán el TTFT. Validar además la calidad de las respuestas y reservar memoria para el modelo de embeddings si usa la GPU.

## Anexos

**Captura 1:** ejecución en GPU (resultado del script y ollama ps).

![Resultado del benchmark en GPU](images/Lab-GPU.png)

![Salida de ollama ps en GPU](images/ollama_ps-GPU.png)

**Captura 2:** ejecución en CPU (resultado del script y `ollama ps`).

![Resultado del benchmark en CPU](images/Lab-CPU.png)

![Salida de ollama ps en CPU](images/ollama_ps-CPU.png)

**Captura 3:** GPU utilizada en Google Colab (`nvidia-smi`, antes de cargar el modelo).

![Salida de nvidia-smi](images/VRAM.png)

## Referencias

- Reyes Rangel, C. M. *Capítulo 1: Fundamentos de infraestructura para LLMs* (caso práctico del curso).
- Ollama. *Hardware support (GPU)*. https://docs.ollama.com/gpu
- Ollama. *API reference*. https://docs.ollama.com/api
- Ollama. *llama3.1* (biblioteca de modelos). https://ollama.com/library/llama3.1
