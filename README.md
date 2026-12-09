# Qwen3-8B Quantization Benchmark

A practical benchmark comparing **Qwen3-8B Q4_K_M and Q8_0 quantization** using [Ollama](https://ollama.com/) on CPU and Intel Iris Xe integrated GPU.

The goal is to understand how model quantization affects inference speed, memory consumption, and response quality on consumer-grade hardware without a dedicated NVIDIA GPU.

## Overview

Large Language Models can be resource-intensive to run locally. Quantization reduces model precision and memory requirements, making it possible to run larger models on laptops and personal computers.

This project benchmarks two Qwen3-8B quantization variants:

| Model | Quantization | Approx. Model Size |
|---|---|---:|
| Qwen3-8B Q4_K_M | 4-bit | 5.7 GB |
| Qwen3-8B Q8_0 | 8-bit | 9.4 GB |

The benchmark measures:

- Model loading time
- Prompt processing speed (tokens/sec)
- Text generation speed (tokens/sec)
- Total inference time
- Generated token count
- Response quality through qualitative comparison

## Hardware Configuration

The benchmark is performed on the following system:

| Component | Specification |
|---|---|
| Processor | Intel Core i5-1135G7 @ 2.40 GHz |
| CPU Cores | 4 Cores / 8 Threads |
| RAM | 20 GB |
| GPU | Intel Iris Xe Graphics |
| GPU Memory | Shared system memory |
| Operating System | Windows 64-bit |
| Inference Engine | Ollama |
| Context Length | 4096 tokens |

**Note:** Intel Iris Xe is an integrated GPU. It uses shared system memory rather than having a large dedicated VRAM pool.

## Models

Both models are based on Qwen3-8B GGUF releases.

Source: [Qwen3-8B-GGUF – Hugging Face](https://huggingface.co/Qwen/Qwen3-8B-GGUF)

- **Q4_K_M:** 4-bit mixed quantization. Lower memory requirements and generally faster inference.
- **Q8_0:** 8-bit quantization. Higher memory requirements with potentially better numerical fidelity.

## Project Structure

```text
qwen3-quantization-benchmark/
│
├── benchmark.py
├── README.md
├── requirements.txt
├── .gitignore
│
└── results/
    └── benchmark_results.csv
```

Generated CSV files are benchmark outputs and should be committed only when you intentionally want to publish the results.

## Prerequisites

Install the following:

1. Python 3.10+
2. Ollama
3. Git

Verify the installations:

```bash
python --version
ollama --version
git --version
```

## Model Setup

Download the required GGUF files from the Qwen3-8B Hugging Face repository.

Create separate Ollama models using Modelfiles.

**Q4 Modelfile**

```dockerfile
FROM ./Qwen3-8B-Q4_K_M.gguf

PARAMETER temperature 0
PARAMETER num_ctx 4096
```

**Q8 Modelfile**

```dockerfile
FROM ./Qwen3-8B-Q8_0.gguf

PARAMETER temperature 0
PARAMETER num_ctx 4096
```

Create the models:

```bash
ollama create qwen3-8b-q4 -f ./Q4/Modelfile
ollama create qwen3-8b-q8 -f ./Q8/Modelfile
```

Verify:

```bash
ollama list
```

## Benchmark Methodology

The benchmark uses five prompts covering different workloads:

| # | Category | Prompt |
|---|---|---|
| 1 | RAG | Explain how Retrieval Augmented Generation works. |
| 2 | Python | Write a Python function to find duplicate elements in a list. |
| 3 | Concurrency | Explain concurrency versus parallelism. |
| 4 | Transformers | Explain transformer architecture and self-attention. |
| 5 | SQL | Write a SQL query to find the second highest salary. |

### Benchmark Configuration

| Parameter | Value |
|---|---|
| Models | Q4_K_M and Q8_0 |
| Prompts | 5 |
| Repetitions | 2 |
| Total measured requests | 20 |
| Temperature | 0 |
| Context length | 4096 |
| Maximum output tokens | 512 |
| Thinking mode | Disabled |
| CPU threads | 8 |
| Inference API | Ollama `/api/generate` |

The benchmark uses Ollama's GPU auto-offloading for GPU runs. Actual GPU allocation should be verified using:

```bash
ollama ps
```

Look at the `PROCESSOR` column to confirm whether the model is running on GPU, CPU, or a combination of both.

**Important:** A model configured for GPU inference is not necessarily running entirely on the GPU. Record the actual processor allocation for each model.

## Running the Benchmark

Start Ollama and ensure both models are available.

Run:

```bash
python benchmark.py
```

The script sends requests to the local Ollama API:

```text
http://localhost:11434/api/generate
```

The benchmark exports results to a CSV file for further analysis.

## Performance Metrics

| Metric | Description |
|---|---|
| Load Time | Time required to load the model |
| Prompt Processing Speed | Speed at which input tokens are processed |
| Generation Speed | Speed at which output tokens are generated |
| Total Time | Overall time taken for the request |
| Generated Tokens | Number of output tokens produced |
| Completion Status | Whether generation stopped normally or reached its token limit |

### Understanding the Results

- **Higher generation speed** means faster response generation.
- **Higher prompt processing speed** means faster input processing.
- **Lower load time** means faster model initialization.
- **Lower total time** means faster overall execution.

Compare generation speed and total time separately. Model loading overhead can significantly affect total inference time, especially when models are repeatedly unloaded.

## Important Benchmark Considerations

1. Use identical prompts and inference parameters for both models.
2. Keep the context length and maximum output tokens consistent.
3. Verify actual CPU/GPU allocation rather than relying on configuration alone.
4. Distinguish cold-start measurements from steady-state inference.
5. Run multiple iterations to reduce the effect of background system activity.
6. Compare response quality as well as performance.
7. Monitor system RAM usage because Intel Iris Xe uses shared memory.

## Results

Benchmark results will be added here after execution.

| Model | Execution Device | Avg. Generation Speed | Avg. Prompt Speed | Avg. Total Time |
|---|---|---:|---:|---:|
| Q4_K_M | Intel Iris Xe / CPU | TBD | TBD | TBD |
| Q8_0 | Intel Iris Xe / CPU | TBD | TBD | TBD |

*Results are pending. Device allocation must be verified independently for each model.*

## Future Improvements

- Compare Q4_K_M, Q5_K_M, Q6_K, and Q8_0.
- Benchmark CPU versus Intel Iris Xe GPU.
- Measure RAM and shared GPU memory consumption.
- Compare output quality across quantization levels.
- Add graphical performance comparisons.
- Evaluate different context lengths.
- Test different prompt sizes and generation workloads.

## Technologies Used

- [Python](https://www.python.org/)
- [Ollama](https://ollama.com/)
- [Qwen3](https://huggingface.co/Qwen)
- [GGUF](https://github.com/ggml-org/ggml)
- [Hugging Face](https://huggingface.co/)

## License

This repository contains benchmarking scripts and documentation. Model weights are not included.

Refer to the original Qwen model repository for applicable model licensing and usage terms.

---

**Disclaimer:** Benchmark results are hardware-dependent and may vary based on Ollama version, GPU backend, memory availability, background processes, and system configuration.
