
import requests
import csv
import statistics

URL = "http://localhost:11434/api/generate"

MODELS = ["qwen3-8b-q4", "qwen3-8b-q8"]

PROMPTS = [
    "Explain how Retrieval Augmented Generation works.",
    "Write a Python function to find duplicate elements in a list.",
    "Explain concurrency versus parallelism.",
    "Explain transformer architecture and self-attention.",
    "Write a SQL query to find the second highest salary."
]

REPETITIONS = 2
results = []


def run_model(model, prompt):

    response = requests.post(
        URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": 0,
            "think": False,
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": 4096,
                "num_predict": 512,
                "num_thread": 8
            }
        },
        timeout=600
    )

    response.raise_for_status()
    return response.json()


def clean_response(response):

    if "</think>" in response:
        response = response.split("</think>", 1)[1]

    if "<think>" in response:
        response = response.split("<think>", 1)[0]

    return response.strip()


# Warm-up
for model in MODELS:
    print(f"\nWarming up: {model}")
    run_model(model, "Say hello.")


# Benchmark
total_runs = REPETITIONS * len(PROMPTS) * len(MODELS)
completed_runs = 0

for repetition in range(REPETITIONS):

    for index, prompt in enumerate(PROMPTS):

        order = (
            MODELS
            if (repetition + index) % 2 == 0
            else MODELS[::-1]
        )

        for model in order:

            completed_runs += 1

            print(
                f"\n[{completed_runs}/{total_runs}] "
                f"Iteration {repetition + 1} | "
                f"Prompt {index + 1} | {model}"
            )

            try:
                data = run_model(model, prompt)

                prompt_time = data["prompt_eval_duration"] / 1e9
                generation_time = data["eval_duration"] / 1e9

                prompt_speed = (
                    data["prompt_eval_count"] / prompt_time
                    if prompt_time else 0
                )

                generation_speed = (
                    data["eval_count"] / generation_time
                    if generation_time else 0
                )

                actual_response = clean_response(
                    data.get("response", "")
                )

                result = {
                    "model": model,
                    "execution": "Intel Iris Xe GPU",
                    "iteration": repetition + 1,
                    "prompt_number": index + 1,
                    "prompt": prompt,
                    "prompt_tokens": data.get("prompt_eval_count", 0),
                    "generated_tokens": data.get("eval_count", 0),
                    "prompt_tokens_per_sec": round(prompt_speed, 2),
                    "generation_tokens_per_sec": round(generation_speed, 2),
                    "load_seconds": round(
                        data.get("load_duration", 0) / 1e9, 3
                    ),
                    "total_seconds": round(
                        data.get("total_duration", 0) / 1e9, 3
                    ),
                    "done_reason": data.get("done_reason", "unknown"),
                    "response": actual_response
                }

                results.append(result)

                print(f"Generation speed: {generation_speed:.2f} tokens/sec")
                print(f"Prompt speed: {prompt_speed:.2f} tokens/sec")
                print(f"Generated tokens: {data.get('eval_count', 0)}")
                print(f"Completion status: {result['done_reason']}")

            except Exception as e:
                print(f"ERROR running {model}: {e}")


# Save CSV
if results:

    with open(
        "gpu_benchmark_results.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

else:
    raise RuntimeError("No benchmark results were generated.")


# Summary
print("\n========== GPU BENCHMARK RESULTS ==========")

for model in MODELS:

    rows = [r for r in results if r["model"] == model]

    if not rows:
        print(f"\n{model}: No successful runs")
        continue

    print(f"\nMODEL: {model}")
    print(f"Successful runs: {len(rows)}")

    print(
        "Average generation speed:",
        round(statistics.mean(
            r["generation_tokens_per_sec"] for r in rows
        ), 2), "tokens/sec"
    )

    print(
        "Average prompt processing:",
        round(statistics.mean(
            r["prompt_tokens_per_sec"] for r in rows
        ), 2), "tokens/sec"
    )

    print(
        "Average total time:",
        round(statistics.mean(
            r["total_seconds"] for r in rows
        ), 2), "seconds"
    )

    print(
        "Average loading time:",
        round(statistics.mean(
            r["load_seconds"] for r in rows
        ), 2), "seconds"
    )


print("\n==========================================")
print(f"Total successful runs: {len(results)}/{total_runs}")
print("Results saved to gpu_benchmark_results.csv")
