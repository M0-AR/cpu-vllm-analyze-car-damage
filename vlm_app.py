#!/usr/bin/env python3
"""Simple Gradio app for VLM image analysis using llama.cpp servers."""

import base64
import time
import requests
import gradio as gr
from PIL import Image
import io

MODELS = {
    "SmolVLM2-500M": {"port": 8083, "description": "500M params - Fast, lightweight"},
    "MiniCPM-V 4.6": {"port": 8081, "description": "1.3B params - Balanced performance"},
    "Cosmos-Reason2-2B": {"port": 8082, "description": "2B params - Most capable, slower"},
}

DEFAULT_PROMPTS = {
    "SmolVLM2-500M": "Describe this image in detail.",
    "MiniCPM-V 4.6": "Describe this image in detail.",
    "Cosmos-Reason2-2B": "Describe this image in detail.",
}


def encode_image_to_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def analyze_with_model(image, model_name, prompt):
    if image is None:
        return "Please upload an image first.", ""

    if not prompt.strip():
        prompt = DEFAULT_PROMPTS.get(model_name, "Describe this image in detail.")

    port = MODELS[model_name]["port"]
    server_url = f"http://localhost:{port}"

    try:
        health = requests.get(f"{server_url}/health", timeout=3)
        if health.status_code != 200:
            return f"Server for {model_name} is not responding.", ""
    except requests.ConnectionError:
        return f"Cannot connect to {model_name} on port {port}.", ""
    except Exception as e:
        return f"Error: {str(e)}", ""

    image_b64 = encode_image_to_base64(image)

    payload = {
        "model": model_name.lower().replace(" ", "-"),
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "max_tokens": 512,
        "temperature": 0.1,
        "stream": False,
    }

    try:
        start_time = time.time()
        response = requests.post(f"{server_url}/v1/chat/completions", json=payload, timeout=120)
        elapsed = time.time() - start_time

        if response.status_code == 200:
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            usage = result.get("usage", {})
            stats = f"{elapsed:.1f}s | Tokens: {usage.get('completion_tokens', '?')}"
            return content, stats
        else:
            return f"Error {response.status_code}: {response.text[:200]}", ""

    except requests.Timeout:
        return f"Timed out after 120s. {model_name} may be too slow on CPU.", ""
    except Exception as e:
        return f"Error: {str(e)}", ""


with gr.Blocks(title="VLM Image Analysis") as demo:
    gr.Markdown("# VLM Image Analysis\nUpload an image and analyze with three vision-language models.")

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Upload Image", height=300)

            gr.Markdown("### Model Prompts")
            prompt_smolvlm = gr.Textbox(label="SmolVLM2-500M", value=DEFAULT_PROMPTS["SmolVLM2-500M"], lines=2)
            prompt_minicpm = gr.Textbox(label="MiniCPM-V 4.6", value=DEFAULT_PROMPTS["MiniCPM-V 4.6"], lines=2)
            prompt_cosmos = gr.Textbox(label="Cosmos-Reason2-2B", value=DEFAULT_PROMPTS["Cosmos-Reason2-2B"], lines=2)

            analyze_btn = gr.Button("Analyze with All Models", variant="primary", size="lg")

        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.Tab("SmolVLM2-500M"):
                    output_smolvlm = gr.Textbox(label="Response", lines=12, interactive=False)
                    stats_smolvlm = gr.Textbox(label="Stats", interactive=False)

                with gr.Tab("MiniCPM-V 4.6"):
                    output_minicpm = gr.Textbox(label="Response", lines=12, interactive=False)
                    stats_minicpm = gr.Textbox(label="Stats", interactive=False)

                with gr.Tab("Cosmos-Reason2-2B"):
                    output_cosmos = gr.Textbox(label="Response", lines=12, interactive=False)
                    stats_cosmos = gr.Textbox(label="Stats", interactive=False)

    def run_analysis(img, p1, p2, p3):
        results = []
        for model, prompt in [("SmolVLM2-500M", p1), ("MiniCPM-V 4.6", p2), ("Cosmos-Reason2-2B", p3)]:
            content, stats = analyze_with_model(img, model, prompt)
            results.extend([content, stats])
        return results

    analyze_btn.click(
        fn=run_analysis,
        inputs=[image_input, prompt_smolvlm, prompt_minicpm, prompt_cosmos],
        outputs=[output_smolvlm, stats_smolvlm, output_minicpm, stats_minicpm, output_cosmos, stats_cosmos],
    )


if __name__ == "__main__":
    print("Starting VLM Image Analysis app...")
    print("Servers expected on ports: 8081, 8082, 8083")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, show_error=True)
