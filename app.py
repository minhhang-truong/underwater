"""HybSens Gradio demo. Run with: python app.py"""

import html
import base64
import io
import logging
import os
import tempfile
import uuid
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("GRADIO_TEMP_DIR", str(Path(tempfile.gettempdir()) / "hybsens"))

import gradio as gr
from PIL import Image

from inference import MAX_SIDE, ROOT, enhance_image, get_model, read_image

LOGGER = logging.getLogger(__name__)
RESULT_DIR = Path(os.environ["GRADIO_TEMP_DIR"]) / "results"
SAMPLES = [
    (ROOT / "assets/coral-reef.jpg", "Coral Reef"),
    (ROOT / "assets/sea-turtle.jpg", "Sea Turtle"),
    (ROOT / "assets/ocean-reef.jpg", "Ocean Reef"),
]
SAMPLES = [(str(path), title) for path, title in SAMPLES if path.is_file()]


def status(message, state="empty", detail=""):
    icons = {"success": "✓", "error": "!", "selected": "✓", "empty": "i"}
    icon = '<span class="spinner"></span>' if state == "processing" else f'<span class="status-icon">{icons.get(state, "i")}</span>'
    return (
        f'<div class="status {state}" role="status" aria-live="polite">'
        f'<span class="status-message">{icon}{html.escape(message)}</span>'
        f'<small>{html.escape(detail)}</small></div>'
    )


EMPTY_STATUS = status("Upload an underwater photo or choose an example to get started.")

def image_data_uri(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def comparison_html(before, after):
    """Clip full-size layers, never resize an image to the moving half-panel."""
    if before.size != after.size:
        raise ValueError("Comparison images must have matching dimensions.")
    return (
        '<div class="registered-stage" style="--split:50%">'
        f'<img class="comparison-before" src="{image_data_uri(before)}" alt="Original image" draggable="false"/>'
        f'<img class="comparison-after" src="{image_data_uri(after)}" alt="Enhanced image" draggable="false"/>'
        '<span class="comparison-label before-label">Original</span>'
        '<span class="comparison-label after-label">Enhanced</span>'
        '<div class="comparison-divider" aria-hidden="true"><span>‹ ›</span></div>'
        '<input class="comparison-range" type="range" min="0" max="100" value="50" step="0.1" aria-label="Before and after comparison"/>'
        '</div>'
    )


def sample_card(path, title, description):
    """Small embedded thumbnails keep example cards independent of file URLs."""
    with Image.open(path) as image:
        image.thumbnail((520, 320))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return (
        f'<button class="sample-card" type="button" aria-label="Try {html.escape(title)}">'
        f'<div class="sample-photo"><img src="data:image/jpeg;base64,{encoded}" alt="{html.escape(title)}"/>'
        '<span class="sample-use">Try this image</span></div>'
        f'<div class="sample-caption"><strong>{html.escape(title)}</strong>'
        f'<span>{html.escape(description)}</span></div></button>'
    )


def reset_result(path=None, size=MAX_SIDE):
    """Discard an old result whenever the input image or processing size changes."""
    if not path:
        return None, "", gr.update(value=None, interactive=False), EMPTY_STATUS, None, gr.update(interactive=False)
    try:
        image = read_image(path)
        image.thumbnail((int(size), int(size)), Image.Resampling.LANCZOS)
        return None, "", gr.update(value=None, interactive=False), status("Image selected. Ready to enhance.", "selected"), image, gr.update(interactive=True)
    except ValueError as error:
        return None, "", gr.update(value=None, interactive=False), status(str(error), "error"), None, gr.update(interactive=False)


def run_enhancement(path, size):
    """Stream the busy state before running a real checkpoint on the CPU."""
    # Outputs: enhanced preview, comparison, download, status, original preview,
    # run button, upload button, clear button. The source file stays unchanged.
    if not path:
        yield None, "", gr.update(value=None, interactive=False), status("Please upload an image first.", "error"), None, gr.update(interactive=False), gr.update(interactive=True), gr.update(interactive=True)
        return
    yield None, "", gr.update(value=None, interactive=False), status("Enhancing image…", "processing", "Please wait"), gr.skip(), gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=False)
    try:
        before, after, info = enhance_image(path, int(size))
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        destination = RESULT_DIR / f"hybsens-{uuid.uuid4().hex}.png"
        after.save(destination, format="PNG")
        yield after, comparison_html(before, after), gr.update(value=str(destination), interactive=True), status("Enhancement complete. Your image is ready to download.", "success", f"Processing time: {info['seconds']:.2f}s"), before, gr.update(interactive=True), gr.update(interactive=True), gr.update(interactive=True)
    except Exception as error:
        LOGGER.exception("Image enhancement failed")
        message = str(error) if isinstance(error, ValueError) else "Unable to enhance this image. Please try another image or select 256 px."
        yield None, "", gr.update(value=None, interactive=False), status(message, "error"), gr.skip(), gr.update(interactive=True), gr.update(interactive=True), gr.update(interactive=True)


def build_demo():
    with gr.Blocks(title="HybSens | Underwater Image Enhancement", delete_cache=(600, 3600)) as demo:
        gr.HTML('''<header class="hero-inner">
          <div class="brand"><div class="brand-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M12 3s-6 7-6 11a6 6 0 0 0 12 0c0-4-6-11-6-11Z"/><path d="M9 14c0 2 1 3 3 3"/></svg>
          </div><h1>Underwater Image Enhancement</h1></div>
        </header>''', elem_id="hero", apply_default_css=False)

        with gr.Group(elem_id="workspace"):
            with gr.Row(elem_id="toolbar"):
                gr.HTML('<div class="workspace-title">Comparison view<span>See the difference, in every detail.</span></div>', elem_id="toolbar-title", apply_default_css=False, scale=1)
                size = gr.Dropdown([("256 px · Fast", 256), ("512 px · Detailed", 512)], value=MAX_SIDE, label="Processing size", show_label=False, container=False, elem_id="size-control", min_width=160, scale=0)
                view = gr.Radio(["Side by Side", "Comparison Slider"], value="Side by Side", label="Comparison mode", show_label=False, container=False, elem_id="view-control", min_width=290, scale=0)
            source = gr.File(type="filepath", visible=False, file_types=[".jpg", ".jpeg", ".png"], label="Source image")
            with gr.Row(equal_height=True, elem_id="image-panels") as side_by_side:
                with gr.Column(min_width=260, elem_classes="image-card"):
                    gr.HTML('<div class="panel-heading"><span><svg viewBox="0 0 24 24"><rect x="4" y="3" width="16" height="18" rx="3"/><circle cx="9" cy="9" r="1.5"/><path d="m5 17 5-5 4 4 3-3 3 3"/></svg>Original image</span><small>INPUT</small></div>', apply_default_css=False)
                    original = gr.Image(type="pil", format="png", label="Original Image", show_label=False, height=350, interactive=False, buttons=["fullscreen"], placeholder="Upload a photo or choose an example", elem_id="original-image")
                with gr.Column(min_width=260, elem_classes="image-card"):
                    gr.HTML('<div class="panel-heading"><span><svg viewBox="0 0 24 24"><path d="m4 20 12-12M14 3v4m-2-2h4M20 11v4m-2-2h4M7 3v4M5 5h4M4 16l4 4"/></svg>Enhanced image</span><small class="output-tag">HYBSENS</small></div>', apply_default_css=False)
                    output = gr.Image(type="pil", format="png", label="Enhanced Image", show_label=False, height=350, interactive=False, buttons=["fullscreen"], placeholder="A clearer view is one click away", elem_id="enhanced-image")
            comparison = gr.HTML("", visible=False, elem_id="comparison-slider", apply_default_css=False,
                js_on_load="""element.addEventListener('input', (event) => {
                    if (event.target.matches('.comparison-range')) {
                        event.target.closest('.registered-stage').style.setProperty('--split', event.target.value + '%');
                    }
                });""")
            with gr.Row(elem_id="actions"):
                upload = gr.UploadButton("Upload Image", type="filepath", file_types=[".jpg", ".jpeg", ".png"], scale=0, min_width=135, elem_id="upload-button")
                enhance = gr.Button("Enhance Image", variant="primary", interactive=False, scale=0, min_width=170, elem_id="enhance-button")
                clear = gr.Button("Clear", scale=0, elem_id="clear-button")
                gr.HTML("", scale=1, elem_id="action-spacer")
                download = gr.DownloadButton("Download Result", interactive=False, scale=0, min_width=165, elem_id="download-button")
            feedback = gr.HTML(EMPTY_STATUS, elem_id="feedback", apply_default_css=False)

        with gr.Group(elem_id="examples-section"):
            gr.HTML('<div class="section-heading"><div><h2>Start with a little inspiration</h2><p>Choose a sample photo, then make the ocean a little clearer.</p></div><span>EXAMPLE IMAGES</span></div>', elem_id="examples-heading", apply_default_css=False)
            sample_buttons = []
            descriptions = ["Explore the textures beneath the surface", "A closer look at life in the blue", "Discover the colors of the reef"]
            with gr.Row(elem_id="example-cards"):
                for index, (path, title) in enumerate(SAMPLES):
                    card = gr.HTML(sample_card(path, title, descriptions[index]), elem_classes="sample-component", apply_default_css=False, min_width=200, scale=1)
                    sample_buttons.append((card, path))

        reset_outputs = [output, comparison, download, feedback, original, enhance]
        upload.upload(lambda path: path, upload, source, queue=False, api_name=False)
        source.change(reset_result, [source, size], reset_outputs, queue=False, api_name=False)
        size.change(reset_result, [source, size], reset_outputs, queue=False, api_name=False)
        enhance.click(run_enhancement, [source, size], [*reset_outputs, upload, clear], concurrency_limit=1, concurrency_id="cpu-inference", api_name="enhance", show_progress="minimal")

        def clear_all():
            return None, *reset_result()

        clear.click(clear_all, outputs=[source, *reset_outputs], queue=False, api_name=False)

        for card, path in sample_buttons:
            card.click(lambda selected=path: (selected, gr.update(value="Side by Side")), outputs=[source, view], queue=False, api_name=False)
        view.change(lambda value: (gr.update(visible=value == "Side by Side"), gr.update(visible=value == "Comparison Slider")), view, [side_by_side, comparison], queue=False, api_name=False)
    return demo.queue(max_size=12, default_concurrency_limit=1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    get_model()
    build_demo().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=False,
        theme=gr.themes.Soft(primary_hue="sky", neutral_hue="slate", font=["Inter", "Segoe UI", "Arial", "sans-serif"]).set(
            body_background_fill="#f5f7fa", body_background_fill_dark="#f5f7fa",
            body_text_color="#183449", body_text_color_dark="#183449",
            block_background_fill="#ffffff", block_background_fill_dark="#ffffff",
            block_border_color="#e2e8ee", block_border_color_dark="#e2e8ee",
            input_background_fill="#ffffff", input_background_fill_dark="#ffffff",
            input_border_color="#dbe3ea", input_border_color_dark="#dbe3ea",
            button_primary_background_fill="#096488", button_primary_background_fill_dark="#096488",
            button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
        ),
        css=(ROOT / "styles.css").read_text(encoding="utf-8"),
        max_file_size="20mb",
        ssr_mode=False,
        footer_links=[],
        blocked_paths=[str(ROOT / "checkpoints"), str(ROOT / ".venv")],
    )
