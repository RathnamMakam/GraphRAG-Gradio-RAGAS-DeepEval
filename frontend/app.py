import httpx
import gradio as gr

API_BASE = "http://localhost:8000"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get(path: str) -> dict:
    try:
        r = httpx.get(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def _post(path: str, payload: dict, timeout: int = 120) -> dict:
    try:
        r = httpx.post(f"{API_BASE}{path}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}


# ── Admin Tab Logic ───────────────────────────────────────────────────────────

def upload_and_index(files):
    if not files:
        return "No files selected.", refresh_graph_stats()

    logs = []
    for file in files:
        filename = file.name.split("\\")[-1].split("/")[-1]

        # Upload
        try:
            with open(file.name, "rb") as f:
                r = httpx.post(
                    f"{API_BASE}/admin/upload",
                    files={"file": (filename, f, "application/octet-stream")},
                    timeout=30,
                )
            r.raise_for_status()
            logs.append(f"✔ Uploaded: {filename}")
        except Exception as e:
            logs.append(f"✘ Upload failed for {filename}: {e}")
            continue

        # Index
        try:
            r = httpx.post(f"{API_BASE}/admin/index/{filename}", timeout=600)
            r.raise_for_status()
            summary = r.json().get("summary", {})
            logs.append(
                f"✔ Indexed: {filename} — "
                f"{summary.get('chunks', 0)} chunks, "
                f"{summary.get('graph', {}).get('error_codes', 0)} error codes"
            )
            for line in r.json().get("log", []):
                logs.append(f"   {line}")
        except Exception as e:
            logs.append(f"✘ Indexing failed for {filename}: {e}")

    return "\n".join(logs), refresh_graph_stats()


def refresh_graph_stats() -> str:
    stats = _get("/admin/graph-stats")
    if "error" in stats:
        return f"Could not load stats: {stats['error']}"
    return (
        f"Product Lines: {stats.get('product_lines', 0)}  |  "
        f"Products: {stats.get('products', 0)}  |  "
        f"Models: {stats.get('models', 0)}  |  "
        f"Error Codes: {stats.get('error_codes', 0)}  |  "
        f"Document Chunks: {stats.get('chunks', 0)}"
    )


def list_uploads() -> str:
    data = _get("/admin/uploads")
    files = data.get("files", [])
    if not files:
        return "No documents uploaded yet."
    return "\n".join(f"• {f['name']} ({f['size_kb']} KB)" for f in files)


# ── Chat Tab Logic ────────────────────────────────────────────────────────────

def load_product_lines():
    data = _get("/query/product-lines")
    return gr.Dropdown(choices=data.get("items", []), value=None)


def load_products(product_line: str):
    if not product_line:
        return gr.Dropdown(choices=[], value=None)
    data = _get(f"/query/products/{product_line}")
    return gr.Dropdown(choices=data.get("items", []), value=None)


def load_models(product: str):
    if not product:
        return gr.Dropdown(choices=[], value=None)
    data = _get(f"/query/models/{product}")
    return gr.Dropdown(choices=data.get("items", []), value=None)


def submit_query(
    product_line, product, model,
    issue_description, error_codes_text, symptoms,
    history, session_id,
):
    if not issue_description.strip():
        return history, "", session_id

    error_codes = [c.strip() for c in error_codes_text.split(",") if c.strip()]
    model_numbers = [model] if model else []

    payload = {
        "product_line": product_line or "",
        "product": product or "",
        "model_numbers": model_numbers,
        "issue_description": issue_description,
        "error_codes": error_codes,
        "symptoms": symptoms or "",
        "session_id": session_id,
    }

    result = _post("/query/chat", payload, timeout=660)

    if "error" in result:
        answer = f"Error: {result['error']}"
        citations_text = ""
    else:
        answer = result.get("answer", "No response received.")
        citations = result.get("citations", [])
        session_id = result.get("session_id", session_id)

        if citations:
            unique = {(c["source"], c["page"]) for c in citations}
            citations_text = "\n".join(f"• {src} — page {pg}" for src, pg in sorted(unique))
            answer = f"{answer}\n\n**Sources:**\n{citations_text}"

    history = history or []
    history.append({"role": "user", "content": issue_description})
    history.append({"role": "assistant", "content": answer})

    return history, "", session_id


def submit_feedback(trace_id: str, score: float):
    if not trace_id:
        return "No active query to rate."
    _post(f"/query/feedback?trace_id={trace_id}&score={score}", {})
    return "Feedback recorded. Thank you!"


# ── UI Layout ─────────────────────────────────────────────────────────────────

with gr.Blocks(title="Power Tool Support — Graph RAG", theme=gr.themes.Soft()) as demo:
    session_id_state = gr.State("")

    gr.Markdown("# Power Tool Customer Support — Graph RAG")

    with gr.Tabs():

        # ── Admin Tab ─────────────────────────────────────────────────────────
        with gr.TabItem("Admin — Knowledge Base"):
            gr.Markdown("### Upload & Index Product Documentation")

            with gr.Row():
                file_input = gr.File(
                    label="Select documents (PDF, DOCX, TXT)",
                    file_count="multiple",
                    file_types=[".pdf", ".docx", ".txt"],
                )
            with gr.Row():
                upload_btn = gr.Button("Upload & Index", variant="primary")
                refresh_btn = gr.Button("Refresh Stats")

            stats_display = gr.Textbox(
                label="Knowledge Graph Stats",
                interactive=False,
                value=refresh_graph_stats(),
            )
            log_display = gr.Textbox(
                label="Ingestion Log",
                interactive=False,
                lines=12,
            )
            uploads_display = gr.Textbox(
                label="Uploaded Documents",
                interactive=False,
                value=list_uploads(),
                lines=6,
            )

            upload_btn.click(
                fn=upload_and_index,
                inputs=[file_input],
                outputs=[log_display, stats_display],
            )
            refresh_btn.click(
                fn=lambda: (refresh_graph_stats(), list_uploads()),
                outputs=[stats_display, uploads_display],
            )

        # ── Chat Tab ──────────────────────────────────────────────────────────
        with gr.TabItem("Support Chat"):
            gr.Markdown("### Customer Issue Query")

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("**Product Selection**")
                    product_line_dd = gr.Dropdown(
                        label="Product Line", choices=[], interactive=True
                    )
                    product_dd = gr.Dropdown(
                        label="Product", choices=[], interactive=True
                    )
                    model_dd = gr.Dropdown(
                        label="Model Number", choices=[], interactive=True
                    )
                    load_lines_btn = gr.Button("Load Product Lines", size="sm")

                    gr.Markdown("**Issue Details**")
                    error_codes_input = gr.Textbox(
                        label="Error Codes (comma-separated)",
                        placeholder="E.g. E01, ERR-203",
                    )
                    symptoms_input = gr.Textbox(
                        label="Symptoms",
                        placeholder="E.g. motor stops unexpectedly, burning smell",
                        lines=3,
                    )

                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(label="Support Chat", height=480, type="messages")
                    issue_input = gr.Textbox(
                        label="Describe the issue",
                        placeholder="E.g. The drill keeps overheating after 5 minutes of use...",
                        lines=3,
                    )
                    with gr.Row():
                        submit_btn = gr.Button("Submit", variant="primary")
                        clear_btn = gr.Button("Clear Chat")

                    with gr.Row():
                        thumbs_up = gr.Button("👍 Helpful")
                        thumbs_down = gr.Button("👎 Not Helpful")
                    feedback_msg = gr.Textbox(label="Feedback", interactive=False, visible=False)

            # Cascading dropdowns
            load_lines_btn.click(fn=load_product_lines, outputs=[product_line_dd])
            product_line_dd.change(fn=load_products, inputs=[product_line_dd], outputs=[product_dd])
            product_dd.change(fn=load_models, inputs=[product_dd], outputs=[model_dd])

            # Query submission
            submit_btn.click(
                fn=submit_query,
                inputs=[
                    product_line_dd, product_dd, model_dd,
                    issue_input, error_codes_input, symptoms_input,
                    chatbot, session_id_state,
                ],
                outputs=[chatbot, issue_input, session_id_state],
            )
            issue_input.submit(
                fn=submit_query,
                inputs=[
                    product_line_dd, product_dd, model_dd,
                    issue_input, error_codes_input, symptoms_input,
                    chatbot, session_id_state,
                ],
                outputs=[chatbot, issue_input, session_id_state],
            )
            clear_btn.click(fn=lambda: ([], ""), outputs=[chatbot, issue_input])

            thumbs_up.click(
                fn=lambda sid: submit_feedback(sid, 1.0),
                inputs=[session_id_state],
                outputs=[feedback_msg],
            )
            thumbs_down.click(
                fn=lambda sid: submit_feedback(sid, 0.0),
                inputs=[session_id_state],
                outputs=[feedback_msg],
            )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
