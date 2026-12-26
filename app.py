"""Gradio app for the duplicate question detector."""
import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = "model"
HIGH = 0.95  # example value for "duplicate", not tuned
LOW = 0.25   # best F1 threshold on the validation set

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()


def predict_prob(q1, q2):
    """Average the score of (q1, q2) and (q2, q1)."""
    x = tokenizer([q1, q2], [q2, q1], return_tensors="pt",
                  padding=True, truncation=True, max_length=128)
    with torch.no_grad():
        probs = model(**x).logits.softmax(dim=1)[:, 1]
    return probs.mean().item()


def decide(prob, high=HIGH, low=LOW):
    if prob > high:
        return "Duplicate", "These questions ask the same thing.", "#15803d"
    if prob > low:
        return "Possibly duplicate", "Read both once before merging them.", "#b45309"
    return "Different", "These look like separate questions.", "#b91c1c"


def card(title, note, color, prob=None):
    meter = ""
    if prob is not None:
        meter = f"""
        <div class="score">{prob:.1%} match probability</div>
        <div class="meter">
          <div class="fill" style="width:{prob * 100:.1f}%;background:{color}"></div>
          <i style="left:{LOW:.0%}"></i><i style="left:{HIGH:.0%}"></i>
        </div>"""
    return f"""<div class="card" style="border-left-color:{color}">
        <h2>{title}</h2><p>{note}</p>{meter}</div>"""


EMPTY = card("No result yet", "Enter two questions, then select Compare questions.", "#94a3b8")


def check(q1, q2):
    if not q1.strip() or not q2.strip():
        return card("Two questions needed", "Fill in both boxes and compare again.", "#94a3b8")
    p = predict_prob(q1.strip(), q2.strip())
    return card(*decide(p), prob=p)


CSS = """
.gradio-container {max-width: 880px !important; margin: auto !important;}
#head h1 {font-size: 2rem; margin-bottom: .25rem;}
.card {border: 1px solid var(--border-color-primary); border-left: 6px solid;
       border-radius: 8px; padding: 20px 24px; background: var(--block-background-fill);}
.card h2 {margin: 0 0 4px; font-size: 1.5rem;}
.card p {margin: 0;}
.score {margin: 16px 0 6px; font-variant-numeric: tabular-nums;}
.meter {position: relative; height: 10px; border-radius: 5px;
        background: var(--border-color-primary);}
.fill {height: 100%; border-radius: 5px;}
.meter i {position: absolute; top: -4px; width: 2px; height: 18px;
          background: var(--body-text-color);}
"""

THEME = gr.themes.Base(primary_hue="blue", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Source Sans 3"), "sans-serif"])

with gr.Blocks(title="Duplicate Question Detector") as demo:
    gr.Markdown("# Duplicate Question Detector\n"
                "Check whether two English questions ask the same thing.", elem_id="head")
    with gr.Row():
        q1 = gr.Textbox(label="First question", lines=3, placeholder="How do I learn Python?")
        q2 = gr.Textbox(label="Second question", lines=3, placeholder="What is the best way to learn Python?")
    with gr.Row():
        clear = gr.Button("Clear")
        run = gr.Button("Compare questions", variant="primary")
    result = gr.HTML(EMPTY)
    gr.Examples(
        [["How can I lose weight quickly?", "What is the fastest way to reduce weight?"],
         ["How do I learn Python?", "How do I learn Java?"]],
        [q1, q2], label="Try an example")
    with gr.Accordion("About this model", open=False):
        gr.Markdown("DistilBERT fine-tuned on Quora question pairs. Test F1 is 0.80. "
                    "It can be wrong, for example with abbreviations such as “ML”.")

    run.click(check, [q1, q2], result)
    clear.click(lambda: ("", "", EMPTY), None, [q1, q2, result])

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)
