from __future__ import annotations

import re
import streamlit as st

from core.ollama_client import OllamaClient, OllamaConnectionError, OllamaModelError
from core.prompts import build_system_prompt

APP_NAME = "LinguaMate AI"
CREATOR = "abolfazl rostami"
DEFAULT_MODEL = "qwen2.5-coder:7b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"

st.set_page_config(page_title=APP_NAME, page_icon="💬", layout="centered", initial_sidebar_state="collapsed")

CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Vazirmatn:wght@400;500;600;700&display=swap');
:root { --text:#f3f4f6; --muted:#969bad; --line:rgba(255,255,255,.09); }
html, body, [class*="css"] { font-family:'DM Sans','Vazirmatn',sans-serif; }
.stApp { background:radial-gradient(ellipse at 50% 0%,rgba(113,96,207,.16),transparent 43%),#0b0d12; color:var(--text); }
header,#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"] { display:none !important; visibility:hidden !important; }
.block-container { max-width:820px; padding-top:5rem; padding-bottom:7rem; }
.brand { text-align:center; margin:0 auto 2.8rem; position:relative; z-index:2; }
.brand h1 { font-family:'DM Sans',sans-serif; font-size:clamp(2.2rem,5vw,3.2rem); font-weight:700; letter-spacing:-1.8px; color:#f8fafc; margin:0; line-height:1.15; }
.byline { direction:ltr; unicode-bidi:isolate; color:#b6b2d8; font-size:.96rem; margin-top:.75rem; }
.bubble-field { position:fixed; inset:0; overflow:hidden; pointer-events:none; z-index:0; }
.bubble { position:absolute; display:flex; align-items:center; justify-content:center; border:1px solid rgba(190,180,255,.18); background:linear-gradient(145deg,rgba(142,126,255,.12),rgba(90,105,150,.04)); color:rgba(215,210,255,.32); border-radius:22px; box-shadow:0 10px 40px rgba(0,0,0,.12); backdrop-filter:blur(5px); font-size:1.15rem; animation:drift 12s ease-in-out infinite alternate; }
.b1 { width:58px;height:42px;left:8%;top:20%;animation-delay:-2s; } .b2 { width:42px;height:42px;right:12%;top:28%;border-radius:50%;animation-delay:-6s; } .b3 { width:70px;height:48px;left:15%;bottom:20%;animation-delay:-8s; } .b4 { width:48px;height:38px;right:8%;bottom:18%;animation-delay:-4s; } .b5 { width:36px;height:36px;left:48%;top:12%;border-radius:50%;animation-delay:-10s; }
@keyframes drift { from {transform:translate3d(0,-8px,0) rotate(-5deg);} to {transform:translate3d(0,18px,0) rotate(7deg);} }
[data-testid="stChatMessage"] { position:relative;z-index:1;background:rgba(24,27,36,.9);border:1px solid var(--line);border-radius:18px;padding:14px 17px;margin-bottom:13px;backdrop-filter:blur(12px); }
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) { background:rgba(38,39,54,.9); }
[data-testid="stChatInput"] { max-width:820px;margin-left:auto;margin-right:auto;background:rgba(25,27,36,.97)!important;border:1px solid rgba(177,165,255,.28)!important;border-radius:18px!important;box-shadow:0 12px 45px rgba(0,0,0,.32);backdrop-filter:blur(18px); }
[data-testid="stChatInput"] textarea { direction:auto!important;unicode-bidi:plaintext!important;text-align:start!important;color:#f3f4f6!important; }
[data-testid="stChatInput"] button { background:#8d7cf6!important;border-radius:12px!important; }
div[class*="st-key-lm-ltr"] [data-testid="stMarkdownContainer"] { direction:ltr!important;text-align:left!important;unicode-bidi:isolate; }
div[class*="st-key-lm-ltr"] p { direction:ltr!important;text-align:left!important;unicode-bidi:plaintext; }
div[class*="st-key-lm-rtl"] [data-testid="stMarkdownContainer"] { direction:rtl!important;text-align:right!important;unicode-bidi:isolate;font-family:'Vazirmatn',sans-serif; }
div[class*="st-key-lm-rtl"] p { direction:rtl!important;text-align:right!important;unicode-bidi:plaintext; }
div[class*="st-key-lm-auto"] [data-testid="stMarkdownContainer"] { direction:auto;text-align:start;unicode-bidi:plaintext; }
@media(max-width:640px){.block-container{padding-top:3.5rem;padding-left:1rem;padding-right:1rem}.b1{left:2%;top:15%}.b2{right:3%;top:24%}.b3{left:4%;bottom:15%}.b4{right:3%;bottom:12%}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('''<div class="bubble-field" aria-hidden="true"><div class="bubble b1">•••</div><div class="bubble b2">✦</div><div class="bubble b3">••</div><div class="bubble b4">✧</div><div class="bubble b5">·</div></div>''', unsafe_allow_html=True)

TAG_PATTERN = re.compile(r"<(ENGLISH|CORRECTION|PERSIAN|QUESTION|EXAMPLE)>(.*?)</\1>", re.I | re.S)
PERSIAN_PATTERN = re.compile(r"[\u0600-\u06FF]")


def init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("model", DEFAULT_MODEL)
    st.session_state.setdefault("ollama_url", DEFAULT_OLLAMA_URL)


def get_client() -> OllamaClient:
    return OllamaClient(st.session_state.ollama_url)


def parse_blocks(content: str) -> list[tuple[str, str]]:
    blocks, cursor = [], 0
    for match in TAG_PATTERN.finditer(content):
        outside = content[cursor:match.start()].strip()
        if outside:
            blocks.append(("AUTO", outside))
        body = match.group(2).strip()
        if body:
            blocks.append((match.group(1).upper(), body))
        cursor = match.end()
    tail = content[cursor:].strip()
    if tail:
        blocks.append(("AUTO", tail))
    if not blocks and content.strip():
        blocks.append(("AUTO", content.strip()))
    return blocks


def render_text(text: str, direction: str, key: str) -> None:
    with st.container(key=key):
        st.markdown(text)


def display_message(message: dict[str, str], index: int) -> None:
    content = message.get("content", "")
    if message.get("role") == "user":
        direction = "rtl" if PERSIAN_PATTERN.search(content) else "ltr"
        with st.chat_message("user"):
            render_text(content, direction, f"lm-{direction}-user-{index}")
        return
    with st.chat_message("assistant"):
        for part, (tag, body) in enumerate(parse_blocks(content)):
            direction = "ltr" if tag in {"ENGLISH", "CORRECTION", "QUESTION", "EXAMPLE"} else ("rtl" if tag == "PERSIAN" or PERSIAN_PATTERN.search(body) else "ltr")
            render_text(body, direction, f"lm-{direction}-assistant-{index}-{part}")


def send_message(prompt: str) -> None:
    prompt = prompt.strip()
    if not prompt:
        return
    st.session_state.messages.append({"role": "user", "content": prompt})
    messages = [{"role": "system", "content": build_system_prompt(level="Adaptive (A1–C2)")}, *st.session_state.messages[-16:]]
    try:
        response = "".join(get_client().chat_stream(model=st.session_state.model.strip(), messages=messages, temperature=0.25, num_predict=460)).strip()
        if not response:
            response = "<ENGLISH>I couldn't prepare a response. Please try again.</ENGLISH>"
    except OllamaModelError:
        response = f"<PERSIAN>مدل انتخاب‌شده در Ollama پیدا نشد. نام مدل را بررسی کن.</PERSIAN><ENGLISH>Run: ollama pull {st.session_state.model.strip()}</ENGLISH>"
    except OllamaConnectionError:
        response = "<PERSIAN>ارتباط با Ollama برقرار نشد. مطمئن شو Ollama اجراست.</PERSIAN>"
    except Exception:
        response = "<PERSIAN>هنگام دریافت پاسخ خطایی رخ داد. دوباره تلاش کن.</PERSIAN>"
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()


def main() -> None:
    init_state()
    # Keep the welcome branding only on the empty chat screen. Once the learner
    # sends the first message, the chat takes the full visual focus.
    if not st.session_state.messages:
        st.markdown(f'''<div class="brand"><h1>{APP_NAME}</h1><div class="byline">create by {CREATOR}</div></div>''', unsafe_allow_html=True)
    for index, message in enumerate(st.session_state.messages):
        display_message(message, index)
    prompt = st.chat_input("Message LinguaMate…", max_chars=3000)
    if prompt:
        send_message(prompt)


if __name__ == "__main__":
    main()
