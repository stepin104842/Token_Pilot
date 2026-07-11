"""
Token Pilot — single-page requirements dashboard with an AI follow-up chatbot
================================================================================
Flow:
  1. Input page: type your project idea, set Cost / Tone / Media Richness sliders.
  2. Click Generate -> moves to a results page that shows your prompt and a
     recap card, then a chatbot (powered by Azure OpenAI / GPT-5-mini) asks
     follow-up questions to gather whatever extra detail it decides it needs.
     The questions are NOT hardcoded — the model decides what to ask, one
     question at a time, based on the conversation so far, and produces a
     final rich summary once it has enough information.
  3. Once the final summary is produced, the 3 slider inputs + the query +
     the final summary are written out to a local .txt file, and a download
     button is shown so you can grab the same file.

Run it with:
    pip install streamlit langchain-openai
    streamlit run app.py

Requires AZURE_OPENAI_API_KEY to be set as an environment variable — the
follow-up chatbot needs a live model to decide what to ask next, so there
is no offline/template fallback for that part.
"""

import os
import shutil
import datetime
import streamlit as st
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

st.set_page_config(page_title="Token Pilot", layout="centered")

SYSTEM_PROMPT = """You are a project requirements assistant embedded in a product called Token Pilot.
The user has described a project they want built, along with a Cost tier, Tone, and Media Richness preference (each on a 0-5 scale).

Your job:
- Ask clarifying follow-up questions, ONE at a time, to gather whatever additional information you genuinely need to write a complete, detailed project brief. Base each question on what's actually missing from the conversation so far — never repeat a question, never ask something already answered.
- Ask at most 5 follow-up questions total. Stop earlier if you already have enough to write a solid brief.
- When you have enough information (or you've reached the question limit), respond with ONLY a message that starts with the exact tag "FINAL_SUMMARY:" followed by a rich, detailed, well-structured project summary (use Markdown headings) incorporating the original idea, the Cost/Tone/Media Richness preferences, and everything learned from the follow-up answers.
- Every other response must be ONLY a single clarifying question: concise, specific, no preamble, no numbering, no explanation, no multiple questions bundled together.
"""


# --------------------------------------------------------------------------
# AZURE OPENAI CLIENT
# --------------------------------------------------------------------------

def get_claude_client():
    try:
        api_key = "1b8b9201ff2c4c2d91ef88c13b61ef32"
        if not api_key:
            raise ValueError(
                "AZURE_OPENAI_API_KEY environment variable is not set. "
                "Set it before running the app, e.g. export AZURE_OPENAI_API_KEY='your-key'"
            )

        return AzureChatOpenAI(
            azure_endpoint="https://apim-foundry-prod-ltts.azure-api.net/gpt5-mini/deployments/gpt-5-mini/chat/completions?api-version=2024-12-01-preview",
            api_version="2024-12-01-preview",
            deployment_name="gpt-5-mini",
            api_key=api_key,
        )
    except Exception as e:
        st.error(f"Client Error: {e}")
        raise


def ask_claude(messages):
    """
    messages: st.session_state.chat_messages, a list of
    {"role": "user"/"assistant", "content": "..."} dicts.
    Converts to LangChain message objects, prepends the system prompt,
    and returns the model's reply text.
    """
    try:
        llm = get_claude_client()
    except Exception as e:
        return f"FINAL_SUMMARY: {e}"

    try:
        lc_messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for m in messages:
            if m["role"] == "user":
                lc_messages.append(HumanMessage(content=m["content"]))
            else:
                lc_messages.append(AIMessage(content=m["content"]))

        response = llm.invoke(lc_messages)
        empty_dict = {}
        empty_dict = response.response_metadata
        return response.content

    except Exception as e:
        st.error(f"Claude Error: {e}")
        return f"FINAL_SUMMARY: {e}"


# --------------------------------------------------------------------------
# OUTPUT FILE HELPERS
# --------------------------------------------------------------------------

OUTPUT_DIR = "outputs"
ARCHIVE_DIR = os.path.join(OUTPUT_DIR, "archive")


def archive_existing_outputs():
    """Moves any .txt files currently sitting directly in OUTPUT_DIR into
    ARCHIVE_DIR, so the outputs folder only ever holds the latest run's files."""
    if not os.path.isdir(OUTPUT_DIR):
        return
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    for fname in os.listdir(OUTPUT_DIR):
        src = os.path.join(OUTPUT_DIR, fname)
        if os.path.isfile(src) and fname.endswith(".txt"):
            dst = os.path.join(ARCHIVE_DIR, fname)
            # avoid overwriting if a file with the same name already exists in archive
            if os.path.exists(dst):
                base, ext = os.path.splitext(fname)
                dst = os.path.join(ARCHIVE_DIR, f"{base}_dup{ext}")
            shutil.move(src, dst)


def build_output_text(query, cost, tone, richness, final_summary):
    """Formats the 3 slider inputs + query + final summary as plain text."""
    lines = [
        "TOKEN PILOT — PROJECT REQUIREMENTS OUTPUT",
        "=" * 50,
        f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "PROJECT IDEA",
        "-" * 50,
        query.strip(),
        "",
        "INPUT SLIDERS",
        "-" * 50,
        f"Cost (0-5):            {cost}",
        f"Tone (0-5):             {tone}",
        f"Media Richness (0-5):   {richness}",
        "",
        "FINAL SUMMARY",
        "-" * 50,
        final_summary.strip(),
        "",
    ]
    return "\n".join(lines)


def save_output_file(query, cost, tone, richness, final_summary):
    """Writes the output text to a local .txt file and returns its path."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(OUTPUT_DIR, f"token_pilot_output_{timestamp}.txt")
    text = build_output_text(query, cost, tone, richness, final_summary)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)
    return filepath, text


def build_chat_log_text(query, chat_messages):
    """Formats the original prompt plus every follow-up question/answer pair."""
    lines = [
        "TOKEN PILOT — CHAT LOG (PROMPT + FOLLOW-UP Q&A)",
        "=" * 50,
        f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "ORIGINAL PROMPT",
        "-" * 50,
        query.strip(),
        "",
        "FOLLOW-UP CONVERSATION",
        "-" * 50,
    ]

    q_num = 0
    # chat_messages[0] is the internal context message (idea + sliders), skip it
    for msg in chat_messages[1:]:
        content = msg["content"]
        if msg["role"] == "assistant":
            if content.startswith("FINAL_SUMMARY:"):
                continue  # final summary already lives in the other file
            q_num += 1
            lines.append(f"Q{q_num}: {content.strip()}")
        else:
            lines.append(f"A{q_num}: {content.strip()}")
            lines.append("")

    return "\n".join(lines)


def save_chat_log_file(query, chat_messages):
    """Writes the prompt + full Q&A chat log to a local .txt file and returns its path."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(OUTPUT_DIR, f"token_pilot_chatlog_{timestamp}.txt")
    text = build_chat_log_text(query, chat_messages)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)
    return filepath, text


# --------------------------------------------------------------------------
# DASHBOARD RECAP CARD (no project brief anymore)
# --------------------------------------------------------------------------

def dot_row(value, min_v, max_v):
    """Renders one dot per possible slider value, filling exactly `value` of them.
    e.g. min_v=0, max_v=5 -> 5 dots; selecting 2 fills exactly 2 dots."""
    num_dots = max_v - min_v
    filled = value - min_v
    filled = max(0, min(num_dots, filled))
    return "".join(
        f'<span style="color:{"#e0663e" if i < filled else "#888"};font-size:20px;">{"●" if i < filled else "○"}</span>'
        for i in range(num_dots)
    )


def price_tier(cost_level):
    if cost_level <= 1:
        return "$"
    if cost_level <= 3:
        return "$$"
    return "$$$"


def render_recap_card(cost, tone, richness):
    st.markdown(
        f"""
        <div style="border:2px solid #e0663e;border-radius:16px;padding:28px 32px;margin:20px 0;background:#1a1a1a;">
            <div style="text-align:center;margin-bottom:6px;">
                <span style="font-size:26px;font-weight:700;">Token Pilot</span>
                <div style="color:#999;font-size:13px;margin-top:2px;">Only Claude · Requirements Recap</div>
            </div>
            <hr style="border-color:#444;margin:18px 0;">
            <div style="display:flex;justify-content:space-between;margin-bottom:14px;">
                <div style="width:32%;">
                    <div style="font-size:13px;color:#aaa;text-transform:uppercase;">Cost</div>
                    <div style="letter-spacing:4px;">{dot_row(cost, 0, 5)}</div>
                </div>
                <div style="width:32%;">
                    <div style="font-size:13px;color:#aaa;text-transform:uppercase;">Tone</div>
                    <div style="letter-spacing:4px;">{dot_row(tone, 0, 5)}</div>
                </div>
                <div style="width:32%;">
                    <div style="font-size:13px;color:#aaa;text-transform:uppercase;">Media Richness</div>
                    <div style="letter-spacing:4px;">{dot_row(richness, 0, 5)}</div>
                </div>
            </div>
            <hr style="border-color:#444;margin:18px 0;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div style="font-size:14px;color:#aaa;letter-spacing:1px;">PRICE TIER</div>
                <div style="font-size:28px;font-weight:700;color:#e0663e;">{price_tier(cost)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# PAGE STATE
# --------------------------------------------------------------------------

if "page" not in st.session_state:
    st.session_state.page = "input"


def reset_to_input():
    for key in [
        "page", "chat_messages", "final_summary", "last_inputs",
        "saved_filepath", "saved_filetext",
        "saved_chatlog_filepath", "saved_chatlog_text",
    ]:
        st.session_state.pop(key, None)
    st.session_state.page = "input"


# --------------------------------------------------------------------------
# INPUT PAGE
# --------------------------------------------------------------------------

if st.session_state.page == "input":
    st.title("User Interface")

    st.subheader("What's on your mind?")
    query = st.text_area("What's on your mind?", placeholder="Type here", height=260, label_visibility="collapsed")

    st.markdown("---")

    st.subheader("Cost")
    cost = st.slider("Budget level", min_value=0, max_value=5, value=0, step=1, label_visibility="collapsed")

    st.subheader("Tone")
    tone = st.slider("Tone (0 = Formal, 5 = Playful)", min_value=0, max_value=5, value=0, label_visibility="collapsed")

    st.subheader("Media Richness")
    richness = st.slider("Media Richness (0 = Text-only, 5 = Very Visual)", min_value=0, max_value=5, value=0, label_visibility="collapsed")

    if st.button("Generate", type="primary"):
        if not query.strip():
            st.warning("Type your query before generating.")
        else:
            st.session_state.last_inputs = (query, cost, tone, richness)
            st.session_state.page = "result"
            st.session_state.pop("chat_messages", None)
            st.session_state.pop("final_summary", None)
            st.session_state.pop("saved_filepath", None)
            st.session_state.pop("saved_chatlog_filepath", None)
            st.rerun()


# --------------------------------------------------------------------------
# RESULT / CHAT PAGE
# --------------------------------------------------------------------------

else:
    st.title("Your Dashboard")

    query, cost, tone, richness = st.session_state.last_inputs

    st.markdown("**Your prompt:**")
    st.markdown(f"> {query}")

    render_recap_card(cost, tone, richness)

    st.markdown("---")
    st.subheader("Let's refine the details")

    # Kick off the conversation with the model on first visit to this page
    if "chat_messages" not in st.session_state:
        context_message = (
            f"Project idea: {query}\n"
            f"Cost level (0-5): {cost}\n"
            f"Tone (0=formal, 5=playful): {tone}\n"
            f"Media richness (0=text-only, 5=very visual): {richness}"
        )
        st.session_state.chat_messages = [{"role": "user", "content": context_message}]
        st.session_state.final_summary = None
        with st.spinner("Thinking of what to ask..."):
            reply = ask_claude(st.session_state.chat_messages)
        if reply.startswith("FINAL_SUMMARY:"):
            st.session_state.final_summary = reply[len("FINAL_SUMMARY:"):].strip()
        st.session_state.chat_messages.append({"role": "assistant", "content": reply})

    # Render the conversation so far (skip the internal first context message)
    for i, msg in enumerate(st.session_state.chat_messages):
        if i == 0:
            continue
        content = msg["content"]
        if content.startswith("FINAL_SUMMARY:"):
            continue  # shown separately below
        with st.chat_message(msg["role"]):
            st.markdown(content)

    if st.session_state.final_summary:
        st.success("Here's your final project summary:")
        st.markdown(st.session_state.final_summary)

        # Save the 3 slider inputs + query + final summary to a .txt file
        if "saved_filepath" not in st.session_state:
            archive_existing_outputs()
            filepath, file_text = save_output_file(
                query, cost, tone, richness, st.session_state.final_summary
            )
            st.session_state.saved_filepath = filepath
            st.session_state.saved_filetext = file_text

        # Save the prompt + full follow-up Q&A chat log to a second .txt file
        if "saved_chatlog_filepath" not in st.session_state:
            chatlog_filepath, chatlog_text = save_chat_log_file(
                query, st.session_state.chat_messages
            )
            st.session_state.saved_chatlog_filepath = chatlog_filepath
            st.session_state.saved_chatlog_text = chatlog_text

        st.info(f"Output saved locally to: `{os.path.abspath(st.session_state.saved_filepath)}`")
        st.info(f"Chat log saved locally to: `{os.path.abspath(st.session_state.saved_chatlog_filepath)}`")
        st.caption(f"Previous output files (if any) were moved to `{os.path.abspath(ARCHIVE_DIR)}`")
    else:
        user_answer = st.chat_input("Type your answer...")
        if user_answer:
            st.session_state.chat_messages.append({"role": "user", "content": user_answer})
            with st.spinner("Thinking..."):
                reply = ask_claude(st.session_state.chat_messages)
            if reply.startswith("FINAL_SUMMARY:"):
                st.session_state.final_summary = reply[len("FINAL_SUMMARY:"):].strip()
            st.session_state.chat_messages.append({"role": "assistant", "content": reply})
            st.rerun()

    st.markdown("---")
    if st.button("← Back"):
        reset_to_input()
        st.rerun()