import os

import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://localhost:8000")
TEST_QUESTIONS = [
    {
        "question": (
            "According to the review, what wave-power density does the ocean offer, "
            "and how does the availability of wave power compare with wind and solar?"
        ),
        "expected_terms": ["2–3 kW/m2", "90% of the time", "20%–30%"],
    },
    {
        "question": (
            "What capacity was the Tofte osmotic power plant designed for, "
            "and at what capacity was it initially operating?"
        ),
        "expected_terms": ["10 kW", "2–4 kW"],
    },
    {
        "question": (
            "How do the typical capacities of offshore wind turbines compare "
            "with land-based turbines in the overview?"
        ),
        "expected_terms": ["3 MW and 5 MW", "1.5 MW to 3.0 MW"],
    },
]

st.set_page_config(page_title="RAG Ocean Technology Assistant", page_icon="🌊")
st.title("RAG Ocean Technology Assistant")

with st.sidebar:
    st.header("Ingest PDF")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])
    if uploaded_file and st.button("Ingest"):
        response = requests.post(
            f"{API_URL}/ingest",
            files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
            timeout=120,
        )
        if response.ok:
            st.success(response.json())
        else:
            st.error(f"Ingestion failed: {response.text}")

    st.header("Test questions")
    st.caption("Expected key terms are provided to help check each answer.")
    for index, test_question in enumerate(TEST_QUESTIONS, start=1):
        with st.expander(f"Test question {index}"):
            st.write(test_question["question"])
            st.markdown("**Expected key terms**")
            st.write(", ".join(test_question["expected_terms"]))
            if st.button("Ask this question", key=f"test-question-{index}"):
                st.session_state["pending_test_question"] = test_question

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

active_test = st.session_state.pop("pending_test_question", None)
prompt = st.chat_input("Ask a question")
if active_test is not None:
    prompt = active_test["question"]

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response = requests.post(
            f"{API_URL}/query",
            json={"query": prompt},
            timeout=120,
        )
        if response.ok:
            data = response.json()
            answer = data["answer"]
            st.markdown(answer)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )
            with st.expander("Retrieved sources"):
                for i, source in enumerate(data["sources"], start=1):
                    st.write(
                        f"Source {i} | page {source['page']} | "
                        f"score {source['score']:.3f}"
                    )
                    st.write(source["content"])
        else:
            error = f"Query failed: {response.text}"
            st.error(error)
            st.session_state.messages.append(
                {"role": "assistant", "content": error}
            )
