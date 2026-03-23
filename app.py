import os
import uuid
import streamlit as st
from dotenv import load_dotenv

from utils import (
    create_docs,
    create_embeddings_load_data,
    push_to_pinecone,
    similar_docs,
    get_summary,
)

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")


if "unique_id" not in st.session_state:
    st.session_state["unique_id"] = ""


def main():
    st.set_page_config(page_title="Resume Screening Assistance")
    st.title("HR - Resume Screening Assistance")
    st.subheader("I can help you in the resume screening process")

    #st.write("OpenAI loaded:", bool(OPENAI_API_KEY))
    #st.write("Pinecone loaded:", bool(PINECONE_API_KEY))

    job_description = st.text_area(
        "Please paste the job description here",
        key="job_description"
    )

    document_count = st.text_input(
        "Number of resumes to return",
        value="3",
        key="document_count"
    )

    pdf_files = st.file_uploader(
        "Upload resumes here (PDF only)",
        type=["pdf"],
        accept_multiple_files=True,
        key="resume_uploader"
    )

    submit = st.button("Help me with the analysis")


    if submit:
        if not PINECONE_API_KEY:
            st.error("PINECONE_API_KEY is missing in your .env file.")
            return

        if not OPENAI_API_KEY:
            st.error("OPENAI_API_KEY is missing in your .env file.")
            return

        if not job_description.strip():
            st.error("Please paste a job description.")
            return

        if not pdf_files:
            st.error("Please upload at least one PDF resume.")
            return

        try:
            k = int(document_count)
            if k <= 0:
                st.error("Number of resumes to return must be greater than 0.")
                return
        except ValueError:
            st.error("Please enter a valid number for resumes to return.")
            return

        with st.spinner("Processing resumes..."):
            st.session_state["unique_id"] = uuid.uuid4().hex

            final_docs_list = create_docs(pdf_files, st.session_state["unique_id"])

            st.write("User ID:", st.session_state["unique_id"])
            st.write("Resumes uploaded:", len(final_docs_list))

            embeddings = create_embeddings_load_data()

            push_to_pinecone(
                PINECONE_API_KEY,
                PINECONE_INDEX_NAME,
                embeddings,
                final_docs_list
            )

            relevant_docs = similar_docs(
                job_description,
                k,
                PINECONE_API_KEY,
                PINECONE_INDEX_NAME,
                embeddings,
                st.session_state["unique_id"]
            )

            st.write(":heavy_minus_sign:" * 30)

            if not relevant_docs:
                st.warning("No matching resumes found.")
                return

            for idx, item in enumerate(relevant_docs, start=1):
                doc = item[0]
                score = item[1]

                st.subheader(f"👉 {idx}")
                st.write("**File:**", doc.metadata.get("name", "Unknown file"))

                with st.expander("Show me 👀"):
                    st.info(f"**Match Score:** {score}")
                    summary = get_summary(doc.page_content)
                    st.write("**Summary:**")
                    st.write(summary)

        st.success("Hope I was able to save your time ")


if __name__ == "__main__":
    main()