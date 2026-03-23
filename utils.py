import os
import time
import uuid

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI


def get_pdf_text(pdf_doc):
    text = ""
    pdf_reader = PdfReader(pdf_doc)

    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text.strip()


def create_docs(user_pdf_list, unique_id):
    docs = []

    for uploaded_file in user_pdf_list:
        text = get_pdf_text(uploaded_file)

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "name": uploaded_file.name,
                    "id": uuid.uuid4().hex,
                    "type": uploaded_file.type,
                    "size": uploaded_file.size,
                    "unique_id": unique_id,
                },
            )
        )

    return docs


def create_embeddings_load_data():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def push_to_pinecone(pinecone_apikey, pinecone_index_name, embeddings, docs):

    vectorstore = PineconeVectorStore.from_documents(
        documents=docs,
        embedding=embeddings,
        index_name=pinecone_index_name,
        pinecone_api_key=pinecone_apikey,
    )
    return vectorstore


def pull_from_pinecone(pinecone_index_name, embeddings):

    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=pinecone_index_name,
        embedding=embeddings,
    )
    return vectorstore


def similar_docs(query, k, pinecone_apikey, pinecone_index_name, embeddings, unique_id):
 
    vectorstore = pull_from_pinecone(
        pinecone_index_name,
        embeddings,
    )

    results = vectorstore.similarity_search_with_score(
        query=query,
        k=int(k),
        filter={"unique_id": unique_id},
    )
    return results


def get_summary(text):
    if not text or not text.strip():
        return "No text available to summarize."

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = f"""
Summarize the following resume in 5 to 8 concise bullet points.
Focus on:
- skills
- experience
- education
- tools/technologies
- relevant strengths

Resume:
{text[:4000]}
"""

    response = llm.invoke(prompt)
    return response.content