import chainlit as cl
from openai import OpenAI
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1"
)

MODEL = "llama-3.1-8b-instant"

vectorstore = None

@cl.on_chat_start
async def start():
    await cl.Message(content="Upload a PDF to begin.").send()

@cl.on_message
async def main(message: cl.Message):
    global vectorstore

    try:
        # Handle PDF Upload
        if message.elements:
            file = message.elements[0]

            await cl.Message(content="Processing PDF...").send()

            loader = PyPDFLoader(file.path)
            docs = loader.load()

            print("Loaded docs:", len(docs))

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            split_docs = splitter.split_documents(docs)
            print("Split docs:", len(split_docs))

            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            vectorstore = FAISS.from_documents(split_docs, embeddings)

            await cl.Message(content="✅ PDF processed. Ask your question now!").send()
            return

        # If no PDF yet
        if vectorstore is None:
            await cl.Message(content="⚠ Please upload a PDF first.").send()
            return

        await cl.Message(content="Searching document...").send()

        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        relevant_docs = retriever.invoke(message.content)

        print("Retrieved docs:", len(relevant_docs))

        if not relevant_docs:
            await cl.Message(content="⚠ No relevant content found.").send()
            return

        context = "\n\n".join([doc.page_content for doc in relevant_docs])

        prompt = f"""
        Answer the question using ONLY the context below.

        Context:
        {context}

        Question:
        {message.content}
        """

        await cl.Message(content="Generating answer...").send()

        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )

        answer = response.choices[0].message.content

        await cl.Message(content=answer).send()

    except Exception as e:
        await cl.Message(content=f"ERROR: {str(e)}").send()
        print("ERROR:", str(e))