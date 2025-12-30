from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain


def load_qa_chain():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template(
        """
        Answer the question ONLY using the context below.
        If the answer is not in the context, say "I don't know".

        Context:
        {context}

        Question:
        {input}
        """
    )

    doc_chain = create_stuff_documents_chain(llm, prompt)

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    retrieval_chain = create_retrieval_chain(
        retriever,
        doc_chain
    )

    return retrieval_chain


if __name__ == "__main__":
    qa = load_qa_chain()
    print("\n📄 PDF Q&A Chatbot Ready (type 'exit' to quit)\n")

    while True:
        query = input("Ask a question: ")
        if query.lower() == "exit":
            break

        result = qa.invoke({"input": query})
        print("\nAnswer:", result["answer"], "\n")
