from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

def get_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.3,
        max_tokens=512
    )

def generate_answer(question: str, docs: list, llm) -> dict:
    """
    Takes retrieved docs + question → generates final answer
    """
    # Build context from retrieved chunks
    context = "\n\n".join([d.page_content for d in docs])

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful research assistant.
        Use ONLY the provided context to answer the question.
        If the answer is not in the context, say 'I don't know'.

        Context: {context}"""),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    # Extract sources from metadata
    sources = list(set([
        f"{d.metadata.get('source', 'Unknown')} — page {d.metadata.get('page', '?')}"
        for d in docs
    ]))

    return {
        "answer": answer,
        "sources": sources,
        "context": [d.page_content for d in docs]
    }