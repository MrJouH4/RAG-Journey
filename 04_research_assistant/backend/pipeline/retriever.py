from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS

def build_retriever(vectorstore: FAISS, chunks: list, llm, use_hyde: bool = True):
    """
    Full advanced retrieval pipeline:
    HyDE → Hybrid Search (BM25 + FAISS + RRF) → CrossEncoder Reranking
    """

    # Step 1: HyDE — generate hypothetical answer to improve query
    if use_hyde:
        hyde_prompt = ChatPromptTemplate.from_template("""
        Write a short hypothetical paragraph from a research paper 
        that would answer this question:
        Question: {question}
        Hypothetical answer:""")

        hyde_chain = hyde_prompt | llm | StrOutputParser()

    # Step 2: FAISS semantic retriever
    faiss_retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 10}
    )

    # Step 3: BM25 keyword retriever
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 10

    # Step 4: Hybrid Search with RRF
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever],
        weights=[0.5, 0.5]
    )

    # Step 5: CrossEncoder Reranker
    encoder = HuggingFaceCrossEncoder(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    reranker = CrossEncoderReranker(model=encoder, top_n=3)

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=hybrid_retriever
    )

    def retrieve(question: str) -> list:
        """
        Full pipeline:
        1. HyDE transforms query
        2. Hybrid search finds top 10
        3. Reranker picks top 3
        """
        if use_hyde:
            search_query = hyde_chain.invoke({"question": question})
        else:
            search_query = question

        return compression_retriever.invoke(search_query)

    return retrieve