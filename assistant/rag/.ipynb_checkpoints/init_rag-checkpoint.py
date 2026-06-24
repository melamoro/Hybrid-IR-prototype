#создание пустого векторного хранилища (нужно для инициализации), так как документы грузятся отдельно
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain.schema import Document
import faiss
import shutil

def create_rag(model, emb):
    #model, emb = get_embedder()
    # Dummy text to initialize FAISS
    dummy_text = ["initialize FAISS"]
    #    
    embedding_dim = len(emb.embed_query("hello world"))
    index = faiss.IndexFlatIP(embedding_dim)
    
    vectorstore = FAISS(
        embedding_function=emb,
        index=index,
        docstore=InMemoryDocstore(),  # отвечает за хранение оригинальных документов и их метаданных
        index_to_docstore_id={},  # (изначально пустой словарь) связывает индекс вектора в faiss.Index с уникальным идентификатором документа в InMemoryDocstore()
    )
    #
    #vectorstore = FAISS.from_texts(dummy_text, emb)
    # Optionally, remove the dummy doc if you want a clean start
    #vectorstore.delete(vectorstore.index_to_docstore_id[0])
    rag_name = "faiss_concierge"
    vectorstore.save_local(rag_name)
    return vectorstore, rag_name

def empty_rag(ragname):
    shutil.rmtree(ragname)