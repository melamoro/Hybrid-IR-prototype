import bs4
import torch
import numpy as np
from langchain import hub
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, StateGraph
from typing_extensions import List, TypedDict
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

def declare_strategy_1(vectorstore, llm):
    prompt = hub.pull("rlm/rag-prompt")
    context = ''
    #print(prompt)
    # Определение состояния приложения
    # State - это тип, описывающий структуру данных, которые передаются между узлами графа
    class State(TypedDict):
        question: str            # Вопрос пользователя
        context: List[Document]  # Список найденных документов (контекст)
        answer: str              # Сгенерированный ответ
    
    # Определение шагов приложения
    
    # Функция поиска релевантных документов
    def retrieve(state: State):
        retrieved_docs = vectorstore.similarity_search(state["question"])
        print("retrieved_docs:",retrieved_docs)
        # Возвращаем обновленное состояние с найденным контекстом
        return {"context": retrieved_docs}
    
    
    def generate(state: State):
        #print(prompt)
        docs_content = "\n\n".join(doc.page_content for doc in state["context"])
        context = docs_content 
        messages = prompt.invoke({"question": state["question"], "context": docs_content})
        # Отправляем запрос к языковой модели и получаем ответ
        response = llm.invoke(messages)
        #print(response)
        # Возвращаем обновленное состояние с сгенерированным ответом
        return {"answer": response.content}
     
    # Создаем граф состояний с указанием типа State и добавляем последовательность узлов
    graph_builder = StateGraph(State).add_sequence([retrieve, generate])
    graph_builder.add_edge(START, "retrieve")
    graph = graph_builder.compile()
    return graph, context

def run_strategy_1(question,graph): 
    response = graph.invoke({"question": f"{question}"}) 
    return response["answer"]

#####################
def declare_strategy_2():
    import os
    from qdrant_client import QdrantClient, models
    import re
    import uuid
    import torch
    import numpy as np
    from tqdm.auto import tqdm
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from sentence_transformers import SentenceTransformer
    from transformers import pipeline
    from assistant.indexes.b25 import BM25Search, BM25Indexer, delete_bm25_index 

    try:
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        # Running in Jupyter
        BASE_DIR = os.getcwd()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    generation_pipeline = pipeline(
        "text-generation",
        model="Qwen/Qwen2-1.5B-Instruct",
        device=device,
        torch_dtype=torch.float16
    )
    qd_rag_name = os.path.join(BASE_DIR, "qdrant_storage")
    #print(rag_name)
    print(qd_rag_name)
    client = QdrantClient(path="./qdrant_storage")
    print(client)
    embedding_model = SentenceTransformer("intfloat/multilingual-e5-base", model_kwargs={'torch_dtype': torch.float16})
    print(embedding_model)
    return generation_pipeline, client,embedding_model,device
    
    
def run_strategy_2(bm25_searcher,generation_pipeline, client,embedding_model,device, cross_encoder, user_input): 
    query = user_input
    #response = graph.invoke({"question": f"{question}"}) 
    #return response["answer"]
    def semantic_search(client, query, limit=10):
        query_vector = embedding_model.encode(
            query, normalize_embeddings=True, device=device
        ).tolist()
    
        hits = client.search(
            collection_name="uae_guide",
            query_vector=query_vector,
            limit=limit
        )
        relevant_chunks = [hit.payload for hit in hits]
    
        return relevant_chunks
    
    def llm_answer(query, context):
        prompt = f"""
        You are the expert in topic of wealness, city best places to see and visit (as a concierge).
        You have an access to specific unique information about best places in the city.
        Use that information to give complete answer to the next question.
        Make sure the answer is complete and related to the question.
        Do not add any information that is not proved by given information sources.
    
    Question:
    {query}
    
    Specific information:
    {context}
    """
        messages = [
            {"role": "user", "content": prompt},
        ]
        #print(messages)
        output = generation_pipeline(messages, max_new_tokens=512, do_sample=True, temperature=0.9, top_p=0.7)
    
        return output[0]['generated_text'][1]['content']
        
    def predict(query):
        selected_chunks = semantic_search(client, query, limit=50) + bm25_searcher.search(query, limit=50)
        #print(f'selected_chunks: {selected_chunks}')
        #new
        unique_chunks = {
            (chunk['text']): chunk
            for chunk in selected_chunks
        }.values()
        #
        #texts = [f"Название: {chunk['movie_name']}. Отзыв: {chunk['text']}" for chunk in selected_chunks]
        texts = [f"Specific information: {chunk['text']}" for chunk in unique_chunks]
        scores = cross_encoder.score([(query, text) for text in texts])
    
        idxs = np.argsort(list(scores))[-10:]
    
        context = ' ; '.join([texts[i] for i in idxs])
        #print(f'context: {context}')
        return llm_answer(query, context), context   

    answer, context = predict(query)
    return answer, context