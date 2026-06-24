import numpy as np
import sys
from langchain.vectorstores import FAISS
from assistant.llm.init_model import get_embedder
from assistant.rag.init_rag import create_rag, empty_rag
from assistant.extraction.extract_pdf import upload_data_into_rag, open_and_read_pdf
from assistant.indexes.b25 import BM25Search, BM25Indexer, delete_bm25_index 
from assistant.gui.start_webapp import run_app
import argparse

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


path = '/Users/melamoro/concierge_assistant/data/'
files = [
        '2025 Luxury Outlook Report.pdf',
        'annual_report_2024_english.pdf',
        'DJB-Concierge-Guide-2018.pdf',
        'Dubai_2023.pdf'
        #'moscow.pdf',
        #'Spb150.pdf'
        ]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy_type", type=str, default="1")
    args = parser.parse_args()
    strategy_type = args.strategy_type    
    #по хорошему это название локального файла РАГа должно быть вынесено в настройки
    rag_name = "/Users/melamoro/concierge_assistant/faiss_concierge"
    b25_indx_name ="guides_bm25_index.pkl"  
    #empty_rag(rag_name)
    #delete_bm25_index(b25_indx_name)
    try:
        #Здесь делается проверка на наличие уже существующих векторного хранилища и ь25 индекса 
        #если их нет - они создаются (инициализируются) -  в противном случае подгружаются
        #Инициализируем embedder
        llm, embedder = get_embedder() 
        vectorstore = FAISS.load_local(
            rag_name,
            embedder,
            allow_dangerous_deserialization=True
        )        
        print("FAISS loaded successfully ✅") 
        #Загружаем Б25
        bm25_searcher = BM25Search(b25_indx_name)
        print("BM25 searcher loaded successfully ✅") 
    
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
        cross_encoder = HuggingFaceCrossEncoder(
            model_name='amberoad/bert-multilingual-passage-reranking-msmarco',
            model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
        )
        print("cross_encoder created successfully ✅")         
        run_app(strategy_type, llm, embedder, vectorstore,bm25_searcher, generation_pipeline, client,embedding_model,device,cross_encoder)
        
    except Exception as e:
        print(f"Error occurred: {e}") 
        '''
        print(f"RAG  не создан")  
        #sys.exit(1)
        vectorstore, rag_name = create_rag(llm, embedder)
        print("FAISS created successfully ✅") 
        upload_data_into_rag(vectorstore,path, files)
        print("PDFs uploaded successfully into RAG ✅")
        indexer = BM25Indexer()
        dataset = []
        for file in files:
            fpath = path + file
            pages = open_and_read_pdf(fpath)
            for page in pages:
                dataset.append({
                    "content": page["page_content"]
                })        
        indexer.build_index(dataset)
        indexer.save_index(b25_indx_name)
        print("b25 successfully created ✅")
        indexer = BM25Search(b25_indx_name)    

        run_app(strategy_type, llm, embedder, vectorstore)     
        '''
if __name__ == "__main__":
    main()