# Импортируем Streamlit
import streamlit as st
from assistant.retrievel.retrieve_data import declare_strategy_1, run_strategy_1,declare_strategy_2, run_strategy_2
from assistant.logging.logger import append_data_to_file

def run_app(strategy_type, llm, embedder, vectorstore,bm25_searcher,  generation_pipeline, client,embedding_model,device, cross_encoder):
    st.set_page_config(page_title="LLM Chat App", layout="centered")
    st.title("LLM Chat App")
    st.write("Это простое приложение для общения с LLM через GigaChat.")
    
    # Поле для ввода запроса пользователем
    user_input = st.text_area("Введите ваш запрос:", height=100)

    #выберем стратегию поиска
    #strategy_type
    graph = None
    print('olalala123')
    #generation_pipeline, client,embedding_model,device = None, None, None, None
    if strategy_type =='1':
        print('olalala 1')
        graph, context = declare_strategy_1(vectorstore, llm) 
    elif strategy_type =='2':
        print('olalala 2')
        #generation_pipeline, client,embedding_model,device = declare_strategy_2() 
    else:
        None    
    # Кнопка для генерации ответа
    if st.button("Сгенерировать ответ"):
        if not user_input:
            st.warning("Пожалуйста, введите запрос.")
        else:
            if strategy_type =='1':
                answer = run_strategy_1(user_input, graph)
                data=[user_input, answer, context, '1']
            elif strategy_type =='2':
                answer,context = run_strategy_2(bm25_searcher, generation_pipeline, client,embedding_model,device,  cross_encoder, user_input) 
                #data=[user_input, answer, context, '2']
            else:
                None                 
            st.subheader("Ответ модели:")
            st.write(answer)
            #append_data_to_file(data)