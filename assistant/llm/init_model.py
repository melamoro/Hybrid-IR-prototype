import getpass
import os
from langchain_gigachat.chat_models import GigaChat
from langchain_gigachat import GigaChatEmbeddings

def get_embedder():
    '''
    if not os.environ.get("GIGA_API_KEY"):
        os.environ["GIGA_API_KEY"] = getpass.getpass("Enter API key for GigaChat API: ")
        giga_api_key = os.environ["GIGA_API_KEY"]
    '''
    giga_api_key = 'MDE5YzA5OTUtNDQ4MS03NWIxLWFmZGItNzFhOTEyNGNkYWI1OmY4NjE5ZDgxLTc5ZmMtNGY1ZS1hNDI5LWUxYzMzMThhYzhmYw=='
    llm = GigaChat(
        credentials=giga_api_key,
        verify_ssl_certs=False,
        scope='GIGACHAT_API_B2B',
        model='GigaChat-2-Max'
    )
    
    embedder = GigaChatEmbeddings(credentials=giga_api_key, scope='GIGACHAT_API_B2B', verify_ssl_certs=False)
    return llm, embedder