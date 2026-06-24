# Требуется установка PyMuPDF: !pip install PyMuPDF (репозиторий: https://github.com/pymupdf/pymupdf)
# Примечание: библиотека использует лицензию AGPL-3.0 (учитывайте при коммерческом использовании кода)
import fitz  # pymupdf (выбрана вместо pypdf для нашего кейса)
from tqdm.auto import tqdm  # индикатор выполнения, установка: !pip install tqdm


def text_formatter(text: str) -> str:
    """Выполняет базовое форматирование текста."""
    cleaned_text = text.replace("\n", " ").strip()  # примечание: обработка может отличаться для разных документов
    return cleaned_text  # сюда можно добавить другие функции форматирования


# Чтение PDF и извлечение текста/страниц
# Примечание: работает только с текстом (изображения/графики игнорируются)
def open_and_read_pdf(pdf_path: str) -> list[dict]:
    """
    Открывает PDF-файл и извлекает текст со страниц со сбором статистики.

    Параметры:
        pdf_path (str): Путь к PDF-документу

    Возвращает:
        list[dict]: Список словарей с данными для каждой страницы:
            - page_number: номер страницы (с коррекцией)
            - page_char_count: количество символов
            - page_word_count: количество слов
            - page_sentence_count_raw: примерное количество предложений
            - page_token_count: оценка токенов (1 токен ≈ 4 символа)
            - text: обработанный текст страницы
    """
    doc = fitz.open(pdf_path)  # открываем документ
    pages_and_texts = []
    for page_number, page in tqdm(enumerate(doc)):  # итерируем страницы с прогресс-баром
        text = page.get_text()  # получаем текст в UTF-8
        text = text_formatter(text)
        pages_and_texts.append({
            "page_number": page_number - 41,  # коррекция нумерации (PDF начинается с 42 стр.)
            "page_char_count": len(text),
            "page_word_count": len(text.split(" ")),
            "page_sentence_count_raw": len(text.split(". ")),
            "page_token_count": len(text) // 4,  # расчет токенов: https://help.openai.com/en/articles/4936856-what-are-tokens-and-how-to-count-them
            "page_content": text
        })
    return pages_and_texts

from langchain.schema import Document

def pages_to_documents(pages_and_texts: list[dict]) -> list[Document]:
    documents = []
    for page in pages_and_texts:
        doc = Document(
            page_content=page["page_content"],
            metadata={
                "page_number": page["page_number"],
                "char_count": page["page_char_count"],
                "word_count": page["page_word_count"],
                "sentence_count_raw": page["page_sentence_count_raw"],
                "token_count": page["page_token_count"]
            }
        )
        documents.append(doc)
    return documents

from langchain_text_splitters import RecursiveCharacterTextSplitter        
def upload_data_into_rag(vector_store, path, files):
    for i in files:
        fpath = path + i
        pages_and_texts = open_and_read_pdf(pdf_path=fpath)
        docs = pages_to_documents(pages_and_texts)
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        all_splits = text_splitter.split_documents(docs)
        _ = vector_store.add_documents(documents=all_splits)
        #vectorstore.add_texts(["This is a real document now"])
