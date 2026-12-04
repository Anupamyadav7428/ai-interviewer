from langchain_community.document_loaders import PyMuPDFLoader

def load_resume(file_path: str):
    """
    Load a PDF document using PyMuPDFLoader.

    Args:
        file_path (str): The path to the PDF file.

    Returns:
        List[Document]: A list of Document objects representing the loaded PDF.
    """
    loader = PyMuPDFLoader(file_path)
    documents = loader.load()
    return documents