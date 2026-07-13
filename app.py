import streamlit as st
import pickle
from dotenv import load_dotenv

from PyPDF2 import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import os

load_dotenv()

def main():
    st.header("LLM powered AI chatbot ")

## import PDF file
pdf= st.file_uploader("Upload your pdf file here", type ='pdf')

'''now if pdf uploaded then we will have to cheack firstly whether uploaded file 
is pdf or not, then upload and split the text and implement embedding '''

if pdf is not None:
    pdf_reader=PdfReader(pdf)

    text = ''
    for page in pdf_reader.pages:
        text += page.extract_text()

    text_splitter= RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200,
        length_function=len

    )
    chunks = text_splitter.split_text(text)   

    ## now embedding 
    store_name = pdf.name[:-4]
    st.write(f'{store_name}')

    ## : st.writechunks
    if os.path.exists(f'{store_name}.pkl'):
        with open(f'{store_name}.pkl','rb') as f :
            VectorStore = pickle.load(f)
    else:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        VectorStore= FAISS.from_texts(chunks, embedding=embeddings)    
        with open(f'{store_name}.pkl','wb') as f:
            pickle.dump(VectorStore,f)  

## user query text input            
    query = st.text_input("Ask your question here about your pdf file: " ) 

###
    if query:
        docs= VectorStore.similarity_search(query, k=3)    
### initialize llm 
        llm = ChatGroq(model ="llama-3.3-70b-versatile", temperature =0)
        prompt = ChatPromptTemplate.from_template(
            """Answer the question based only on the following context.
        If the question is not in the context, say you don't know.
            
        Context: {context}
        Question: {question}   """
        )
        chain = prompt |llm |StrOutputParser()

        
        context = "\n\n".join([doc.page_content for doc in docs])
        response = chain.invoke({"context":context, "question":query})
        st.write(response)
if __name__ =="__main__":
    main() 

if os.path.exists("pdfchatbot.pkl"):
    with open("pdfchatbot.pkl", "rb") as f:
        VectorStore = pickle.load(f)
else:
    VectorStore = FAISS.from_texts(chunks, embedding=embeddings)
    with open("pdfchatbot.pkl", "wb") as f:
        pickle.dump(VectorStore, f)    















