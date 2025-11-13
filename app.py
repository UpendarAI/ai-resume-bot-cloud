import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Groq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import os
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

# --- Config ---
st.set_page_config(page_title="Upendar AI Résumé Bot", layout="centered")
st.title("🚀 Upendar AI Résumé Bot")
st.markdown("### **Exact same beautiful résumé as in my Loom video**")

# Groq API Key
groq_api_key = st.sidebar.text_input("Groq API Key", type="password")
if not groq_api_key:
    st.info("Get free key → https://console.groq.com/keys")
    st.stop()

os.environ["GROQ_API_KEY"] = groq_api_key

# Uploads
uploaded_file = st.file_uploader("Upload your base résumé (PDF)", type="pdf")
job_desc = st.text_area("Paste Job Description", height=200)

if st.button("🔥 Generate EXACT Loom-Style Résumé + Cover Letter"):
    if not uploaded_file or not job_desc:
        st.error("Upload résumé + job desc!")
    else:
        with st.spinner("Building your $120k résumé..."):
            # 1. Extract text
            pdf_reader = PdfReader(uploaded_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text()

            # 2. Chunk
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = text_splitter.split_text(text)

            # 3. Embeddings + FAISS
            embeddings = HuggingFaceInstructEmbeddings(model_name="hkunlp/instructor-xl")
            vectorstore = FAISS.from_texts(chunks, embeddings)

            # 4. Groq LLM
            llm = Groq(model="llama-3.1-70b-versatile", temperature=0.2)

            # 5. EXACT Loom-Style Prompt
            template = """You are a senior ATS expert and Upwork top-rated proposal writer.
Use ONLY the user's résumé content below. Make it look EXACTLY like this winning format:

NAME
[LinkedIn | GitHub | Portfolio]
Location • Phone • Email • $120k+ GenAI Engineer

PROFESSIONAL SUMMARY
3-4 lines. Bold keywords. Quantify: "Built 5+ RAG systems", "10x faster with Groq"

TECHNICAL SKILLS
• Languages: Python, SQL
• Frameworks: LangChain, Streamlit, FastAPI
• Tools: Groq, FAISS, Pinecone, Docker, AWS
• GenAI: RAG, Agents, LLMs (Llama 3.1, Mistral)

EXPERIENCE
Job Title | Company | Dates
• Achievement with numbers
• Built X using Y → Z impact

PROJECTS
AI Résumé Bot (Live) → https://ai-resume-bot-cloud.streamlit.app
• Built with Groq + LangChain + Streamlit
• RAG PDF parser → tailored outputs in 5s
GitHub: https://github.com/UpendarAI/ai-resume-bot-cloud-
Loom: https://www.loom.com/share/ab7b8fd5ef5945a5b844114bbba1255e

EDUCATION
Degree | University | Year

Tailor PERFECTLY to this job:
{job_desc}

Output:
1. FULL résumé in clean markdown (exact Loom style)
2. Upwork proposal (280 words max, confident, with live links + "I built this bot to apply to your job")

Résumé content:
{context}

Answer:"""
            prompt = PromptTemplate(template=template, input_variables=["job_desc", "context"])

            qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=vectorstore.as_retriever(search_kwargs={"k": 8}),
                chain_type_kwargs={"prompt": prompt}
            )

            response = qa_chain.invoke({"query": job_desc, "job_desc": job_desc})
            result = response["result"]

            # Split output
            if "2." in result:
                resume_md = result.split("2.")[0].replace("1.", "").strip()
                cover_letter = "2." + result.split("2.")[1].strip()
            else:
                resume_md = result
                cover_letter = result

            st.success("DONE! Exact Loom-style résumé generated 🚀")

            # Display
            st.markdown("### 🎯 Your Tailored Résumé (Exact Loom Style)")
            st.markdown(resume_md)

            st.markdown("### 💼 Upwork Proposal / Cover Letter")
            st.markdown(cover_letter)

            # === PDF DOWNLOAD (REAL PDF like Loom) ===
            def create_pdf(resume_text):
                buffer = BytesIO()
                doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.8*inch)
                styles = getSampleStyleSheet()
                styles.add(ParagraphStyle(name='Bold', fontName='Helvetica-Bold', fontSize=12))
                styles.add(ParagraphStyle(name='Link', fontName='Helvetica', fontSize=11, textColor='blue'))

                story = []
                for line in resume_text.split('\n'):
                    if 'http' in line:
                        story.append(Paragraph(line.replace('→', '').replace('https', '<a href="https').replace('com', 'com</a>'), styles['Link']))
                    elif line.startswith(('•', '-')) or len(line) < 50:
                        story.append(Paragraph(line, styles['Normal']))
                    else:
                        story.append(Paragraph(f"<b>{line}</b>" if not line.isupper() else line, styles['Bold']))
                    story.append(Spacer(1, 6))

                doc.build(story)
                buffer.seek(0)
                return buffer

            pdf_buffer = create_pdf(resume_md)

            st.download_button(
                label="📄 Download Résumé as PDF (Exact Loom Style)",
                data=pdf_buffer,
                file_name="Upendar_AI_Resume_Tailored.pdf",
                mime="application/pdf"
            )

            st.download_button(
                label="💼 Download Cover Letter (txt)",
                data=cover_letter,
                file_name="Upwork_Proposal.txt",
                mime="text/plain"
            )
