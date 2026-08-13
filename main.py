import os
import pickle
import streamlit as st

from dotenv import load_dotenv

from langchain_openai import OpenAI, OpenAIEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS


# Load environment variables
load_dotenv()


# --------------------------------------------------
# STREAMLIT SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="RockyBot: News Research Tool",
    page_icon="📈"
)

st.title("RockyBot: News Research Tool 📈")
st.sidebar.title("News Article URLs")


# --------------------------------------------------
# CHECK API KEY
# --------------------------------------------------

if not os.getenv("OPENAI_API_KEY"):
    st.error("❌ OpenAI API key not found.")
    st.info("Make sure your .env file contains: OPENAI_API_KEY=your_key")
    st.stop()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "urls" not in st.session_state:
    st.session_state.urls = ["", "", ""]

if "processed" not in st.session_state:
    st.session_state.processed = False


# --------------------------------------------------
# SIDEBAR URL INPUTS
# --------------------------------------------------

for i in range(3):

    st.session_state.urls[i] = st.sidebar.text_input(
        f"URL {i + 1}",
        value=st.session_state.urls[i],
        key=f"url_{i}"
    )


# Remove empty URLs
urls = [
    url.strip()
    for url in st.session_state.urls
    if url.strip()
]


process_url_clicked = st.sidebar.button("Process URLs")

file_path = "faiss_store_openai.pkl"


# --------------------------------------------------
# OPENAI MODEL
# --------------------------------------------------

llm = OpenAI(
    temperature=0.7,
    max_tokens=500
)


# --------------------------------------------------
# PROCESS URLs
# --------------------------------------------------

if process_url_clicked:

    if not urls:

        st.sidebar.error(
            "❌ Please enter at least one URL."
        )

    else:

        try:

            # ------------------------------------------
            # STEP 1: LOAD DATA
            # ------------------------------------------

            with st.spinner("Loading articles..."):

                st.info(
                    f"🔄 Loading {len(urls)} article(s)..."
                )

                loader = UnstructuredURLLoader(
                    urls=urls
                )

                data = loader.load()


            if not data:

                st.error(
                    "❌ No data could be loaded from the URLs."
                )

                st.stop()


            st.success(
                f"✅ Loaded {len(data)} document(s)"
            )


            # ------------------------------------------
            # STEP 2: SPLIT TEXT
            # ------------------------------------------

            with st.spinner("Splitting articles into chunks..."):

                text_splitter = RecursiveCharacterTextSplitter(
                    separators=[
                        "\n\n",
                        "\n",
                        ".",
                        ","
                    ],
                    chunk_size=1000,
                    chunk_overlap=200
                )

                docs = text_splitter.split_documents(data)


            if not docs:

                st.error(
                    "❌ No text chunks were created."
                )

                st.stop()


            st.success(
                f"✅ Created {len(docs)} text chunks"
            )


            # ------------------------------------------
            # STEP 3: CREATE EMBEDDINGS
            # ------------------------------------------

            with st.spinner(
                "Creating embeddings... This may take a little while."
            ):

                embeddings = OpenAIEmbeddings()

                vectorstore_openai = FAISS.from_documents(
                    docs,
                    embeddings
                )


            st.success("✅ Embeddings created successfully")


            # ------------------------------------------
            # STEP 4: SAVE FAISS
            # ------------------------------------------

            with open(file_path, "wb") as f:

                pickle.dump(
                    vectorstore_openai,
                    f
                )


            st.session_state.processed = True

            st.success(
                "🎉 URLs processed successfully! "
                "You can now ask questions."
            )


        except Exception as e:

            st.error(
                f"❌ Error processing URLs: {e}"
            )

            st.session_state.processed = False


# --------------------------------------------------
# QUESTION SECTION
# --------------------------------------------------

st.markdown("---")

st.subheader(
    "Ask Questions About Your News Articles"
)


if os.path.exists(file_path):

    st.success(
        "✅ Knowledge base is ready."
    )

    query = st.text_input(
        "Question:",
        placeholder="e.g. What is the main topic of these articles?"
    )

    if query:

        try:

            # ------------------------------------------
            # LOAD FAISS
            # ------------------------------------------

            with open(file_path, "rb") as f:

                vectorstore = pickle.load(f)


            # ------------------------------------------
            # CREATE RETRIEVAL QA
            # ------------------------------------------

            chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=vectorstore.as_retriever(
                    search_kwargs={"k": 3}
                ),
                return_source_documents=True
            )


            # ------------------------------------------
            # ASK QUESTION
            # ------------------------------------------

            with st.spinner("Thinking..."):

                result = chain.invoke(
                    {"query": query}
                )


            # ------------------------------------------
            # DISPLAY ANSWER
            # ------------------------------------------

            st.header("Answer")

            st.write(
                result["result"]
            )


            # ------------------------------------------
            # DISPLAY SOURCES
            # ------------------------------------------

            source_documents = result.get(
                "source_documents",
                []
            )


            if source_documents:

                st.subheader("Sources:")

                for i, doc in enumerate(
                    source_documents,
                    1
                ):

                    source = doc.metadata.get(
                        "source",
                        "Unknown source"
                    )

                    st.write(
                        f"📌 [{i}] {source}"
                    )

            else:

                st.info(
                    "ℹ️ No sources found."
                )


        except Exception as e:

            st.error(
                f"❌ Error retrieving answer: {e}"
            )

else:

    st.warning(
        "⚠️ Please enter your URLs and click "
        "'Process URLs' first."
    )