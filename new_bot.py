import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
import base64

# ✅ Load environment variables
load_dotenv()

# ✅ Streamlit page configuration
st.set_page_config(page_title="AI Chat", page_icon="🤖", layout="centered")

# ✅ Custom CSS for black theme & chat styling
st.markdown("""
    <style>
        .stApp {
            background-color: #000000;
        }
        .main-title {
            text-align: center;
            font-size: 2.5rem;
            font-weight: bold;
            color: #ffffff;
            margin-top: 10px;
        }
        .sub-title {
            text-align: center;
            color: #bbbbbb;
            margin-bottom: 20px;
        }
        .chat-box {
            max-width: 750px;
            margin: auto;
            background: #111111;
            border-radius: 15px;
            padding: 20px;
            box-shadow: 0 4px 15px rgba(255,255,255,0.05);
            min-height: 75vh;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
            align-items: center;
        }
        .stChatMessage {
            width: 100%;
            display: flex;
            justify-content: center;
        }
        .stChatMessage [data-testid="stMarkdownContainer"] {
            text-align: center;
            color: #e6e6e6;
            font-size: 16px;
        }
        /* ✅ Fixed input bar at bottom */
        [data-testid="stChatInput"] {
            position: fixed;
            bottom: 15px;
            width: 60%;
            left: 50%;
            transform: translateX(-50%);
            background: #111111;
            border-radius: 10px;
            padding: 10px;
            box-shadow: 0px 4px 12px rgba(255,255,255,0.1);
        }
        .stButton button {
            background-color: #1f1f1f;
            color: white;
            border-radius: 8px;
            border: none;
            padding: 8px 16px;
        }
        .stButton button:hover {
            background-color: #333333;
        }
        .sidebar .sidebar-content {
            background-color: #0d0d0d;
            color: white;
        }
        .st-expander {
            background: #1a1a1a !important;
        }
    </style>
""", unsafe_allow_html=True)

# ✅ Title
st.markdown('<div class="main-title">🤖 AI Chat with Memory</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Dark Mode | Powered by LangChain + Gemini</div>', unsafe_allow_html=True)

# ✅ Initialize session state
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="history",  # ✅ Align with ConversationChain
        input_key="input",
        return_messages=True
    )
    st.session_state.model = "gemini-1.5-flash"
    st.session_state.conversation = ConversationChain(
        llm=ChatGoogleGenerativeAI(model=st.session_state.model),
        memory=st.session_state.memory,
        verbose=True
    )
if "messages" not in st.session_state:
    st.session_state.messages = []

# ✅ Sidebar controls
with st.sidebar:
    st.header("⚙ Settings")
    st.session_state.model = st.selectbox("Choose Model", ["gemini-1.5-flash", "gemini-1.5-pro"])
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.session_state.memory.clear()
        st.success("✅ Chat history cleared!")
    if st.button("Download Chat History"):
        chat_text = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages])
        b64 = base64.b64encode(chat_text.encode()).decode()
        href = f'<a href="data:file/txt;base64,{b64}" download="chat_history.txt">📥 Download Chat</a>'
        st.markdown(href, unsafe_allow_html=True)

# ✅ Chat container
st.markdown('<div class="chat-box">', unsafe_allow_html=True)

# ✅ Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

st.markdown('</div>', unsafe_allow_html=True)

# ✅ Input bar at the bottom
prompt = st.chat_input("Type your message...")
if prompt:
    # Show user message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Get AI response
    st.session_state.conversation = ConversationChain(
        llm=ChatGoogleGenerativeAI(model=st.session_state.model),
        memory=st.session_state.memory,
        verbose=True
    )
    response = st.session_state.conversation.run(input=prompt)

    # Show AI message
    with st.chat_message("assistant"):
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})

# ✅ Expandable section to see memory details
with st.expander("🧠 Memory Data"):
    st.write(st.session_state.memory.buffer)
