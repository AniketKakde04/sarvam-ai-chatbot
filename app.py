import streamlit as st
from sarvamai import SarvamAI
from database import save_message, get_messages
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Get API key from .env
api_key = os.getenv("SARVAM_API_KEY")

# Initialize Sarvam AI client
client = SarvamAI(
    api_subscription_key=api_key
)

# App title
st.title("My Sarvam AI Chatbot")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = get_messages()

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Chat input
user_input = st.chat_input("Type your message here...")

if user_input:

    # Show user message
    st.chat_message("user").write(user_input)

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    # Save to database
    save_message("user", user_input)

    # Send to Sarvam AI
    response = client.chat.completions(
        messages=st.session_state.messages
    )

    ai_reply = response.choices[0].message.content

    # Show AI response
    st.chat_message("assistant").write(ai_reply)

    st.session_state.messages.append({
        "role": "assistant",
        "content": ai_reply
    })

    # Save to database
    save_message("assistant", ai_reply)