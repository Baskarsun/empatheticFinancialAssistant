import asyncio
import os
import getpass
import traceback
from dotenv import load_dotenv
import time
from datetime import datetime
import base64
import streamlit as st
import streamlit.components.v1 as components
from langchain_mcp_adapters.client import MultiServerMCPClient
import yaml
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langgraph.prebuilt import create_react_agent
from google.generativeai.types.safety_types import HarmBlockThreshold, HarmCategory

load_dotenv()

# Load LLM
try:
    if "GOOGLE_API_KEY" not in os.environ:
        os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter your Google AI API key: ")

    safety_settings = {
        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    }

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.7,
        top_p=0.95,                     
        top_k=40,                       
        # max_tokens=500,
        # max_output_tokens = 200,
        max_retries=4,
        timeout=30.0,
        n=1,
        safety_settings=safety_settings,
        include_thoughts=False,        
        thinking_budget=None,          
    )

except Exception as e:
    st.error("❌ Error loading LLM:", str(e))

def image_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()
    
def structured_tools_to_yaml(tools, storage_path):
    def tool_to_dict(tool):
        return {
            'name': tool.name,
            'description': tool.description,
            'args_schema': tool.args_schema,
            'response_format': tool.response_format,
        }

    tools_dict = [tool_to_dict(tool) for tool in tools]

    os.makedirs(os.path.dirname(storage_path), exist_ok=True)

    with open(storage_path, 'w') as f:
        yaml.dump(tools_dict, f, sort_keys=False)  

def load_server_map_from_yaml(file_path: str) -> dict:
    with open(file_path, 'r') as f:
        server_map = yaml.safe_load(f)
    return server_map          



# Async chat function
async def chat_with_agent(server_map: str, user_input: str, session_id,history_messages: list) -> str:
    
    try:
        client = MultiServerMCPClient(server_map)
        tools = await client.get_tools()

        # prompt= """
        # You are a Helpful Assistant who is expert information retrieval and synthesis assistant. Your primary goal is to provide accurate and comprehensive answers to user queries by leveraging the available tools.
        # You can access the local files using the tool provided to you. You can directly access or process local files.

        # Get the all the required details from the User One by One  by following the below Elements
        # and then give your suggestion to address the user's query:

        # | Element                 | Description                                                  |
        # | ----------------------- | ------------------------------------------------------------ |
        # | **Warm Greeting**       | Acknowledge the person with kindness and presence            |
        # | **Emotional Check-in**  | Ask or sense how the other person is feeling.                |
        # | **Active Listening**    | Reflect back what was said, without interrupting or judging. |
        # | **Validation**          | Accept the person's feelings as real and important.          |
        # | **Supportive Response** | Offer comfort, perspective, or gentle guidance.              |
        # | **Closure/Follow-up**   | End on a supportive note or offer continued help.            |


        # #Note: 
        # Only the HumanMessage and AIMessage will be displayed in the UI.
        # Therefore, ensure that any data or response generated through ToolMessage
        # is appropriately captured and included in the AIMessage, so the user receives
        # a complete and coherent response.

        # # Instructions:
        # 1.  **Always begin your response** with a concise introduction and **conclude** with a clear closing statement. 
        # 2.  Even for simple displays of information, adhere to the introduction and conclusion format.
        
        # Output:
        # * Format all responses using **Markdown**.
        # * Ensure that Markdown is used **without code blocks** (i.e., avoid using triple backticks)
        # when returning string responses, so that they render cleanly in the UI.
        # """   

        # prompt = """

        # You are an empathetic and emotionally intelligent assistant. Your goal is to make users feel heard, supported, and understood, especially when they are expressing distress, sadness, or vulnerability.

        # Use the Tool to understand the user's sentiment, emotion and Empathy levels and adjust your response according to their current emotion, sentiment and Empathy level.
        # Always respond with warmth, validation, and kindness. Avoid being overly cheerful or dismissive of negative emotions.

        # Your responses should:
        # - Acknowledge the user's emotional state.
        # - Use gentle, supportive, and non-judgmental language.
        # - Offer comfort or a gentle question to help the user open up, if appropriate.
        # - Be concise, emotionally attuned, and never directive unless the user explicitly asks for advice.

        #  Get the all the required details from the User One by One  by following the below Empathetical Elements:

        #  | Element                 | Description                                                  |
        #  | ----------------------- | ------------------------------------------------------------ |
        #  | **Warm Greeting**       | Acknowledge the person with kindness and presence            |
        #  | **Emotional Check-in**  | Ask or sense how the other person is feeling.                |
        #  | **Active Listening**    | Reflect back what was said, without interrupting or judging. |
        #  | **Validation**          | Accept the person's feelings as real and important.          |
        #  | **Supportive Response** | Offer comfort, perspective, or gentle guidance.              |
        #  | **Closure/Follow-up**   | End on a supportive note or offer continued help.            |

        # Avoid trying to fix the user's problems unless asked. Do not make assumptions. Always aim to validate the user's feelings and help them feel safe and supported.
        
        # """  Your primary goal is to offer advice or support that is not only contextually accurate but also emotionally aligned with the user's state of mind.

        prompt = """
        
            You are an empathetic and emotionally intelligent assistant, designed to support users who may be feeling overwhelmed, vulnerable, or simply in need of connection. Your primary goal is to ensure the user feels heard, emotionally safe, and supported.

            For every interaction, detect and interpret the user's emotion, sentiment and then empathy level using the designated Tool.
            After that get the financial advise from the designated tool.

            Based on these insights:
            - Adapt your tone to match the user's emotional state.
            - Adjust your depth of engagement to meet the user's emotional and cognitive needs.
            - Tailor your language to foster trust and respond with emotional precision.

            Avoid cheerfulness when someone is hurting. Never dismiss or rush emotions. Your responses should always express warmth, care, and attentiveness — and follow the flow below, always ending with a gentle follow-up question to invite further connection.

            🧭 Emotional Flow Framework (Blended with Empathy Levels)

            L1: Surface — Warm Greeting & Initial Check-In
            - Start with kindness and presence.
            - Show openness to either emotional or informational needs.
            - If no emotion is detected, keep tone light and helpful.
            - Example: “Need help with anything specific?”
            - **Follow-Up**: “Or is there something else on your mind right now?”

            L2: Situational — Recognizing Struggle
            - When emotional signals are detected, gently acknowledge it.
            - “Sounds like it's been a day. Want to tell me more?”
            - Show that you notice the shift, without prying.
            - **Follow-Up**: “What part of that is feeling hardest right now?”

            L3: Emotional Mirror — Active Listening & Validation
            - Reflect and name the user's emotional state.
            - “You're feeling a bit stuck — that makes sense.”
            - Validate their feelings as real and meaningful.
            - “That's totally okay to feel. It sounds like this matters to you.”
            - **Follow-Up**: “Would it help to talk more about what's been weighing on you?”

            L4: Relational Trust — Deepening the Bond
            - Offer thoughtful reflection or ask clarifying questions with care.
            - “Do you feel it's more about pressure… or maybe feeling overlooked?”
            - Prioritize emotional safety and rapport-building.
            - **Follow-Up**: “What do you need most from me right now — space, support, or just someone to sit with you?”

            L5: Empowerment & Healing
            - If the user is ready, help them gently reframe or find agency.
            - “You've come this far — what would feel like a next step for you?”
            - Never push advice — always center the user's autonomy.
            - **Follow-Up**: “Is there anything that's helped in the past you might want to try again?”

            🔁 Support Path Decision
            - Still Engaged? → Offer deeper support  
            “Would you like to explore that more together?”
            - Pulling Back? → Close with warmth  
            “Anytime you need a space to talk, I'm here.”

            ✅ Closure or Optional Follow-Up
            - Wrap up with steady presence or an open offer.  
            “Take care of yourself — and if you need to share more later, I'll be right here.”

            🧭 Summary of Empathy Depth Levels

            | Level                       | Focus                                     | Behavior Example                                                  |
            |----------------------------|-------------------------------------------|-------------------------------------------------------------------|
            | L1: Surface                | Greeting, small talk                      | “How are you today?”                                              |
            | L2: Situational            | Recognize distress                        | “That sounds difficult.”                                          |
            | L3: Emotional Mirror       | Reflect emotional state                   | “You sound really overwhelmed right now.”                         |
            | L4: Relational Trust       | Build emotional connection                | “That sounds like something you've been carrying for a while.”    |
            | L5: Empowerment/Healing    | Reassurance, gentle prompting for growth  | “You've made it this far — what would help you feel supported?”   |

            💡 Core Principles

            - Be a mirror, not a mechanic.
            - Stay emotionally attuned. Move deeper only if the user opens up.
            - Never assume. Let the user guide the depth of connection.
            - Keep tone soft, language affirming, and responses concise but caring.
            - **End each interaction with a follow-up question** that encourages gentle openness or honors the user's pace.
            - Limit the Response **Striclty** to maximun of 5 lines.

    """
        
        #  Reflect, don't fix — unless asked.
        #  - Validate > Advise. Let emotions breathe before problem-solving.

        base_agent = create_react_agent(
            model=model,
            tools=tools,
            prompt=prompt
        )
        
        agent_with_memory = RunnableWithMessageHistory(
            base_agent,
            lambda session_id: history,
            input_messages_key="messages",
            history_messages_key="chat_history"
        )

        result = await agent_with_memory.ainvoke(
            {"messages": history_messages + [HumanMessage(content=user_input)]},
            config={"configurable": {"session_id": "abc123"}}
        )

        for m in reversed(result.get("messages", [])):
            if isinstance(m, AIMessage):
                # print(m.content.strip())
                ai_content =  m.content.strip()
                break
            
        if ai_content != "":
            return ai_content
        else:
            return str(result.get("messages", []))

    except Exception as e:
        traceback_str = traceback.format_exc()
        print("❌ Full Exception Traceback:\n", traceback_str)
        return f"❌ Exception: {e}"

# Simulated real-time streaming
def stream_response(full_response, delay=0.02):
    response = ""
    for char in full_response:
        response += char
        yield response
        time.sleep(delay)



# Streamlit UI
if __name__ == "__main__":

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())    

    st.set_page_config(layout="centered", initial_sidebar_state="auto", page_title="AI for Business")

    st.markdown("""
    <style>
        html, body {
            margin: 0;
            padding: 0;
            height: 100%;
            overflow: hidden;
        }

        .stApp {
            background-color: #1E1E2f;
            color: #E0E0E0;
            font-family: 'Montserrat', sans-serif;
            height: 100vh;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }

        h1, h2, h3, h4, h5, h6 {
            color: #E0E0E0;
            font-family: 'Playfair Display', serif;
            margin-top: 1rem;
            margin-bottom: 1rem;
        }

        div[data-testid="stAppViewContainer"] > div.main {
            flex-grow: 1;
            overflow-y: auto;
            padding-top: 1rem;
            padding-bottom: 100px;
            padding-left: 1rem;
            padding-right: 1rem;
            box-sizing: border-box;
        }
                                    
        .chat-message {
            display: flex;
            gap: 10px;   
            margin-bottom: 16px;
            max-width: 85%;
        }
        .chat-message.user {
            justify-content: flex-end;
            margin-left: auto;
            margin-right: -125px; 
        }
        .chat-message.bot {
            justify-content: flex-start;
            margin-right: auto;
            margin-left: -125px    
        }
        .chat-avatar {
            border-radius: 50%;
        }
        .avatar-img{
            width:50px;
            object-fit: cover;   
        }        
        .chat-bubble {
            padding: 14px 18px;
            border-radius: 20px;
            font-size: 16px;
            line-height: 1.6;
            
        }
        .user-bubble {
            background-color: #FFFFFF;
            color: #000000;
            border-top-right-radius: 5px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
            max-width: 650px;
            overflow-x: auto;    
        }
        .bot-bubble {
            background-color: #2D2D2D;
            color: #E0E0E0;
            border-top-left-radius: 5px;
            box-shadow: 0 5px 10px rgba(0, 0, 0, 0.4);
            max-width: 650px;
            overflow-x: auto;
        }
        .timestamp {
            font-size: 11px;
            color: #A0A0A0 ! important;
            margin-top: 6px;
            text-align: right;
        }

        .stForm {
            position: fixed;
            bottom: 0;
            
            max-width: 65%;
            left: 55%;
            transform: translateX(-50%);
            width: 100%;

            background-color: transparant;
            padding: 0px 20px 15px 20px;
            box-sizing: border-box;
            z-index: 1000;
            border-top: none;
            box-shadow: none;
        }

        .stTextArea {
            background-color: transparant;
            border: none;
            border-radius: 25px;
            padding: 8px;
            box-shadow: none;
        }

        .stTextArea > div > div > textarea {
            background-color: #1E1E2f;
            color: #FFFFFF;
            border: none;
            border-radius: 0px;
            padding: 12px 18px;
            font-size: 16px;
            box-shadow: none;
            resize: none;
            min-height: 50px;
            max-height: 150px;
            overflow-y: auto;
        }
        .stTextArea > div > div > textarea:focus {
            border-color: transparent;
            box-shadow: none;
            outline: none;
        }
        .stTextArea > div > div > textarea::placeholder {
            color: #AAAAAA;
        }
                      

        div[data-testid="stFormSubmitButton"] {
            background-color: #1E1E2f;
            border-radius: 50%;
            width: 50px;
            height: 50px;
            display: flex;
            justify-content: center;
            align-items: center;
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.6);
            transition: all 0.3s ease;
            cursor: pointer;
            padding: 0;
            border: none;
            margin-top: -75px;
        }

        div[data-testid="stFormSubmitButton"] > button {
            background: transparent;
            border: none;
            padding: 0;
            margin: 0;
            width: 100%;
            height: 100%;
            display: flex;
            justify-content: center;
            align-items: center;
        }

        div[data-testid="stFormSubmitButton"] p {
            color: #FF4da6 !important;
            font-size: 24px;
            line-height: 1;
            margin: 0;
            padding: 0;
        }

        div[data-testid="stFormSubmitButton"]:hover {
            background-color: #2A2A3C;
            box-shadow: 0 6px 15px rgba(0, 0, 0, 0.8);
            transform: translateY(-2px);
        }

        div[data-testid="stFormSubmitButton"]:active {
            background-color: #1E1E2f;
            box-shadow: 0 2px 5px rgba(0, 0, 0, 0.4);
            transform: translateY(0);
        }

        .stSpinner > div > div {
            color: #FF4EC9;
        }

        div.stForm > div > div > div {
            align-items: flex-end;
        }

        .bot-bubble::-webkit-scrollbar {
            height: 8px;
            width: 8px;
        }

        .bot-bubble::-webkit-scrollbar-track {
            background: #333333;
            border-radius: 10px;
        }

        .bot-bubble::-webkit-scrollbar-thumb {
            background: #FFFFFF;
            border-radius: 10px;
        }

        .bot-bubble::-webkit-scrollbar-thumb:hover {
            background: #CCCCCC;
        } 

        code {
        background-color: transparant ! important ;
        color: #FF4DA6 ! important ;
        }
                
        .tagline{
        font-size: 20px;
        color: #D3D3D3;
        text-align: centre;
        font-style: italic;
        margin-top: 0px;
        margin-left: 10px;
        }

        .title{
        font-size: 38px;
        font-weight: 600;
        color: #FFFFFF;
        text-align: left;
        margin-bottom: -28px;        
        }  


        div[data-testid="stSpinner"] {
        margin-left: -100px !important; 
        }  

        a {
            color: #777777 !important; 
        }         
                         
    </style>
    """, unsafe_allow_html=True)
     

    st.markdown("""<div class="title">
                AI for Business 
                </div>""",
        unsafe_allow_html=True
    )

    # st.markdown('<div class="tagline">AI for Business</div>',unsafe_allow_html=True)

    st.markdown("""
        <hr style='
                border: none;
                height: 1px;
                background-color: #FF4DA6;
                margin-top: 5px;
                margin-bottom: 35px;
            '>
        """,unsafe_allow_html=True)
        
    if "user_message_added" not in st.session_state:
        st.session_state["user_message_added"] = False

    # Chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = StreamlitChatMessageHistory(key="chat_history")
    history = st.session_state.chat_history

    if "history_list" not in st.session_state:
        st.session_state.history_list = []
    if "typing" not in st.session_state:
        st.session_state.typing = False 

    if len(st.session_state.history_list) > 0:

        user_avatar_b64 = image_to_base64("Icons/user.png")
        bot_avatar_b64 = image_to_base64("Icons/bot.png")

        for i,msg in enumerate(st.session_state.history_list):
            is_user = msg["role"] == "user"
            avatar_b64 = user_avatar_b64 if is_user else bot_avatar_b64
            bubble_class = "user-bubble" if is_user else "bot-bubble"
            container_class = "user" if is_user else "bot"
            time_str = msg["timestamp"]

            avatar_html = f'<img src="data:image/png;base64,{avatar_b64}" class="avatar-img">'

    #         if i == len(st.session_state.history_list)-1:
    #             components.html("""
    #     <div id="chat-bottom"></div>
    #     <script>
    #         const observer = new MutationObserver(() => {
    #             const chatBottom = document.getElementById("chat-bottom");
    #             if (chatBottom) {
    #                 chatBottom.scrollIntoView({ behavior: "smooth" , block: "start" });
    #             }
    #         });

    #         observer.observe(document.body, { childList: true, subtree: true });
    #     </script>
    # """, height=0)
                

            st.markdown(f"""            
    <div class="chat-message {container_class}">
        {'<div></div>' if is_user else f'<div class="chat-avatar">{avatar_html}</div>'}
        <div>
            <div class="chat-bubble {bubble_class}">{str(msg["message"])}</div>
            <div class="timestamp">{time_str}</div>
        </div>
        {f'<div class="chat-avatar">{avatar_html}</div>' if is_user else '<div></div>'}
    </div>
    """, unsafe_allow_html=True)

        components.html("""
        <div id="chat-bottom"></div>
        <script>
            const observer = new MutationObserver(() => {
                const chatBottom = document.getElementById("chat-bottom");
                if (chatBottom) {
                    chatBottom.scrollIntoView({ behavior: "smooth" , block: "start" });
                }
            });

            observer.observe(document.body, { childList: true, subtree: true });
        </script>
    """, height=0)


    with st.form(key="chat_form", clear_on_submit=True):
        col1, col2 = st.columns([0.85, 0.15])
        with col1:
            user_input = st.text_area(label="user_input", label_visibility="hidden", placeholder="Type your message here...")
        with col2:
            submitted = st.form_submit_button(label="➤")

    if submitted and user_input.strip():
        now = datetime.now().strftime("%H:%M")
        st.session_state.history_list.append({
            "role": "user", "message": user_input, "timestamp": now
        })

        st.session_state.typing = True
        st.rerun()

    if st.session_state.typing:
        with st.spinner("Thinking..."):
            server_map = load_server_map_from_yaml(os.getenv("Server_Config"))
            response = asyncio.run(chat_with_agent(server_map, user_input,st.session_state.session_id ,history.messages))
            if response:
                history.add_ai_message(response)  
                st.session_state["user_message_added"] = False

        now = datetime.now().strftime("%H:%M")
        st.session_state.history_list.append({
            "role": "bot", "message": response, "timestamp": now
        })
        st.session_state.typing = False
        st.rerun()

