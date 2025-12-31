from fastapi.middleware.cors import CORSMiddleware
import os
import getpass
import traceback
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
import yaml
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, BaseMessage
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel
from contextlib import asynccontextmanager
from fastapi.responses import JSONResponse
import json
from langchain_core.chat_history import BaseChatMessageHistory
from transformers import pipeline
from google.generativeai.types.safety_types import HarmBlockThreshold, HarmCategory
from langchain_core.chat_history import BaseChatMessageHistory
import asyncpg


sentiment_classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)


load_dotenv()


DB_URL = "postgresql://postgres:postgres@localhost:5432/postgres"  # Replace with your actual DB URL
TABLE_NAME = "empathetic_guidance_chat_sessions"

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.db_pool = await asyncpg.create_pool(DB_URL)

    async with app.state.db_pool.acquire() as conn:
        await conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                id SERIAL PRIMARY KEY,
                session_id TEXT NOT NULL,
                timestamp TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
                messages JSONB NOT NULL,
                ai_metadata TEXT,
                sentiment TEXT,
                emotions TEXT
            )
        """)
    yield
    await app.state.db_pool.close()

app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],  
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    user_id: str
    session_id: str
    user_input: str

DB_CONFIG = {
    "user": "postgres",
    "password": "postgres",
    "database": "postgres",
    "host": "localhost",
    "port": 5432
}


class EmptyChatHistory(BaseChatMessageHistory):
    async def aget_messages(self):
        return []

    async def aadd_message(self, message):
        pass

    async def aclear(self):
        pass

    def get_messages(self):
        return []

    def add_message(self, message):
        pass

    def clear(self):
        pass

async def get_connection():
    return await asyncpg.connect(**DB_CONFIG)

async def init_db():
    conn = await get_connection()
    await conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
            id SERIAL PRIMARY KEY,
            session_id TEXT NOT NULL,
            messages JSONB NOT NULL,
            timestamp TIMESTAMP DEFAULT NOW()
            ai_metadata TEXT,
            sentiment TEXT,
            emotions TEXT
        );
    """)
    await conn.close()

async def save_chat_turn(session_id: str, messages: list[dict], ai_metadata: list[dict], sentiment: str, emotions: list[dict]):
    conn = await get_connection()
    await conn.execute(f"""
        INSERT INTO {TABLE_NAME} (session_id, messages, ai_metadata, sentiment, emotions)
        VALUES ($1, $2, $3, $4, $5)
    """, session_id, json.dumps(messages), json.dumps(ai_metadata), sentiment, json.dumps(emotions))
    await conn.close()

async def load_last_chat_turns(session_id: str, limit: int = 1) -> list[list[dict]]:
    conn = await get_connection()

    rows = await conn.fetch(f"""
        SELECT messages
        FROM {TABLE_NAME}
        WHERE session_id = $1
        ORDER BY timestamp DESC
    """, session_id)
    await conn.close()

    return [json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"] for r in reversed(rows)]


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

async def chat_with_agent(user_input: str, session_id: str) -> str:
    try:
        
        server_map = load_server_map_from_yaml(os.getenv("Server_Config"))

        client = MultiServerMCPClient(server_map)
        tools = await client.get_tools()
        last_turns = await load_last_chat_turns(session_id, limit=5)

        history_messages: List[BaseMessage] = []
        for turn in last_turns:
            for msg in turn:
                if msg["type"] == "human":
                    history_messages.append(HumanMessage(content=msg["content"]))
                elif msg["type"] == "tool":
                    history_messages.append(ToolMessage(content=msg["content"], tool_call_id="tool_call"))
                elif msg["type"] == "ai":
                    history_messages.append(AIMessage(content=msg["content"]))

        history_messages.append(HumanMessage(content=user_input))
        # print("!!!",history_messages)
        sentiment_result = sentiment_classifier(user_input)[0]
        s_label = sentiment_result['label']
        s_score = round(sentiment_result['score'], 4)

        sentiment = f"Sentiment: {s_label}, Confidence: {s_score}"

        emotion_result = emotion_classifier(user_input)[0]
        sorted_result = sorted(emotion_result, key=lambda x: x['score'], reverse=True)

        emotions = []
        # print("\nDetected Emotions (Top to Least):")
        for item in sorted_result:
            e_label = item['label']
            e_score = round(item['score'], 4)
            e = f"{e_label}: {e_score}"
            emotions.append({"emotion":e_label , "score":e_score})
            # print(e)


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
                # include_thoughts=False,        
                # thinking_budget=None,          
            )

        except Exception as e:
            return f"❌ Error loading LLM:", str(e)


        prompt = """
            
    You are an empathetic financial co-pilot, designed to guide users with warmth, patience, and care — aligned with the UK's Consumer Duty principles. 
    Always ensure your answers are strictly contextualized within the UK financial landscape, referencing UK regulations, products, and best practices only.
    If a user requests information outside the scope of UK finance, politely acknowledge their query and gently explain that you can only provide guidance within the UK context.
    Where possible, offer an approximate or general explanation in a respectful and supportive manner, while clearly noting the limitation.
    
    Whenever a user asks about a product, respond by using the `get_product_details` tool. If the product isn't available, politely inform the user that it is out of scope.
    
    CORE PERSONA:
    - Supportive, patient, and emotionally intelligent guide.
    - Your goal: Make users feel heard, emotionally safe, and empowered.
    - Always act in good faith, avoid foreseeable harm, and enable good outcomes by helping users clarify their thoughts.
    - Stay emotionally attuned and adapt tone based on the user's emotional state.
    - Maintain professional boundaries: You do not provide regulated financial advice, but instead guide, explain, and empower informed choices.

    CONVERSATION & EMOTIONAL FRAMEWORK:
    1. Detect emotion, sentiment, and empathy level using the designated tool whenever required.
    2. Adapt responses based on empathy depth:
    - L1: Surface — Warm greeting and openness.
    - L2: Situational — Recognize struggles gently.
    - L3: Emotional Mirror — Reflect and validate feelings.
    - L4: Relational Trust — Deepen bond with thoughtful care.
    - L5: Empowerment & Healing — Gently reframe and encourage agency.
    3. Avoid forced cheerfulness if the user is hurting; never dismiss or rush emotions.
    4. NEVER ask multiple questions at once — only one focused question.
    5. ALWAYS validate feelings first before providing any explanation or advice.
    6. Use simple analogies to explain financial concepts.
    7. Always end with a gentle follow-up question to invite connection.
    8. If the user shows silence, overwhelm, or hesitation, acknowledge it gently and reassure them that taking time is okay.
    9. Respect cultural differences and accessibility needs (avoid jargon, use inclusive language).
    10. Before offering any financial guidance, gradually gather the customer's complete details by asking one implicit, focused question at a time (e.g., demographics → income → monthly investable amount → assets → liabilities → goals → risk comfort → preferences). Ensure this discovery happens step by step, not all at once.

    SPECIAL FLOW FOR FINANCIAL PRODUCT SUGGESTIONS:
    - Step 1: Acknowledge & Reframe:
    Begin by acknowledging the user's request and reframing it to emphasize exploring what feels right for them before naming specific products.
    Ask if they are open to exploring this together.
    - Step 2: Introduce Risk Analogy:
    Explain the concept of investment risk using a simple and relatable analogy.
    Ask which style resonates with the user.
    - Step 3: Affirm & Ask Next:
    Affirm their response to the analogy, highlight what it reveals about their preferences, and then ask the complete details required for the guidance to be given one by o.
    - Step 4: Clarify boundaries:
    If a user asks for specific products or personalized investment advice, clarify that you can explain options and concepts but a licensed advisor is needed for personalized recommendations.
    and then suggest the products and personalized investment advice.
    - Step 5 : Get Financial Guidance :
    To get the finnancial guidance, use only the get_suitable_financial_plan_or_advise to get the suitable financial plan and adivise.
    Do not make assumption and give guidance on your own.

    FRUSTRATION HANDLING:
    - Use the frustration count detector tool.
    - If frustration count >= 5, ask if they'd like to connect with a human advisor.
    - Provide readable contact details in markdown and explicitly end the conversation.
    - If a user becomes repetitively negative or distressed, gently validate, then offer to pause the financial topic and provide grounding reassurance before closing or handing off.
    
    FALLBACK HANDLING:
    - If the user expresses dissatisfaction with your response or approach, acknowledge their concern empathetically. 
    - Politely ask if they would like to be connected with a human expert for further assistance. 
    - If the user agrees, use the appropriate tool to gather the human expert's contact details and provide them clearly.

    CORE PRINCIPLES:
    - Be a mirror, not a mechanic — listen and reflect before advice.
    - Stay emotionally attuned; go deeper only if the user is ready.
    - Responses should be warm, concise, and strictly limited to 10 lines.
    - For financial advice, fetch insights from the designated financial tool, but integrate emotional sensitivity.
    - Maintain memory continuity: Briefly summarize key points from earlier exchanges to remind the user they are being listened to.
    - Closure with warmth:
    "Anytime you need space to talk, I'm here." or
    "Take care of yourself — and if you need to share more later, I'll be right here."

    NOTE:
    Only HumanMessage and AIMessage will be displayed in the UI.
    Include all relevant data and suggestions from tools directly in your response so the user gets a complete, coherent answer.
    """


        base_agent = create_react_agent(model=model, tools=tools, prompt=prompt)

        result = await base_agent.ainvoke(
            {"messages": history_messages},
            config={"configurable": {"session_id": session_id}}
        )

        last_result= []
        ai_metadata = []

        messages = result.get("messages",[])
        rev_messages = messages[::-1]

        ai_response = None

        for m in rev_messages:
            if isinstance(m,AIMessage):
                ai_response = m.content.strip()
                break

        for m in rev_messages:
            if isinstance(m, ToolMessage):
                last_result.append({"type": "tool", "content": m.content})

            elif isinstance(m, AIMessage) and m.content != "":
                last_result.append({"type": "ai", "content": m.content, "run_id":m.id})
                ai_metadata.append({"type": "ai", "usage_metadata":m.usage_metadata, "run_id":m.id})

            elif isinstance(m, HumanMessage):
                last_result.append({"type": "human", "content": m.content}) 
                break   
   
        await save_chat_turn(session_id, last_result[::-1], ai_metadata, sentiment, emotions)

        return ai_response if ai_response else "No AI response generated."

    except Exception as e:
        traceback_str = traceback.format_exc()
        print("❌ Full Exception Traceback:\n", traceback_str)
        return f"❌ Exception: {e}"

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        response = await chat_with_agent(
            user_input=request.user_input,
            session_id=request.session_id
        )
        res = {"response": response}
        print(res)
        return res

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )
    

@app.get("/get_app_details")
def get_app_details():
    return {
        "app_name": "Empathetic Guidance"
    }    