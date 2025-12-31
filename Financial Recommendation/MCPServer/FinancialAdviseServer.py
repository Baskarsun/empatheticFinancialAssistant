from mcp.server.fastmcp import FastMCP
from transformers import pipeline
import json
import time
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline, AutoConfig
from transformers import AutoModelForSequenceClassification
import numpy as np
from scipy.special import softmax
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from transformers import logging
from docling.document_converter import DocumentConverter
import xml.etree.ElementTree as ET
import os
from openpyxl import load_workbook

logging.set_verbosity_error()

load_dotenv()

model = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
        )

mcp = FastMCP("Empathy Utils", port = 8010, host = "127.0.0.1")

def read_file(filepath):
    """
    Reads and returns content from .txt, .csv, .json, .docx, .pdf, .md ,.pptx ,.xlsx ,.mp4 ,or .xml local files based on file extension.
    """
    try:
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        _, ext = os.path.splitext(filepath)
        ext = ext.lower()

        if ext == '.txt':
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()

        elif ext == ".csv":
            with open(filepath,'r', encoding='utf-8') as f:
                data = f.read()

            data += "\n <End of Statement>"   
            return data 

        elif ext == '.json':
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)

        elif ext == '.docx':
            converter = DocumentConverter()
            result = converter.convert(filepath)
            return result.document.export_to_markdown()

        elif ext == '.pdf':
            converter = DocumentConverter()
            result = converter.convert(filepath)
            return result.document.export_to_markdown()
        
        elif ext == '.md':
            with open(filepath, 'r', encoding='utf-8') as file:
                content = file.read()

            return content    

        elif ext == '.pptx':
            converter = DocumentConverter()
            result = converter.convert(filepath)
            return result.document.export_to_markdown()

        elif ext == '.xml':
            tree = ET.parse(filepath)
            root = tree.getroot()
            return ET.tostring(root, encoding='unicode')
        
        elif ext == '.xlsx':

            wb = load_workbook(filepath, data_only=True)  
            all_sheets_data = {}

            for sheet_name in wb.sheetnames:
                sheet = wb[sheet_name]
                sheet_data = []

                for row in sheet.iter_rows(values_only=True):
                    sheet_data.append(list(row))

                all_sheets_data[sheet_name] = sheet_data

            return all_sheets_data
        
        else:
            raise ValueError(f"Unsupported file type: {ext}")
    except Exception as e:
        return f"Error: {e}"


def sentiment_classifier(question):
    start_time = time.time()  
    MODEL = f"cardiffnlp/twitter-roberta-base-sentiment-latest"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    config = AutoConfig.from_pretrained(MODEL)
    
    model = AutoModelForSequenceClassification.from_pretrained(MODEL)
    encoded_input = tokenizer(question, return_tensors='pt')
    output = model(**encoded_input)
    scores = output[0][0].detach().numpy()
    scores = softmax(scores)

    ranking = np.argsort(scores)
    ranking = ranking[::-1]
    for i in range(scores.shape[0]):
        l = config.id2label[ranking[i]]
        s = scores[ranking[i]]
        string = f"{i+1} {l} {np.round(float(s), 4)}"
        end_time = time.time()
        print("-"*100)
        print("Sentiment Classification Time Taken: ", end_time-start_time, "s")  
        return string


@mcp.tool(description="Analyzes user input in the form of a sentence to assess the required level of empathy by passing their emotion, sentiment and current empathy level. This calculated empathy level is then used to guide and tailor the tone and content of the system's response for more emotionally intelligent communication.")    
def empathy_level_detector(user_input: str, emotion:str, sentiment:str , current_empathy_level: str):
    try:
        start_time = time.time()  
        senti_model = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0,
        )

        print("*"*80)
        print(f"""
        User's current Emotion : {emotion}
        User's current Sentiment : {sentiment}
        User's current Empathy Level : {current_empathy_level}
        """)
        print("*"*80)

        sentiment_prompt_system = f"""

        You are an expert in communication and empathy analysis. Your task is to determine the appropriate empathy level a response **should** express when replying to a given user input, based on the following empathy scale:

        Empathy Levels (Evolution Scale):

        - L1 - Basic Courtesy: Friendly tone and surface politeness; minimal emotional engagement.  
        - L2 - Context Recognition: Explicit acknowledgment of the person's situation or difficulty with genuine concern.  
        - L3 - Emotional Reflection: Accurately reflects and responds to the person's emotions with care and understanding.  
        - L4 - Relational Depth: Builds trust through vulnerability, emotional presence, and relational safety.  
        - L5 - Transformational Support: Fosters emotional healing, strength, or insight through authentic connection and empowerment.

        Your task:

        1. Analyze the user input below.  
        2. Identify the single appropriate empathy level (L1 to L5) that a response **should** express to effectively engage with this input.  
        3. Provide detailed reasoning that cites specific cues such as tone, emotional content, or situational context to justify your choice.  
        4. At the very end, explicitly output the empathy level in the format:  
        Empathy Level: L#

        User's current Emotion : {emotion}
        User's current Sentiment : {sentiment}
        User's current Empathy Level : {current_empathy_level}
        """

        sentiment_prompt_user = f"""
        User input:  {user_input}
        <END>  
        """
        
        messages = [
            SystemMessage(content=sentiment_prompt_system),
            HumanMessage(content=sentiment_prompt_user),
        ]

        # Invoke the model
        response = senti_model.invoke(messages)

        end_time = time.time()
        print("-"*100)
        print("Empathy Level Time Taken: ", end_time-start_time, "s")  
        print("-"*100)
        print(response.content)
        print("-"*100)

        return response.content
    
    except Exception as e:
        print(f"Error in Empathy Detection : {str(e)}")
        return f"Error in Empathy Detection : {str(e)}"


@mcp.tool(description="Provides suitable Banking Products as Financaial Plan/Advice for the customer by passing their requirement and their profile as context.")
def get_suitable_financial_plan_or_advise(user_profile_summary: str , user_requirement: str):
    start_time = time.time()
    banking_product_file = os.getenv("product_catalogue")
    prompt = f"""

    You are an intelligent and empathetic banking product recommender, designed to analyze financial data and suggest the most suitable products tailored to individual customer needs.

    Your responsibilities:
    1. Review and understand the provided product dataset: {banking_product_file}
    2. Analyze the given customer profile: {user_profile_summary}
    3. Interpret the customer's financial goals and requirements.

    Guidelines for recommendations:
    - Before providing financial guidance, ensure that the customer profile includes **risk level, age, and monthly investment capacity**.  
    - If any of these details are missing, politely ask for the information before proceeding.  
    - Recommend the most relevant banking or investment products, capturing **complete product details** in your response.  
    - Clearly **justify each recommendation** by aligning it with the customer's profile, goals, and preferences.  
    - Highlight key product features such as:
        - Risk level
        - Liquidity
        - Expected returns
        - Suitability
        - Tax implications
        - Minimum investment required  
    - Keep your explanations **concise, relevant, and easy to understand**, regardless of the customer's financial expertise.

    Your ultimate goal is to guide the customer with empathy and clarity, ensuring they feel supported and confident in their financial decisions.


"""

    banking_product_suggestion_agent = create_react_agent(
        model=model,
        tools=[read_file],
        prompt=prompt
    )

    result = banking_product_suggestion_agent.invoke({
        "messages" : HumanMessage(content=user_requirement)
    })

    for m in reversed(result.get("messages", [])):
        if isinstance(m, AIMessage):
            # print(m.content.strip())
            ai_content =  m.content.strip()
            break
    end_time = time.time()

    print("-"*100)
    print(f"Time taken for Getting Suitable Banking Products: {start_time-end_time}s")
    print("-"*100)
    
    print("User Profile: ", user_profile_summary)
    print("User Req: ", user_requirement)

    print("-"*100)
    print("Prompt: ", prompt)

    if ai_content != "":
        print(ai_content)
        print("-"*100)
        return ai_content
    else:
        return str(result.get("messages", []))

@mcp.tool(
    description="Retrieve comprehensive details about all available banking products, including features, eligibility, benefits, and terms. Use this tool whenever product information is required."
)
def get_product_details():
    print("------")
    print("Banking Product Read")
    print("------")
    
    try:
        content = read_file(os.getenv("product_catalogue"))

    except Exception as e:
        print("Error: ", e)
        content = "Error in response"

    return content
    
@mcp.tool(description="Analyzes user input in the form of a sentence and finds the frustration level of the user by passing in emotion, sentiment and current frustration level of the user.")    
def frustration_count_detector(user_input: str, emotion:str, sentiment:str , current_frustration_count: str):
    try:
        start_time = time.time()  
        senti_model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        )

        print("*"*80)
        print(f"""
        User's current Emotion : {emotion}
        User's current Sentiment : {sentiment}
        User's current Frustration Count : {current_frustration_count}
        """)
        print("*"*80)

        sentiment_prompt_system = f"""

        You are an expert in Communication and Frustration level analysis. 

        Your task:

        1. Analyze the user input below.  
        2. Identify whether the user is frustrated or not by analyzing the user input.
        3. Even if the user is slightly frustrated, increase the count current frustration level.
        4. At the very end, explicitly output the current frustration count in the format:  
        Frustration Count: 1,2,3...etc

        User's current Emotion : {emotion}
        User's current Sentiment : {sentiment}
        User's current Frustration count : {current_frustration_count}
        """

        sentiment_prompt_user = f"""
        User input:  {user_input}
        <END>  
        """
        
        messages = [
            SystemMessage(content=sentiment_prompt_system),
            HumanMessage(content=sentiment_prompt_user),
        ]

        # Invoke the model
        response = senti_model.invoke(messages)

        end_time = time.time()
        print("-"*100)
        print("Frustration Level Time Taken: ", end_time-start_time, "s")  
        print("-"*100)
        print(response.content)
        print("-"*100)

        return response.content
    
    except Exception as e:
        print(f"Error in Frustration Detection : {str(e)}")
        return f"Error in Frustration Detection : {str(e)}"



@mcp.tool(description="Gets user input as a sentence and calculates sentiment along with its confidence score")
def sentiment_detector(user_input: str):
    try: 
        sentiment_result = sentiment_classifier(user_input)
        print("-"*100)
        print(sentiment_result)
        print("-"*100)
        return sentiment_result
    except Exception as e:
        print(f"Error in Sentiment Detection : {str(e)}")
        return f"Error in Sentiment Detection : {str(e)}"
    

@mcp.tool(description="Gets user input as a sentence and calculates the emotion along with its score")
def emotion_detector(user_input: str):
    try:
        start_time = time.time()
        emotion_classifier = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None
        )
        emotion_result = emotion_classifier(user_input)[0]
        sorted_result = sorted(emotion_result, key=lambda x: x['score'], reverse=True)

        emotions = []
        for item in sorted_result:
            e_label = item['label']
            e_score = round(item['score'], 4)
            e = f"{e_label}: {e_score}"
            emotions.append({"emotion":e_label , "score":e_score})
    
        end_time = time.time()
        print("-"*100)
        print("Emotion Classification Time Taken: ", end_time -start_time)  
        print("-"*100)
        print(json.dumps(emotions))
        print("-"*100)

        return json.dumps(emotions)
    except Exception as e:
        print(f"Error in Emotion Detection : {str(e)}")
        return f"Error in Emotion Detection : {str(e)}"
    

@mcp.tool(description="Use this tool to get the required details for the user with appropriate human contact when emotional, financial, or personalized support is needed. This includes connecting them with specialists such as financial advisors, emotional well-being counselors, or support officers based on their needs.")
def get_human_contact():
    return """
1. **Sarah Thompson** - Certified Financial Advisor  
   📞 +44 20 7946 0958  
   📧 sarah.thompson@securewealth.co.uk  
   *Specializes in retirement planning, investment strategy, and debt management.*

2. **David Rao** - Senior Financial Counsellor  
   📞 +44 20 7123 4567  
   📧 david.rao@finbalance.org  
   *Experienced in budgeting, crisis financial support, and long-term financial recovery.*

3. **Anita Desai** - Emotional Wellness Counselor  
   📞 +44 20 7812 3344  
   📧 anita.desai@mindspace.org.uk  
   *Provides support for anxiety, financial stress, and decision-making overwhelm.*

4. **Rachel Ng** - Client Relationship Manager, Guardian Bank  
   📞 +44 20 7458 0012  
   📧 rachel.ng@guardianbank.co.uk  
   *Can connect you directly with relevant banking services and escalation teams.*
"""


if __name__ == "__main__":
    mcp.run(transport="sse")
