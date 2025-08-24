import chainlit as cl
import os
import logging
from typing import Dict, Union, List
from dotenv import load_dotenv, find_dotenv
from agents import Agent, Runner, function_tool, AsyncOpenAI, OpenAIChatCompletionsModel, RunConfig, TResponseInputItem

# Configure logging
logging.basicConfig(
    filename='hotel_assistant.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Load environment variables
load_dotenv(find_dotenv())
gemini_api_key = os.getenv("GEMINI_API_KEY")

# Simulated hotel database
HOTEL_DATABASE = {
    "sunshine": {
        "name": "Hotel Sunshine",
        "location": "Miami, FL",
        "amenities": ["Pool", "Spa", "Free Wi-Fi"],
        "availability": {"2025-09-01": 10, "2025-09-02": 8},
        "price_per_night": 150
    },
    "moonlight": {
        "name": "Hotel Moonlight",
        "location": "Seattle, WA",
        "amenities": ["Gym", "Restaurant", "Pet-Friendly"],
        "availability": {"2025-09-01": 5, "2025-09-02": 3},
        "price_per_night": 120
    },
    "starlight": {
        "name": "Hotel Starlight",
        "location": "New York, NY",
        "amenities": ["Bar", "Conference Room", "Free Breakfast"],
        "availability": {"2025-09-01": 15, "2025-09-02": 12},
        "price_per_night": 200
    }
}

# Step 1: Provider and Model Setup (Using Gemini API)
provider = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai"
)
model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=provider
)
run_config = RunConfig(
    model=model,
    model_provider=provider,
    tracing_disabled=True,
    model_settings={
        "temperature": 0.7,
        "max_tokens": 1000,
        "tool_choice": "auto"
    }
)

# Step 2: Function Tool for Hotel Details
@function_tool
async def get_hotel_details(hotel_name: str, date: str = None):
    """Fetch details for a specified hotel, optionally for a specific date."""
    def is_enabled(query: str) -> bool:
        return any(hotel in query.lower() for hotel in HOTEL_DATABASE.keys())
    
    async def error_function(error: Exception) -> str:
        logging.error(f"Error fetching hotel details for {hotel_name}: {str(error)}")
        return f"Sorry, I couldn't find information for {hotel_name}. Please check the hotel name and try again."
    
    logging.info(f"Fetching details for hotel: {hotel_name}, date: {date}")
    hotel_key = next((key for key in HOTEL_DATABASE if key in hotel_name.lower()), None)
    if hotel_key:
        hotel = HOTEL_DATABASE[hotel_key]
        details = (
            f"Hotel: {hotel['name']}\n"
            f"Location: {hotel['location']}\n"
            f"Amenities: {', '.join(hotel['amenities'])}\n"
            f"Price per night: ${hotel['price_per_night']}"
        )
        if date and date in hotel['availability']:
            details += f"\nAvailability on {date}: {hotel['availability'][date]} rooms"
        elif date:
            details += f"\nNo availability data for {date}"
        return details
    raise ValueError(f"Hotel {hotel_name} not found")

# Step 3: Dynamic Instructions Function
def generate_dynamic_instructions(context: Dict) -> str:
    """Generate dynamic instructions based on user query and context."""
    query = context.get("query", "").lower()
    history = context.get("history", [])
    hotel_name = None
    
    # Check query for hotel names
    for key in HOTEL_DATABASE:
        if key in query:
            hotel_name = HOTEL_DATABASE[key]["name"]
            break
    
    # Check history for hotel context
    if not hotel_name:
        for msg in reversed(history):
            if msg["role"] == "user":
                for key in HOTEL_DATABASE:
                    if key in msg["content"].lower():
                        hotel_name = HOTEL_DATABASE[key]["name"]
                        break
                if hotel_name:
                    break
    
    if hotel_name:
        instructions = f"""You are a hotel assistant for {hotel_name}. Provide information or assist with bookings for this hotel using the get_hotel_details tool. For example:
        - For availability queries, use the tool with the specified date.
        - For general info (location, amenities), use the tool without a date.
        If the query is unrelated to {hotel_name}, politely redirect to ask about this hotel."""
    else:
        instructions = """You are a hotel assistant managing multiple hotels (Sunshine, Moonlight, Starlight). Identify the hotel from the query or context and use get_hotel_details to provide information or assist with bookings. If no hotel is specified, ask the user to clarify which hotel they mean."""
    
    logging.info(f"Generated instructions: {instructions}")
    return instructions

# Step 4: Hotel Assistant Agent
hotel_agent = Agent(
    instructions=generate_dynamic_instructions,
    name="HotelAssistant",
    tools=[get_hotel_details]
)

# Step 5: Chainlit Handlers
@cl.on_chat_start
async def handle_chat_start():
    cl.user_session.set("history", [])
    await cl.Message(content="Hello! I'm your Hotel Assistant for Sunshine, Moonlight, and Starlight hotels. Ask about hotel details or availability (e.g., 'Sunshine availability on 2025-09-01').").send()

@cl.on_message
async def handle_message(message: cl.Message):
    history = cl.user_session.get("history")
    history.append({"role": "user", "content": message.content})
    
    try:
        # Pass query and history to dynamic instructions
        context = {"query": message.content, "history": history}
        result = await Runner.run(hotel_agent, input=history, context=context, run_config=run_config)
        response = result.final_output
        logging.info(f"Agent response: {response}")
    except Exception as e:
        logging.error(f"Error processing query '{message.content}': {str(e)}")
        response = f"Sorry, I couldn't process your request: {str(e)}"
    
    history.append({"role": "assistant", "content": response})
    cl.user_session.set("history", history)
    await cl.Message(content=response).send()