import google.generativeai as genai

AI_SYSTEM_PROMPT = "You are the HealthAI Consultation System..."

def test_chat():
    genai.configure(api_key="AIzaSyD5ucNcH5ydwGnYP72JV3Z0nEllVIoMRX4")
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=AI_SYSTEM_PROMPT
    )
    
    chat = model.start_chat(history=[])
    try:
        response = chat.send_message("hi", stream=True)
        print("Got response object, iterating...")
        chunks = 0
        for chunk in response:
            chunks += 1
            print("Chunk:", repr(chunk.text))
        print(f"Total chunks: {chunks}")
    except Exception as e:
        print("Error:", e)

if __name__ == "__main__":
    test_chat()
