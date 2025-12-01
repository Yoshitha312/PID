import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

class LLMClient:
    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY")
      
        try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel('gemini-2.5-flash')
                self.use_mock = False
        except Exception:
                self.use_mock = True
    
    def get_response(self, prompt: str) -> str:
        """Get response from Gemini API or mock fallback"""
        try:
            # Use real Gemini API
            response = self.model.generate_content(prompt)
            return response.text
            
        except Exception:
            return self.get_mock_response(prompt)
    
    