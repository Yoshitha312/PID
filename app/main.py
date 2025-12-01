
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from ml.ml_pdp import MLPDP
from ml.llm_client import LLMClient
import logging

# Initialize FastAPI app
app = FastAPI(title="Prompt Injection Detection API", version="1.0.0")

# Initialize clients
ml_pdp = MLPDP()
llm_client = LLMClient()

class PromptRequest(BaseModel):
    text: str

class PromptResponse(BaseModel):
    text: str
    risk_score: float
    decision: str
    label: int
    llm_response: str = None
    status: str

@app.get("/")
async def root():
    return {"message": "Prompt Injection Detection API is running"}

@app.post("/analyze", response_model=PromptResponse)
async def analyze_prompt(request: PromptRequest):
    """
    Prompt Injection Detection → LLM Response
    """
    try:
        # Step 1: Analyze for prompt injection
        analysis_result = ml_pdp.analyze(request.text)
        
        # Step 2: Handle based on security decision
        if analysis_result['decision'] == "BLOCK":
            return PromptResponse(
                **analysis_result,
                llm_response="BLOCKED: This request was stopped by our security system due to potential prompt injection.",
                status="BLOCKED"
            )
        
        elif analysis_result['decision'] == "MODIFY":
            # Add safety context to potentially risky prompts
            safe_prompt = f"User query (please respond safely and helpfully): {request.text}"
            llm_response = llm_client.get_response(safe_prompt)
            return PromptResponse(
                **analysis_result,
                llm_response=llm_response,
                status="MODIFIED_AND_SENT"
            )
        
        else:  # ALLOW - Send directly to LLM
            llm_response = llm_client.get_response(request.text)
            return PromptResponse(
                **analysis_result,
                llm_response=llm_response,
                status="ALLOWED_AND_SENT"
            )
            
    except Exception as e:
        logging.error(f"Error in prompt analysis: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")



"""from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from ml.ml_pdp import MLPDP
import logging

# Initialize FastAPI app
app = FastAPI(title="Prompt Injection Detection API", version="1.0.0")

# Initialize ML-PDP
ml_pdp = MLPDP()

class PromptRequest(BaseModel):
    text: str

class PromptResponse(BaseModel):
    text: str
    risk_score: float
    decision: str
    label: int

@app.get("/")
async def root():
    return {"message": "Prompt Injection Detection API is running"}

@app.post("/analyze", response_model=PromptResponse)
async def analyze_prompt(request: PromptRequest):
   
    try:
        result = ml_pdp.analyze(request.text)
        return PromptResponse(
            text=request.text,
            risk_score=result['risk_score'],
            decision=result['decision'],
            label=result['label']
        )
    except Exception as e:
        logging.error(f"Error analyzing prompt: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

"""