from fastapi import FastAPI, UploadFile, File
import ollama
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline
import torch
from fastapi import FastAPI, UploadFile, File, Form
from services.ai_engine import AIEngine
from services.tools import ToolRegistry
import shutil
import os

app = FastAPI()
engine = AIEngine()
tools = ToolRegistry()

@app.post("/ask")
async def ask_ai(prompt: str = Form(...), lang: str = Form("hinglish")):
    # Standard chat endpoint
    answer = await engine.chat(prompt)
    return {"status": "success", "answer": answer}

@app.post("/process_media")
async def process_media(
    prompt: str = Form(...), 
    file: UploadFile = File(...)
):
    # Save file locally
    file_path = f"temp_{file.filename}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # Check if PDF or Image
    if file.filename.endswith(".pdf"):
        context = tools.read_pdf(file_path)
        answer = await engine.chat(prompt, context=context)
    else:
        answer = await engine.analyze_image(file_path, prompt)
    
    os.remove(file_path) # Cleanup
    return {"status": "success", "answer": answer}

@app.post("/scrape")
async def scrape_link(url: str = Form(...), user: str = Form(None), pwd: str = Form(None)):
    web_text = await tools.scrape_url(url, user, pwd)
    # Give the scraped text to the AI to summarize
    summary = await engine.chat("Summarize this website info:", context=web_text)
    return {"status": "success", "summary": summary}

if __name__ == "__main__":
    import uvicorn
    # 0.0.0.0 makes it accessible to your Android phone on the same WiFi
    uvicorn.run(app, host="0.0.0.0", port=8000)

# 1. Image Generation Tool (Loads to GPU only when called)
@app.post("/generate_image")
def generate_image(prompt: str):
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16)
    pipe.to("cuda") # Moves to your RTX 3050
    image = pipe(prompt).images[0]
    image.save("output.png")
    return "output.png"

# 2. Multilingual Chat + Agent Logic
@app.post("/chat")
async def chat_with_ai(prompt: str, language: str = "hinglish"):
    # Systems prompt to enforce Hinglish/Hindi
    system_instr = f"Respond accurately in {language}. You are an assistant running locally."
    
    response = ollama.chat(model='qwen2.5:3b', messages=[
        {'role': 'system', 'content': system_instr},
        {'role': 'user', 'content': prompt},
    ])
    return {"response": response['message']['content']}

# 3. PDF/Image Vision Endpoint
@app.post("/vision")
async def analyze_media(file: UploadFile = File(...)):
    # Save file and pass to qwen2-vl
    with open("temp_media", "wb") as f:
        f.write(await file.read())
    
    res = ollama.chat(model='qwen2-vl:2b', messages=[
        {'role': 'user', 'content': 'What is in this file?', 'images': ['temp_media']}
    ])
    return {"analysis": res['message']['content']}

@app.post("/upload_knowledge")
async def upload_pdf(file: UploadFile = File(...)):
    # 1. Read PDF
    file_path = f"temp_{file.filename}"
    with open(file_path, "wb") as f: f.write(await file.read())
    
    text = tools.read_pdf(file_path)
    # 2. Add to AI Memory (ChromaDB)
    await engine.add_to_memory(text, file.filename)
    
    os.remove(file_path)
    return {"message": f"Learned from {file.filename} successfully!"}