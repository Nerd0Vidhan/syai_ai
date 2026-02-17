import ollama
import chromadb

class AIEngine:
    def __init__(self):
        self.text_model = "qwen2.5:3b"
        self.vision_model = "qwen2-vl:2b"
        self.text_model = "qwen2.5:3b"
        # Setup Vector DB (ChromaDB)
        self.db_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.db_client.get_or_create_collection(name="pdf_knowledge")

    async def chat(self, prompt: str, context: str = ""):
        system_msg = ""

        results = self.collection.query(query_texts=[prompt], n_results=3)
        context = " ".join(results['documents'][0]) if results['documents'] else context
        if context:
            system_msg = f"Use this context to answer: {context}. Respond in Hinglish if appropriate."
        else:
            system_msg = "You are a helpful assistant. Use Hinglish if the user asks. Use the context provided to be accurate."
        full_prompt = f"Context: {context}\n\nQuestion: {prompt}"
        
        response = ollama.chat(model=self.text_model, messages=[
            {'role': 'system', 'content': system_msg},
            {'role': 'user', 'content': full_prompt}
        ])
        return response['message']['content']
    
    async def add_to_memory(self, text: str, doc_name: str):
        # Break text into chunks (simple version)
        chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
        for i, chunk in enumerate(chunks):
            self.collection.add(
                documents=[chunk],
                ids=[f"{doc_name}_{i}"]
            )

    async def analyze_image(self, image_path: str, prompt: str):
        response = ollama.chat(model=self.vision_model, messages=[
            {'role': 'user', 'content': prompt, 'images': [image_path]}
        ])
        return response['message']['content']