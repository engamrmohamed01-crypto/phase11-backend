import os
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask import Flask, request, jsonify
from flask_cors import CORS
import anthropic
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

app = Flask(__name__)
CORS(app) 
CLAUDE_API_KEY = os.environ.get("CLAUDE_API_KEY")
client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)

# هنا مسار فولدر قاعدة البيانات اللي حطيناه في الخطوة التانية
FAISS_DB_PATH = "faiss_index" 

print("🧠 جاري تحميل قاعدة بيانات FAISS...")
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True}
)
vector_db = FAISS.load_local(FAISS_DB_PATH, embeddings, allow_dangerous_deserialization=True)
print("✅ السيرفر جاهز!")

def retrieve_priority_context(query, db, k_primary=4, k_secondary=3):
    primary_chunks, secondary_chunks = [], []
    try:
        primary_chunks = db.max_marginal_relevance_search(query, k=k_primary, filter={"priority": "project_knowledge"})
    except: pass
    
    context_parts = []
    if primary_chunks:
        context_parts.append("=== PROJECT KNOWLEDGE PDF ===")
        for doc in primary_chunks: context_parts.append(doc.page_content)
        
    return "\n\n".join(context_parts) if context_parts else "(No context found)"

BASE_SYSTEM_PROMPT = """You are the Phase 11 Assistant — a Power Systems Engineer specialized in this graduation project (IEEE 9 Bus System / Centralized Protection).
Answer the user's engineering questions strictly using the retrieved context.
Keep answers formatted in short bullet points. MAXIMUM 3-4 lines. DO NOT add introductory or concluding sentences."""

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    user_message = data.get('message', '')
    context_fault = data.get('context_fault', '')
    
    retrieved_context = retrieve_priority_context(user_message, vector_db)
    full_system = f"{BASE_SYSTEM_PROMPT}\n\n--- Retrieved Context ---\n{retrieved_context}\n\n--- Live Fault Context ---\n{context_fault}"
    
    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=700,
            system=full_system,
            messages=[{"role": "user", "content": user_message}]
        )
        return jsonify({"reply": response.content[0].text})
    except Exception as e:
        return jsonify({"reply": f"⚠️ Error: {str(e)}"}), 500

if __name__ == '__main__':
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)