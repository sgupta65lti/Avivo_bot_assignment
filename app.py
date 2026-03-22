import os
import sqlite3
import json
import asyncio
import numpy as np
from scipy.spatial.distance import cosine
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

# --- Initialization ---
# Load embedding model globally in the app script
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# API Configuration (Replace with environment variables or your keys)
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', 'YOUR_OPENAI_API_KEY_HERE')
TELEGRAM_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN', 'YOUR_TELEGRAM_BOT_TOKEN_HERE')

client = OpenAI(api_key=OPENAI_API_KEY)

# --- RAG Logic ---
def retrieve_relevant_chunks(query, db_path='pdf_embeddings.db', top_k=3):
    query_embedding = embedding_model.encode(query)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('SELECT filename, chunk_text, embedding FROM embeddings_table')
    rows = cursor.fetchall()
    conn.close()

    results = []
    for filename, chunk_text, embedding_json in rows:
        chunk_embedding = np.array(json.loads(embedding_json))
        similarity = 1 - cosine(query_embedding, chunk_embedding)
        results.append({
            'filename': filename,
            'chunk_text': chunk_text,
            'similarity_score': similarity
        })
    
    results.sort(key=lambda x: x['similarity_score'], reverse=True)
    return results[:top_k]

def generate_llm_summary(query, relevant_chunks):
    try:
        context_text = "\n\n".join([
            f"Source: {c['filename']}\nContent: {c['chunk_text']}"
            for c in relevant_chunks
        ])
        
        system_prompt = (
            "You are a helpful assistant for a retail and AI document repository. "
            "Answer the user's question based ONLY on the provided context. "
            "If the answer is not in the context, say you don't know."
        )
        user_prompt = f"Context:\n{context_text}\n\nQuestion: {query}"

        response = client.chat.completions.create(
            model='gpt-3.5-turbo',
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt}
            ],
            temperature=0.2,
            max_tokens=300
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error generating response: {e}"

# --- Bot Handlers ---
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Welcome! I'm your Document Assistant. Use /ask <question> to query the repository.")

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Commands:\n/start - Intro\n/help - This message\n/ask <query> - RAG Search")

async def ask(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /ask <your question>")
        return
    
    query = ' '.join(context.args)
    await update.message.reply_text(f"Searching for: '{query}'...")
    
    # Execute RAG Pipeline
    relevant_docs = retrieve_relevant_chunks(query)
    if not relevant_docs:
        await update.message.reply_text("No relevant information found.")
        return
        
    answer = generate_llm_summary(query, relevant_docs)
    await update.message.reply_text(answer)

# --- Main Application ---
def main():
    application = Application.builder().token(TELEGRAM_TOKEN).build()

    application.add_handler(CommandHandler('start', start))
    application.add_handler(CommandHandler('help', help_command))
    application.add_handler(CommandHandler('ask', ask))

    print('Bot is running... Press Ctrl+C to stop.')
    application.run_polling()

if __name__ == '__main__':
    main()