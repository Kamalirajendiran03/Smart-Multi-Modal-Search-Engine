#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Flask Backend for Multi-Modal RAG vs REALM UI
==============================================

This Flask app provides REST API endpoints for the web UI to interact with
your existing RAG vs REALM system.

Installation:
pip install flask flask-cors werkzeug

Usage:
python flask_backend.py

Then open the HTML UI and it will connect to http://localhost:5000
"""

import os
import json
import time
import tempfile
import traceback
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import asdict

from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

# Import your existing classes (assuming they're in the same directory)
from finalstraw import (
    build_passages, EmbeddingIndex, RAGRetriever, RAGSystem,
    REALMRetriever, REALMSystem, Comparator, Passage,
    load_pdf_text, load_image_text, load_text_file, load_url_content,
    chunk_text, EMB_MODEL_NAME
)

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'txt', 'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Global state to store processed documents and systems
global_state = {
    'passages': [],
    'rag_system': None,
    'realm_system': None,
    'comparator': None,
    'embedding_index': None,
    'uploaded_files': {
        'pdf': None,
        'image': None,
        'text': None,
        'url': None
    }
}

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def serialize_passage(passage):
    """Convert Passage object to JSON-serializable dict"""
    return {
        'id': passage.id,
        'text': passage.text,
        'source': passage.source
    }

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'message': 'RAG vs REALM API is running'})

@app.route('/api/upload', methods=['POST'])
def upload_files():
    """Handle file uploads"""
    try:
        response = {'success': True, 'files': {}}
        
        # Handle PDF upload
        if 'pdf' in request.files:
            file = request.files['pdf']
            if file and file.filename != '' and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"pdf_{filename}")
                file.save(filepath)
                global_state['uploaded_files']['pdf'] = filepath
                response['files']['pdf'] = filename
        
        # Handle image upload
        if 'image' in request.files:
            file = request.files['image']
            if file and file.filename != '' and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"image_{filename}")
                file.save(filepath)
                global_state['uploaded_files']['image'] = filepath
                response['files']['image'] = filename
        
        # Handle text upload
        if 'text' in request.files:
            file = request.files['text']
            if file and file.filename != '' and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"text_{filename}")
                file.save(filepath)
                global_state['uploaded_files']['text'] = filepath
                response['files']['text'] = filename
        
        # Handle URL
        if 'url' in request.form:
            url = request.form['url'].strip()
            if url:
                global_state['uploaded_files']['url'] = url
                response['files']['url'] = url
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'success': False, 
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/process', methods=['POST'])
def process_documents():
    """Process uploaded documents and build RAG/REALM systems"""
    try:
        print("🔄 Processing documents...")
        passages = []
        pid = 0
        
        # Process PDF
        if global_state['uploaded_files']['pdf']:
            pdf_path = global_state['uploaded_files']['pdf']
            print(f"📄 Processing PDF: {pdf_path}")
            pdf_text = load_pdf_text(pdf_path)
            if pdf_text:
                pdf_chunks = chunk_text(pdf_text)
                for chunk in pdf_chunks:
                    passages.append(Passage(pid, chunk, 'pdf'))
                    pid += 1
                print(f"📄 PDF: {len(pdf_chunks)} passages created")
        
        # Process Image
        if global_state['uploaded_files']['image']:
            image_path = global_state['uploaded_files']['image']
            print(f"🖼️ Processing Image: {image_path}")
            image_text = load_image_text(image_path)
            if image_text:
                image_chunks = chunk_text(image_text)
                for chunk in image_chunks:
                    passages.append(Passage(pid, chunk, 'image'))
                    pid += 1
                print(f"🖼️ Image: {len(image_chunks)} passages created")
        
        # Process Text
        if global_state['uploaded_files']['text']:
            text_path = global_state['uploaded_files']['text']
            print(f"📝 Processing Text: {text_path}")
            text_content = load_text_file(text_path)
            if text_content:
                text_chunks = chunk_text(text_content)
                for chunk in text_chunks:
                    passages.append(Passage(pid, chunk, 'text'))
                    pid += 1
                print(f"📝 Text: {len(text_chunks)} passages created")
        
        # Process URL
        if global_state['uploaded_files']['url']:
            url = global_state['uploaded_files']['url']
            print(f"🌐 Processing URL: {url}")
            try:
                url_chunks = load_url_content(url, chunk_size=900)
                for chunk_data in url_chunks:
                    passages.append(Passage(pid, chunk_data['text'], 'url'))
                    pid += 1
                print(f"🌐 URL: {len(url_chunks)} passages created")
            except Exception as e:
                print(f"⚠️ URL processing failed: {e}")
        
        if not passages:
            return jsonify({
                'success': False, 
                'error': 'No documents were successfully processed. Please check your uploads.'
            }), 400
        
        print(f"🎯 Total passages created: {len(passages)}")
        
        # Build embedding index
        print("🔧 Building embedding index...")
        embedding_index = EmbeddingIndex(passages, EMB_MODEL_NAME)
        embedding_index.build()
        
        # Initialize systems
        print("🚀 Initializing RAG and REALM systems...")
        rag_system = RAGSystem(RAGRetriever(embedding_index))
        realm_system = REALMSystem(REALMRetriever(embedding_index))
        comparator = Comparator(embedding_index.model)
        
        # Store in global state
        global_state.update({
            'passages': passages,
            'embedding_index': embedding_index,
            'rag_system': rag_system,
            'realm_system': realm_system,
            'comparator': comparator
        })
        
        return jsonify({
            'success': True,
            'message': 'Documents processed successfully!',
            'stats': {
                'total_passages': len(passages),
                'pdf_passages': len([p for p in passages if p.source == 'pdf']),
                'image_passages': len([p for p in passages if p.source == 'image']),
                'text_passages': len([p for p in passages if p.source == 'text']),
                'url_passages': len([p for p in passages if p.source == 'url']),
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False, 
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/query', methods=['POST'])
def query_systems():
    """Query both RAG and REALM systems"""
    try:
        data = request.get_json()
        
        if not data or 'question' not in data:
            return jsonify({'success': False, 'error': 'Question is required'}), 400
        
        question = data['question'].strip()
        source_filter = data.get('source', 'all').lower()
        top_k = data.get('top_k', 4)
        
        if not question:
            return jsonify({'success': False, 'error': 'Question cannot be empty'}), 400
        
        # Check if systems are initialized
        if not global_state['rag_system'] or not global_state['realm_system']:
            return jsonify({
                'success': False, 
                'error': 'Systems not initialized. Please process documents first.'
            }), 400
        
        # Filter passages if needed
        filtered_passages = global_state['passages']
        if source_filter != 'all':
            filtered_passages = [p for p in global_state['passages'] if p.source == source_filter]
            
            if not filtered_passages:
                return jsonify({
                    'success': False, 
                    'error': f'No passages found for source: {source_filter}'
                }), 400
            
            # Rebuild systems with filtered passages
            temp_index = EmbeddingIndex(filtered_passages, EMB_MODEL_NAME)
            temp_index.build()
            rag_system = RAGSystem(RAGRetriever(temp_index))
            realm_system = REALMSystem(REALMRetriever(temp_index))
        else:
            rag_system = global_state['rag_system']
            realm_system = global_state['realm_system']
        
        print(f"❓ Processing query: '{question}' (source: {source_filter})")
        
        # Query RAG system
        rag_start = time.time()
        rag_answer, rag_hits = rag_system.answer(question, k=top_k)
        rag_time = time.time() - rag_start
        
        # Query REALM system
        realm_start = time.time()
        realm_answer, realm_hits = realm_system.answer(question, k=top_k)
        realm_time = time.time() - realm_start
        
        # Compare results
        comparator = global_state['comparator']
        eval_result = comparator.evaluate(question, rag_answer, realm_answer, rag_time, realm_time)
        
        # Format response
        response = {
            'success': True,
            'question': question,
            'source_filter': source_filter,
            'rag': {
                'answer': rag_answer,
                'time': rag_time,
                'score': eval_result.rag_score,
                'sources': [
                    {
                        'type': hit[0].source,
                        'text': hit[0].text[:200] + '...' if len(hit[0].text) > 200 else hit[0].text,
                        'score': float(hit[1]),
                        'passage_id': hit[0].id
                    }
                    for hit in rag_hits
                ]
            },
            'realm': {
                'answer': realm_answer,
                'time': realm_time,
                'score': eval_result.realm_score,
                'sources': [
                    {
                        'type': hit[0].source,
                        'text': hit[0].text[:200] + '...' if len(hit[0].text) > 200 else hit[0].text,
                        'score': float(hit[1]),
                        'passage_id': hit[0].id
                    }
                    for hit in realm_hits
                ]
            },
            'comparison': {
                'winner': eval_result.winner,
                'rag_score': eval_result.rag_score,
                'realm_score': eval_result.realm_score,
                'rag_time': eval_result.rag_time,
                'realm_time': eval_result.realm_time
            }
        }
        
        print(f"✅ Query completed. Winner: {eval_result.winner}")
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'success': False, 
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/status', methods=['GET'])
def get_status():
    """Get current system status"""
    try:
        status = {
            'documents_processed': len(global_state['passages']) > 0,
            'systems_ready': global_state['rag_system'] is not None and global_state['realm_system'] is not None,
            'uploaded_files': {
                'pdf': global_state['uploaded_files']['pdf'] is not None,
                'image': global_state['uploaded_files']['image'] is not None,
                'text': global_state['uploaded_files']['text'] is not None,
                'url': global_state['uploaded_files']['url'] is not None,
            },
            'passage_count': len(global_state['passages']),
            'passage_breakdown': {
                'pdf': len([p for p in global_state['passages'] if p.source == 'pdf']),
                'image': len([p for p in global_state['passages'] if p.source == 'image']),
                'text': len([p for p in global_state['passages'] if p.source == 'text']),
                'url': len([p for p in global_state['passages'] if p.source == 'url']),
            }
        }
        return jsonify(status)
    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/reset', methods=['POST'])
def reset_system():
    """Reset the system (clear all uploaded files and processed data)"""
    try:
        # Clear global state
        global_state.update({
            'passages': [],
            'rag_system': None,
            'realm_system': None,
            'comparator': None,
            'embedding_index': None,
            'uploaded_files': {
                'pdf': None,
                'image': None,
                'text': None,
                'url': None
            }
        })
        
        # Clean up uploaded files
        for filename in os.listdir(UPLOAD_FOLDER):
            file_path = os.path.join(UPLOAD_FOLDER, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
        
        return jsonify({
            'success': True,
            'message': 'System reset successfully'
        })
    except Exception as e:
        return jsonify({
            'success': False, 
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({'success': False, 'error': 'File too large. Maximum size is 16MB.'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'success': False, 'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({'success': False, 'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("🚀 Starting Multi-Modal RAG vs REALM Flask Backend...")
    print("📄 API Endpoints:")
    print("  GET  /api/health     - Health check")
    print("  GET  /api/status     - System status")
    print("  POST /api/upload     - Upload files")
    print("  POST /api/process    - Process documents")
    print("  POST /api/query      - Query systems")
    print("  POST /api/reset      - Reset system")
    print()
    print("🌐 Frontend should connect to: http://localhost:5000")
    print("📁 Uploaded files are stored in: ./uploads/")
    print("⚠️  Make sure your finalstraw.py is in the same directory!")
    print()
    
    # Create uploads directory
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    
    # Run the Flask app
    app.run(
        host='0.0.0.0',  # Allow connections from any IP
        port=5000,
        debug=True,      # Enable debug mode for development
        threaded=True    # Handle multiple requests concurrently
    )