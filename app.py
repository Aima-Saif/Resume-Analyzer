from flask import Flask, request, jsonify
from flask_cors import CORS
import os

from resume_parser import extract_text_from_pdf, extract_text_from_docx
from ats_matcher import calculate_similarity, find_missing_keywords, ml_score
from ai_feedback import generate_ai_suggestions
from sentence_rewriter import rewrite_sentences
from resume_ner import extract_entities

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# 🏠 Route: Home
@app.route('/')
def home():
    return "✅ Resume Analyzer API is running!"

# 📤 Route 1: Upload Resume and Extract Text
@app.route('/upload', methods=['POST'])
def upload_resume():
    if 'resume' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['resume']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    if file.filename.endswith('.pdf'):
        text = extract_text_from_pdf(filepath)
    elif file.filename.endswith('.docx'):
        text = extract_text_from_docx(filepath)
    else:
        return jsonify({'error': 'Unsupported file type'}), 400

    return jsonify({'resume_text': text[:2000]})

# 🧠 Route 2: Analyze Resume vs JD (ATS + ML + Keywords)
@app.route('/analyze', methods=['POST'])
def analyze_resume():
    if 'resume' not in request.files or 'jd' not in request.form:
        return jsonify({'error': 'Missing resume or job description'}), 400

    file = request.files['resume']
    jd_text = request.form['jd']

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    if file.filename.endswith('.pdf'):
        resume_text = extract_text_from_pdf(filepath)
    elif file.filename.endswith('.docx'):
        resume_text = extract_text_from_docx(filepath)
    else:
        return jsonify({'error': 'Unsupported file type'}), 400

    score = calculate_similarity(resume_text, jd_text)
    keywords = find_missing_keywords(resume_text, jd_text)
    ml_result = ml_score(resume_text, jd_text)

    return jsonify({
        'ats_score': score,
        'missing_keywords': keywords['missing_keywords'],
        'matched_keywords': keywords['matched_keywords'],
        'ml_score': ml_result.get('ml_score'),
        'ml_label': ml_result.get('ml_label')
    })

# 🤖 Route 3: AI Suggestions (NLP + NER + Grammar)
@app.route('/ai-suggest', methods=['POST'])
def ai_suggest():
    if 'resume' not in request.files:
        return jsonify({'error': 'Resume file is required'}), 400

    file = request.files['resume']
    jd_text = request.form.get('jd', '')

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    if file.filename.endswith('.pdf'):
        resume_text = extract_text_from_pdf(filepath)
    elif file.filename.endswith('.docx'):
        resume_text = extract_text_from_docx(filepath)
    else:
        return jsonify({'error': 'Unsupported file type'}), 400

    suggestions = generate_ai_suggestions(resume_text, jd_text)
    return jsonify({'ai_feedback': suggestions})

# 📊 Route 4: NER Extraction Endpoint
@app.route('/extract-ner', methods=['POST'])
def extract_ner():
    file = request.files['resume']
    filename = file.filename.lower()

    if filename.endswith('.pdf'):
        resume_text = extract_text_from_pdf(file)
    elif filename.endswith('.docx'):
        resume_text = extract_text_from_docx(file)
    else:
        return jsonify({'error': 'Unsupported file format'}), 400

    ner_data = extract_entities(resume_text)
    return jsonify(ner_data)

# ✍️ Route 5: Dynamic Resume Sentence Rewriting
@app.route('/rewrite', methods=['POST'])
def rewrite_resume():
    if 'resume' not in request.files:
        return jsonify({'error': 'Resume file is required'}), 400

    file = request.files['resume']
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    if file.filename.endswith('.pdf'):
        resume_text = extract_text_from_pdf(filepath)
    elif file.filename.endswith('.docx'):
        resume_text = extract_text_from_docx(filepath)
    else:
        return jsonify({'error': 'Unsupported file type'}), 400

    rewritten = rewrite_sentences(resume_text)
    return jsonify(rewritten)


# 🔚 App runner — always keep this LAST
if __name__ == '__main__':
    app.run(debug=True)
