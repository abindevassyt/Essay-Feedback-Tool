import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline, AutoModelForSeq2SeqLM
import textstat

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Text Grader",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 AI Text Grader and Feedback Tool")
st.markdown("---")
st.write("This tool uses Hugging Face models (BERT and T5) and the `textstat` library to analyze, grade, and suggest improvements for your writing.")

# --- Model Loading and Initialization ---
# Use st.cache_resource to load models once and improve performance
@st.cache_resource
def load_models():
    # BERT for Grammar/Acceptability (CoLA dataset fine-tuned model)
    # LABEL_0 means grammatically acceptable, LABEL_1 means grammatically unacceptable/error
    bert_tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    bert_model = AutoModelForSequenceClassification.from_pretrained('textattack/bert-base-uncased-CoLA')
    bert_pipeline = pipeline('sentiment-analysis', model=bert_model, tokenizer=bert_tokenizer)

    # T5 for Text Generation/Improvement
    t5_tokenizer = AutoTokenizer.from_pretrained('t5-small')
    # Correction: Use AutoModelForSeq2SeqLM.from_pretrained('t5-small') for T5 model
    t5_model = AutoModelForSeq2SeqLM.from_pretrained('t5-small') 
    t5_pipeline = pipeline('text2text-generation', model=t5_model, tokenizer=t5_tokenizer)
    
    return bert_pipeline, t5_pipeline

bert_pipeline, t5_pipeline = load_models()

# --- Analysis Functions ---

def analyze_text(text):
    """Grammar and style check using BERT."""
    # BERT-CoLA is generally a binary classifier: 0 (acceptable) or 1 (unacceptable/error).
    # Since the input is one block of text, the pipeline returns one result.
    return bert_pipeline(text)

def suggest_improvements(text):
    """Generate general improvements using T5."""
    # Use a prompt format that T5 models are often fine-tuned on for improvement tasks.
    input_text = f"improve: {text}"
    improvement = t5_pipeline(input_text, max_length=512, num_return_sequences=1)
    return improvement[0]['generated_text']

def readability_score(text):
    """Calculate Flesch-Kincaid Grade Level."""
    # Returns the US grade level required to understand the text.
    try:
        score = textstat.flesch_kincaid_grade(text)
    except:
        score = 99 # High score for error/empty text
    return score

def basic_structure_check(text):
    """Simple structure check (paragraph count and sentence flow)."""
    # Count paragraphs by splitting on two newlines
    paragraphs = [p for p in text.split('\n\n') if p.strip()]
    num_paragraphs = len(paragraphs)
    # Count sentences by splitting on punctuation that ends a sentence (simple approach)
    num_sentences = len([s for s in text.split('.') if s.strip()])
    return num_paragraphs, num_sentences

def vocabulary_complexity(text):
    """Simple vocabulary complexity check (Unique Word Ratio)."""
    # Simple split might include punctuation; a more robust tokenization would be better, 
    # but for a demo, this is sufficient.
    words = text.lower().split()
    if not words:
        return 0, 0
    unique_words = set(words)
    return len(unique_words), len(words)

# --- Grading Function ---

def grade_text(text):
    """Calculates a simple grade based on a heuristic rubric."""
    # Analysis grammar and style
    analysis = analyze_text(text)
    # Count "grammatically unacceptable" instances (LABEL_1)
    # Note: CoLA is sentence-level. This is applied to the whole text, which is an approximation.
    grammar_label = analysis[0]['label']
    is_grammatically_unacceptable = 1 if grammar_label == 'LABEL_1' else 0

    # Readability Score
    readability = readability_score(text)

    # Structure Check
    num_paragraphs, num_sentences = basic_structure_check(text)

    # Vocabulary Complexity
    unique_words, total_words = vocabulary_complexity(text)
    vocab_complexity = unique_words / total_words if total_words > 0 else 0

    # Initialize Feedback List
    feedback = []

    # --- Simple Rubric-Based Grading ---
    grade = "F"
    
    # Thresholds for a good essay (A/B/C)
    PASS_READABILITY = 10 # Flesch-Kincaid Grade Level should be <= 10 (High School)
    PASS_PARAGRAPHS = 3
    PASS_VOCAB_COMPLEXITY = 0.4 
    MIN_WORD_COUNT = 150

    # Check for passing criteria
    passes_grammar = is_grammatically_unacceptable == 0
    passes_readability = readability <= PASS_READABILITY
    passes_structure = num_paragraphs >= PASS_PARAGRAPHS
    passes_vocab = vocab_complexity >= PASS_VOCAB_COMPLEXITY
    passes_length = total_words >= MIN_WORD_COUNT

    # Collect detailed feedback
    if not passes_grammar:
        feedback.append("Grammar: Needs attention (BERT model flagged the text as grammatically unacceptable - LABEL_1).")
    if not passes_readability:
        feedback.append(f"Readability: Score is **{readability}** (Too high - aim for Grade {PASS_READABILITY} or lower).")
    if not passes_structure:
        feedback.append(f"Structure: Only **{num_paragraphs}** paragraphs detected (Insufficient structure - aim for {PASS_PARAGRAPHS}+).")
    if not passes_vocab:
        feedback.append(f"Vocabulary: Unique word ratio is **{vocab_complexity:.2f}** (Too low - aim for 0.{int(PASS_VOCAB_COMPLEXITY*100)}+).")
    if not passes_length:
        feedback.append(f"Length: Total word count is **{total_words}** (Too short - aim for {MIN_WORD_COUNT}+ words).")

    # Determine Grade
    if passes_grammar and passes_readability and passes_structure and passes_vocab and passes_length:
        if total_words > 300:
            grade = "A"
        elif total_words > 250:
            grade = "B"
        elif total_words > 200:
            grade = "C"
        else: # For 150-200 words
            grade = "D" 
    else:
        # If it fails, grade is D or F depending on severity
        failure_count = sum([not passes_grammar, not passes_readability, not passes_structure, not passes_vocab, not passes_length])
        if failure_count > 3:
            grade = "F"
        else:
            grade = "D"
            
    return grade, feedback, {
        "Readability (F-K Grade)": readability,
        "Total Words": total_words,
        "Unique Word Ratio": f"{vocab_complexity:.2f}",
        "Paragraphs": num_paragraphs,
        "Grammar Check (BERT)": grammar_label
    }

# --- Streamlit UI and Logic ---

text_input = st.text_area(
    "📝 Enter your essay or assignment text here:", 
    height=300, 
    value="The goal of the project is to provide a platform where students can get immediate, simple, but effective, AI-driven feedback on their written assignments. This system should identify basic grammatical errors, assess the text's readability, check its structural integrity by counting paragraphs, and evaluate the complexity of the vocabulary used. The ultimate outcome is to assign a preliminary, heuristic grade that encourages the student to make improvements before a final submission. I hop the model can understand what I mean.", 
    key="text_area_input"
)

col1, col2 = st.columns(2)

with col1:
    if st.button("🚀 Get Feedback", type="primary"):
        if text_input:
            with st.spinner("Analyzing and grading text..."):
                grade, feedback_list, metrics = grade_text(text_input)
                suggestions = suggest_improvements(text_input)
                
            st.subheader("Final Grade")
            st.success(f"## {grade}")
            
            st.subheader("Detailed Metrics")
            st.table(metrics)
            
            st.subheader("Improvement Suggestions (T5)")
            st.info(suggestions)
            
            st.subheader("Feedback Summary")
            if feedback_list:
                for item in feedback_list:
                    st.warning(f"- {item}")
            else:
                st.balloons()
                st.success("The text passed all basic checks! Well done.")
        
        else:
            st.warning("Please enter some text to get feedback.")

with col2:
    st.subheader("How the Tool Works")
    st.markdown("""
    * **Grammar/Acceptability:** Uses a **BERT** model fine-tuned on the CoLA dataset. `LABEL_0` is acceptable; `LABEL_1` suggests a grammatical error/unacceptability.
    * **Suggestions:** Uses a **T5-small** model for a general text-to-text improvement/paraphrase suggestion.
    * **Readability:** Calculates the **Flesch-Kincaid Grade Level** (a lower score is easier to read).
    * **Grading Rubric (Heuristic):** The grade is determined by passing all set thresholds for grammar, readability, structure, vocabulary, and length.
    """)
    if st.button("🔄 Reset Text"):
        st.session_state.text_area_input = "" # Clear the text area

st.markdown("---")