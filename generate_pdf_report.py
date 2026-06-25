import os
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas

# Define custom color palette (Premium Slate/Blue)
PRIMARY_COLOR = colors.HexColor("#1A365D")    # Dark Navy
SECONDARY_COLOR = colors.HexColor("#2B6CB0")  # Slate Blue
ACCENT_COLOR = colors.HexColor("#319795")     # Teal
DARK_NEUTRAL = colors.HexColor("#2D3748")     # Dark Charcoal (for text)
LIGHT_NEUTRAL = colors.HexColor("#EDF2F7")    # Warm Off-White
BORDER_COLOR = colors.HexColor("#CBD5E0")     # Light Grey for borders

class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas to calculate total page count and add headers/footers
    dynamically on all pages except the cover page.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_decorations(self, page_count):
        # Suppress headers/footers on Cover Page (Page 1)
        if self._pageNumber == 1:
            return

        self.saveState()
        
        # 1. Header (Running Head)
        self.setStrokeColor(BORDER_COLOR)
        self.setLineWidth(0.5)
        # Line from x=54 to x=541 (left margin to right margin for A4)
        self.line(54, 788, 541, 788)
        
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(PRIMARY_COLOR)
        self.drawString(54, 794, "ACADEMICML PROJECT REPORT")
        
        self.setFont("Helvetica", 8)
        self.setFillColor(DARK_NEUTRAL)
        self.drawRightString(541, 794, "Multi-Label Text Classification using Logistic Regression")

        # 2. Footer
        self.line(54, 55, 541, 55)
        
        self.setFont("Helvetica", 8)
        self.drawString(54, 42, "B.Tech AIML Curriculum Project (2nd Year)")
        
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(541, 42, page_str)
        
        self.restoreState()

def build_pdf(filename="AcademicML_Project_Report.pdf"):
    # Target page width = 595.27, margins = 54 (0.75 in) each side -> Printable width = 487.27
    doc = SimpleDocTemplate(
        filename,
        pagesize=A4,
        leftMargin=54,
        rightMargin=54,
        topMargin=72,
        bottomMargin=72
    )

    styles = getSampleStyleSheet()
    
    # Define custom styles
    title_style = ParagraphStyle(
        'CoverTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=30,
        leading=36,
        textColor=PRIMARY_COLOR,
        alignment=0,
        spaceAfter=15
    )
    
    subtitle_style = ParagraphStyle(
        'CoverSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=13,
        leading=18,
        textColor=SECONDARY_COLOR,
        alignment=0,
        spaceAfter=30
    )
    
    meta_style = ParagraphStyle(
        'CoverMeta',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=DARK_NEUTRAL,
        spaceAfter=6
    )

    meta_val_style = ParagraphStyle(
        'CoverMetaVal',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=DARK_NEUTRAL,
        spaceAfter=15
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=PRIMARY_COLOR,
        spaceBefore=18,
        spaceAfter=8,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=SECONDARY_COLOR,
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'BodyText_Custom',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=DARK_NEUTRAL,
        spaceAfter=8
    )

    bullet_style = ParagraphStyle(
        'Bullet_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=DARK_NEUTRAL,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=4
    )

    code_style = ParagraphStyle(
        'Code_Custom',
        parent=styles['Code'],
        fontName='Courier',
        fontSize=8.0,
        leading=10.5,
        textColor=colors.HexColor("#1A202C"),
        backColor=LIGHT_NEUTRAL,
        borderColor=BORDER_COLOR,
        borderWidth=0.5,
        borderPadding=6,
        spaceBefore=6,
        spaceAfter=8,
        keepWithNext=True
    )

    caption_style = ParagraphStyle(
        'Caption_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#718096"),
        alignment=1,
        spaceBefore=4,
        spaceAfter=10
    )

    story = []

    # ================= PAGE 1: COVER PAGE =================
    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph("AcademicML: Multi-Label Text Classification System", title_style))
    story.append(Paragraph("A Complete Technical Overview, Pipeline Architecture, and Theoretical Analysis of Hypothesis Space and Inductive Bias in Linear Classifiers", subtitle_style))
    
    # Colored horizontal bar divider
    bar_data = [['']]
    bar_table = Table(bar_data, colWidths=[487.27], rowHeights=[4])
    bar_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), SECONDARY_COLOR),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
    ]))
    story.append(bar_table)
    story.append(Spacer(1, 0.4 * inch))
    
    # Metadata info box block
    meta_data = [
        [Paragraph("Author:", meta_style), Paragraph("B.Tech AIML Student (2nd Year)", meta_val_style)],
        [Paragraph("Academic Domain:", meta_style), Paragraph("Natural Language Processing & Machine Learning Foundations", meta_val_style)],
        [Paragraph("Model Strategy:", meta_style), Paragraph("One-Versus-Rest (OvR) wrapping Regularized Logistic Regression", meta_val_style)],
        [Paragraph("Report Version:", meta_style), Paragraph("v1.0 (June 2026)", meta_val_style)]
    ]
    meta_table = Table(meta_data, colWidths=[120, 360])
    meta_table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
        ('TOPPADDING', (0,0), (-1,-1), 2),
    ]))
    story.append(meta_table)
    
    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph("Generated on behalf of the project developers.", ParagraphStyle('CoverNote', parent=styles['Normal'], fontName='Helvetica-Oblique', fontSize=9, textColor=colors.HexColor("#718096"))))
    story.append(PageBreak())

    # ================= PAGE 2: EXEC SUMMARY & PROJECT WORKING =================
    story.append(Paragraph("1. Executive Summary & Working", h1_style))
    story.append(Paragraph(
        "AcademicML is an end-to-end multi-label text classifier designed to categorize academic literature abstracts into "
        "multiple, overlapping research domains in computer science. The target domains are <b>Machine Learning (ML)</b>, "
        "<b>Computer Vision (CV)</b>, <b>Natural Language Processing (NLP)</b>, <b>Optimization (OPT)</b>, and "
        "<b>Software Engineering (SE)</b>. Standard text classifiers operate in single-class regimes, but academic papers "
        "regularly span multiple topics (e.g., an ML paper implementing a new gradient optimization algorithm for computer vision). "
        "This project implements a multi-label pipeline using Logistic Regression via One-Versus-Rest (OvR) transformation.",
        body_style
    ))
    
    story.append(Paragraph("How the Classification Works (Step-by-Step):", h2_style))
    story.append(Paragraph("<b>1. Raw Input:</b> The user submits an academic abstract (e.g. via the web interface).", bullet_style))
    story.append(Paragraph("<b>2. Preprocessing:</b> The text undergoes cleaning (lowercase conversion, symbol removal), word tokenization, NLTK stopword filtering, and WordNet-based lemmatization to extract base tokens.", bullet_style))
    story.append(Paragraph("<b>3. TF-IDF Vectorization:</b> The cleaned token list is translated into a 3000-dimensional sparse feature vector using TF-IDF weights (including both unigram and bigram terms).", bullet_style))
    story.append(Paragraph("<b>4. One-Versus-Rest Inference:</b> The sparse TF-IDF vector is sent to five independent, pre-trained logistic regression classifiers. Each classifier calculates the probability of the paper belonging to its specific domain.", bullet_style))
    story.append(Paragraph("<b>5. Decision Mapping:</b> If a classifier's sigmoid output probability is greater than 50% (threshold = 0.5), that domain label is activated. Multiple labels can be activated simultaneously. If no label meets the 50% threshold, it outputs <i>No Match / Below Threshold</i>.", bullet_style))
    
    story.append(Spacer(1, 10))

    # ================= PROJECT STRUCTURE =================
    story.append(Paragraph("2. Project Directory Structure", h1_style))
    story.append(Paragraph(
        "The project has a modular, scalable structure designed to separate data generation, preprocessing, model training, "
        "evaluation, visualization, and deployment backend/frontend components. Below is the file tree of the project:",
        body_style
    ))
    
    structure_text = """├── data/
│   ├── raw/academic_papers.csv            # Synthetic academic dataset (1000 abstracts)
│   └── processed/preprocessed_data.csv    # Cleaned, tokenized and lemmatized dataset
├── docs/
│   └── project_report.md                  # Comprehensive AIML report
├── plots/                                 # Visualizations of model performance and data distribution
├── src/
│   ├── data_generator.py                  # Keyword-based synthetic paper abstract generator
│   ├── data_loader.py                     # Data loaders and label statistics calculator
│   ├── preprocessor.py                    # NLP pipeline (lowercase, tokenization, lemmatization)
│   ├── feature_engineer.py                # Bag-of-Words and TF-IDF feature matrices
│   ├── classifier.py                      # OvR Logistic Regression classifier and GridSearchCV
│   ├── evaluator.py                       # Hamming loss, Jaccard similarity, and F1 micro/macro metrics
│   ├── visualizer.py                      # Matplotlib and Seaborn visualization code
│   └── utils.py                           # Configuration and path resolvers
├── web/
│   ├── index.html                         # Dashboard HTML layout
│   ├── style.css                          # Premium dark-mode dashboard styling
│   └── script.js                          # Frontend client logic and AJAX API calls
├── run_pipeline.py                        # Python runner to train and visualize the model
├── web_server.py                          # Lightweight python HTTP server with inference API
└── requirements.txt                       # Project package dependencies"""
    
    story.append(Paragraph(structure_text.replace(" ", "&nbsp;").replace("\n", "<br/>"), code_style))
    story.append(PageBreak())

    # ================= PAGE 3: TECH STACK =================
    story.append(Paragraph("3. Technology Stack & Packages", h1_style))
    story.append(Paragraph(
        "The project is built entirely on vanilla web technologies and scientific Python libraries. By avoiding bloated frameworks, "
        "the runtime maintains lightweight, fast execution speeds. The tech stack components are detailed below:",
        body_style
    ))
    
    # Table of Tech Stack
    tech_data = [
        [Paragraph("<b>Component</b>", meta_style), Paragraph("<b>Technology / Library</b>", meta_style), Paragraph("<b>Role in Project</b>", meta_style)],
        [Paragraph("Programming Language", body_style), Paragraph("Python 3.8+", body_style), Paragraph("Core development language for preprocessing, model training, evaluation, and backend scripting.", body_style)],
        [Paragraph("NLP Utilities", body_style), Paragraph("NLTK (Natural Language Toolkit)", body_style), Paragraph("Punkt tokenizer, WordNet Lemmatizer, and standard English stopword corpora.", body_style)],
        [Paragraph("Data Manipulation", body_style), Paragraph("Pandas & NumPy", body_style), Paragraph("Loading CSV files, managing dataframe states, formatting matrices, and computing joint matrices.", body_style)],
        [Paragraph("Machine Learning", body_style), Paragraph("Scikit-Learn (sklearn)", body_style), Paragraph("TF-IDF Vectorization, OneVsRestClassifier, LogisticRegression, and GridSearchCV tuning.", body_style)],
        [Paragraph("Plotting & Charts", body_style), Paragraph("Matplotlib & Seaborn", body_style), Paragraph("Generating distribution plots, PCA boundaries, and co-occurrence heatmaps.", body_style)],
        [Paragraph("Report PDF Generator", body_style), Paragraph("ReportLab PDF Library", body_style), Paragraph("Generating this premium comprehensive document dynamically.", body_style)],
        [Paragraph("Web Server", body_style), Paragraph("Python HTTP Library (http.server)", body_style), Paragraph("Running a multi-threaded local web server that serves static files and processes API endpoints.", body_style)],
        [Paragraph("Web Frontend UI", body_style), Paragraph("Vanilla HTML5 / CSS3 / JavaScript", body_style), Paragraph("Clean sidebar-nav dashboard layout, dark glassmorphism effects, dynamic API updates, and full-screen plot modal.", body_style)]
    ]
    
    tech_table = Table(tech_data, colWidths=[100, 140, 247])
    tech_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), LIGHT_NEUTRAL),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('GRID', (0,0), (-1,-1), 0.5, BORDER_COLOR),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(tech_table)
    story.append(Spacer(1, 15))

    # ================= NLP PIPELINE =================
    story.append(Paragraph("4. NLP Preprocessing Pipeline", h1_style))
    story.append(Paragraph(
        "Natural language text contains significant noise (punctuation, capitalizations, conjugation variances, grammatical connectors). "
        "To standardize the vocab, raw text is sent through a pipeline defined in <code>src/preprocessor.py</code>:",
        body_style
    ))
    
    preprocess_snippet = """def preprocess(text):
    # 1. Lowercasing & Punctuation removal
    cleaned = re.sub(r"[^a-z\\s]", "", text.lower())
    cleaned = re.sub(r"\\s+", " ", cleaned).strip()
    
    # 2. Tokenization
    tokens = word_tokenize(cleaned)
    
    # 3. Stopword removal (e.g. 'the', 'is', 'for' and words with length < 3)
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    
    # 4. Lemmatization (converts 'running' to 'run', 'neural' to 'neural')
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    
    return " ".join(tokens)"""
    
    story.append(Paragraph(preprocess_snippet, code_style))
    story.append(Paragraph(
        "Example conversion:<br/>"
        "<i>\"We introduce a new pretrained language model for Natural Language Processing...\"</i><br/>"
        "<b>Transforms to:</b><br/>"
        "<i>\"introduce new pretrained language model natural language processing\"</i>",
        body_style
    ))
    story.append(PageBreak())

    # ================= PAGE 4: MATH & LOGISTIC REGRESSION =================
    story.append(Paragraph("5. OneVsRest Logistic Regression Classifier", h1_style))
    story.append(Paragraph(
        "Logistic regression is a generalized linear model that calculates class probabilities. "
        "Since we are performing <b>multi-label classification</b>, the labels are not mutually exclusive. "
        "Thus, a standard multinomial softmax classifier is unsuitable. Instead, we use the <b>One-Versus-Rest (OvR)</b> strategy.",
        body_style
    ))
    
    story.append(Paragraph("Mathematical Formulations:", h2_style))
    
    story.append(Paragraph("<b>1. Binary Logistic Regression:</b>", body_style))
    story.append(Paragraph(
        "For a single binary classifier (label $k$), the probability that instance $x$ belongs to class 1 is:",
        body_style
    ))
    
    # Equation block (using image or manual math style in paragraphs)
    story.append(Paragraph(
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b>P(y = 1 | x) = &sigma;(w<sup>T</sup>x + b) = 1 / (1 + e<sup>-(w<sup>T</sup>x + b)</sup>)</b>",
        ParagraphStyle('MathStyle', parent=styles['Normal'], fontName='Helvetica-Bold', fontSize=10, textColor=PRIMARY_COLOR, spaceBefore=4, spaceAfter=4)
    ))
    story.append(Paragraph(
        "Where <i>x</i> is the TF-IDF feature vector, <i>w</i> is the feature weight vector, and <i>b</i> is the bias term.",
        body_style
    ))

    story.append(Paragraph("<b>2. Binary Cross-Entropy Loss Function:</b>", body_style))
    story.append(Paragraph(
        "The model parameters are optimized by minimizing log loss over <i>N</i> training instances:",
        body_style
    ))
    story.append(Paragraph(
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b>L(w, b) = - (1/N) * &Sigma; [ y<sub>i</sub> log(&ycirc;<sub>i</sub>) + (1 - y<sub>i</sub>) log(1 - &ycirc;<sub>i</sub>) ]</b>",
        ParagraphStyle('MathStyle', parent=styles['Normal'], fontName='Helvetica-Bold', fontSize=10, textColor=PRIMARY_COLOR, spaceBefore=4, spaceAfter=4)
    ))

    story.append(Paragraph("<b>3. Regularization & Loss Objective:</b>", body_style))
    story.append(Paragraph(
        "To prevent overfitting in high-dimensional TF-IDF space, we inject regularization. "
        "The GridSearch evaluates both L1 (Lasso) and L2 (Ridge) penalties. Under L2 regularization, the loss is:",
        body_style
    ))
    story.append(Paragraph(
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b>Obj(w, b) = L(w, b) + (1 / C) * (1/2) * ||w||<sub>2</sub><sup>2</sup></b>",
        ParagraphStyle('MathStyle', parent=styles['Normal'], fontName='Helvetica-Bold', fontSize=10, textColor=PRIMARY_COLOR, spaceBefore=4, spaceAfter=4)
    ))
    story.append(Paragraph(
        "Where <i>C</i> is the inverse regularization strength (smaller <i>C</i> forces smaller weight coefficients, reducing variance).",
        body_style
    ))

    story.append(Paragraph("<b>4. One-Versus-Rest (OvR) Transformation:</b>", body_style))
    story.append(Paragraph(
        "For <i>K=5</i> target classes, five separate estimators are trained independently. "
        "The final multi-label output vector for a test paper abstract is a vector of binary triggers:<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b>Y_pred = [ I(P<sub>1</sub> > 0.5), I(P<sub>2</sub> > 0.5), ..., I(P<sub>5</sub> > 0.5) ]</b><br/>"
        "where <i>I</i> is the indicator function. The model assigns any combination of labels, including none (all zeros).",
        body_style
    ))
    story.append(Spacer(1, 10))

    # ================= METRICS TABLE =================
    story.append(Paragraph("Multi-Label Evaluation Metrics Explained:", h2_style))
    
    metric_desc_data = [
        [Paragraph("<b>Metric Name</b>", meta_style), Paragraph("<b>Mathematical Formula</b>", meta_style), Paragraph("<b>Core Conceptual Meaning</b>", meta_style)],
        [Paragraph("Hamming Loss", body_style), Paragraph("HL = (1/N*K) &Sigma; &Sigma; I(y<sub>ik</sub> &ne; &ycirc;<sub>ik</sub>)", body_style), Paragraph("Percentage of individual label predictions that are wrong (lower is better).", body_style)],
        [Paragraph("Jaccard Index (Micro)", body_style), Paragraph("JI = &Sigma; |Y<sub>i</sub> &cap; Y&circ;<sub>i</sub>| / &Sigma; |Y<sub>i</sub> &cup; Y&circ;<sub>i</sub>|", body_style), Paragraph("Overlap ratio of true and predicted label sets aggregated across all samples.", body_style)],
        [Paragraph("Subset Accuracy", body_style), Paragraph("SA = (1/N) &Sigma; I(Y<sub>i</sub> == Y&circ;<sub>i</sub>)", body_style), Paragraph("Strict metric requiring absolute matches (entire label vector must be identical).", body_style)],
        [Paragraph("F1-Score Micro", body_style), Paragraph("Computed globally over all TP, FN, FP.", body_style), Paragraph("Overall harmonic mean of precision/recall, weighting all instances equally.", body_style)]
    ]
    
    metric_table = Table(metric_desc_data, colWidths=[100, 180, 207])
    metric_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), LIGHT_NEUTRAL),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('GRID', (0,0), (-1,-1), 0.5, BORDER_COLOR),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('TOPPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(metric_table)
    story.append(PageBreak())

    # ================= PAGE 5: HYPOTHESIS & BIAS =================
    story.append(Paragraph("6. Theoretical Study: Hypothesis Space & Inductive Bias", h1_style))
    story.append(Paragraph(
        "A rigorous understanding of a machine learning system requires analyzing its <b>Hypothesis Space</b> and <b>Inductive Bias</b>. "
        "These structures dictate what the model can learn and how it generalizes.",
        body_style
    ))
    
    story.append(Paragraph("6.1 Hypothesis Space (H)", h2_style))
    story.append(Paragraph(
        "The hypothesis space represents the set of all potential functions that the learning algorithm can search through to fit the training data. "
        "For Logistic Regression, the binary hypothesis space is:<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b>H = { h<sub>w,b</sub>(x) = &sigma;(w<sup>T</sup>x + b) | w &in; R<sup>d</sup>, b &in; R }</b><br/>"
        "This indicates that the decision boundary is always a <i>linear hyperplane</i> (w<sup>T</sup>x + b = 0) in the 3000-dimensional TF-IDF space. "
        "The capacity is strictly linear: the model cannot natively learn quadratic interactions or XOR relationships. However, text classification "
        "benefits from high-dimensional mappings (the \"blessing of dimensionality\"), where documents are often linearly separable. "
        "Regularization restricts the search space by bounding the weight magnitudes (e.g. ||w||<sub>2</sub> &le; &tau; for L2), preventing over-complex weights.",
        body_style
    ))
    
    story.append(Paragraph("6.2 Inductive Bias", h2_style))
    story.append(Paragraph(
        "Inductive bias is the set of assumptions the model makes to generalize from training data to unseen data. Without bias, "
        "generalization is mathematically impossible.",
        body_style
    ))
    story.append(Paragraph("<b>1. Linearity Bias:</b> Assumes log-odds of the classes scale linearly. Features affect probabilities additively and independently. Feature intersections are not modeled unless engineered explicitly.", bullet_style))
    story.append(Paragraph("<b>2. Regularization Bias:</b> L2 assumes weights are small and drawn from a Gaussian distribution. L1 assumes sparsity (a Laplace prior), forcing non-relevant word weights to exactly 0 to perform feature selection.", bullet_style))
    story.append(Paragraph("<b>3. Label Independence Bias:</b> In One-Versus-Rest, labels are predicted independently. The model assumes predicting ML has no bearing on predicting CV, ignoring label correlations (e.g. ML and CV frequently co-occur in vision papers).", bullet_style))
    story.append(Spacer(1, 10))

    # ================= WEB BACKEND & FRONTEND =================
    story.append(Paragraph("7. Backend & Frontend Web Architecture", h1_style))
    story.append(Paragraph(
        "The real-time interface (http://127.0.0.1:8000) is built using a decoupled architecture:",
        body_style
    ))
    story.append(Paragraph(
        "<b>Web Server (<code>web_server.py</code>):</b> A lightweight multi-threaded Python server subclassing <code>BaseHTTPRequestHandler</code>. "
        "Static page queries serve <code>index.html</code>, <code>style.css</code>, and <code>script.js</code>. "
        "The critical endpoint is <b><code>POST /api/classify</code></b>. It intercepts JSON strings containing paper abstracts, runs "
        "preprocess pipelines, transforms the text via the tfidf vectorizer, runs the models, measures inference latency, "
        "and returns predictions and float probabilities as a JSON response.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Frontend Client (<code>web/script.js</code>):</b> Coordinates user interactions, handles form submissions, "
        "sends asynchronous fetch queries to the API, and displays loading spinners. It updates progress bar widths dynamically "
        "to indicate probability scores and displays raw lemmatized tokens under the text area.",
        body_style
    ))
    story.append(PageBreak())

    # ================= PAGE 6: VISUALIZATIONS =================
    story.append(Paragraph("8. Project Visualizations & Insights", h1_style))
    story.append(Paragraph(
        "Below are the analytical visualizations generated by the pipeline (`src/visualizer.py`), depicting dataset properties, "
        "classifier metrics, and projected decision spaces:",
        body_style
    ))

    # We will embed plots side-by-side using tables.
    # Helper to check image existence
    def get_image_row(path1, path2, cap1, cap2, w=220, h=160):
        img1 = Image(path1, width=w, height=h) if os.path.exists(path1) else Paragraph("[Plot Missing]", body_style)
        img2 = Image(path2, width=w, height=h) if os.path.exists(path2) else Paragraph("[Plot Missing]", body_style)
        
        t_data = [
            [img1, img2],
            [Paragraph(cap1, caption_style), Paragraph(cap2, caption_style)]
        ]
        t = Table(t_data, colWidths=[240, 240])
        t.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 2),
            ('TOPPADDING', (0,0), (-1,-1), 2),
        ]))
        return t

    # Row 1: Label Frequencies & Cardinality
    row1 = get_image_row(
        "plots/label_frequencies.png",
        "plots/label_cardinality.png",
        "Figure 1: Label occurrences in training dataset",
        "Figure 2: Distribution of active labels per paper"
    )
    story.append(row1)
    story.append(Spacer(1, 10))

    # Row 2: Heatmap & Global Metrics
    row2 = get_image_row(
        "plots/cooccurrence_heatmap.png",
        "plots/global_metrics.png",
        "Figure 3: Label correlation heatmap matrix",
        "Figure 4: Model precision, recall and F1-micro scores"
    )
    story.append(row2)
    story.append(Spacer(1, 10))

    # Row 3: PCA & t-SNE Boundaries
    row3 = get_image_row(
        "plots/decision_boundaries_pca.png",
        "plots/decision_boundaries_tsne.png",
        "Figure 5: PCA projection showing linear separations",
        "Figure 6: Non-linear t-SNE clustering of document spaces"
    )
    story.append(row3)
    story.append(PageBreak())

    # ================= PAGE 7: HOW TO RUN =================
    story.append(Paragraph("9. Pipeline Execution & Verification", h1_style))
    story.append(Paragraph(
        "The system has been configured for one-click setup. To initialize training, evaluate the models, save plots, "
        "and activate the web server, run these terminal commands:",
        body_style
    ))
    
    run_commands = """# 1. Install required python libraries
pip install -r requirements.txt

# 2. Run the end-to-end pipeline (generate synthetic dataset, run preprocessing, 
#    engineer TF-IDF vectors, search hyperparameters, evaluate, and generate plots)
python run_pipeline.py

# 3. Start the local server to serve frontend and listen to inference queries
python web_server.py"""
    story.append(Paragraph(run_commands, code_style))
    
    story.append(Paragraph("Verification Verification Checklist:", h2_style))
    story.append(Paragraph("<b>Model Assets:</b> Verify files <code>model.pkl</code>, <code>tfidf_vectorizer.pkl</code>, and <code>label_names.json</code> are correctly generated in <code>data/processed/</code>.", bullet_style))
    story.append(Paragraph("<b>Plots Output:</b> Confirm that all 13 plots are generated in <code>plots/</code> directory.", bullet_style))
    story.append(Paragraph("<b>Web Request Logs:</b> Verify the terminal prints server access queries (e.g. <code>[2026-06-21] 127.0.0.1 - POST /api/classify HTTP/1.1 200</code>) when interacting with the sandbox.", bullet_style))
    story.append(Paragraph("<b>Classification Thresholds:</b> Verify the frontend updates probability gauges and maps labels accurately.", bullet_style))
    
    story.append(Spacer(1, 40))
    
    # Signature/Footer Box
    sign_data = [
        [
            Paragraph("<b>Academic Project Evaluator Sign-off:</b><br/><br/>"
                      "Report generated by Antigravity AI Assistant.<br/>"
                      "AcademicML Multi-Label Classification Project.", ParagraphStyle('SignStyle', parent=styles['Normal'], fontSize=9, leading=13))
        ]
    ]
    sign_table = Table(sign_data, colWidths=[400])
    sign_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), LIGHT_NEUTRAL),
        ('GRID', (0,0), (-1,-1), 1, BORDER_COLOR),
        ('PADDING', (0,0), (-1,-1), 12),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
    ]))
    
    story.append(KeepTogether(sign_table))

    # Build the document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF successfully built: {filename}")

if __name__ == "__main__":
    build_pdf()
