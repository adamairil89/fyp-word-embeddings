import streamlit as st
import pandas as pd
import altair as alt
import plotly.express as px
import altair as alt
import plotly.express as px
import os
from huggingface_hub import hf_hub_download
from gensim.models import KeyedVectors
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from predict import preprocess_text, create_document_embedding, process_user_input

# INITIAL PART
st.set_page_config(
    page_title="Comparison Analysis of Word Embedding Techniques in NLP",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded"
)

alt.theme.enable("dark")

# Cache the models to download and load them only once
@st.cache_resource
def load_models():
    repo_id = "adamairil09/nlp-word-embeddings-pruned"
    
    # 1. Safely check for a token; if not found, fallback to None
    hf_token = None
    if hasattr(st, "secrets") and "HF_TOKEN" in st.secrets:
        hf_token = st.secrets["HF_TOKEN"]
    else:
        hf_token = os.getenv("HF_TOKEN", None)

    files = [
        "fasttext_300.bin",
        "fasttext_300.bin.vectors.npy",
        "glove_300.bin",
        "glove_300.bin.vectors.npy",
        "word2vec_300.bin",
        "word2vec_300.bin.vectors.npy"
    ]

    # 2. Download files (works for public repos even when token is None)
    for file_name in files:
        hf_hub_download(repo_id=repo_id, filename=file_name, token=hf_token)

    fasttext_path = hf_hub_download(repo_id=repo_id, filename="fasttext_300.bin", token=hf_token)
    word2vec_path = hf_hub_download(repo_id=repo_id, filename="word2vec_300.bin", token=hf_token)
    glove_path = hf_hub_download(repo_id=repo_id, filename="glove_300.bin", token=hf_token)

    # 3. Load with memory mapping
    fasttext_model = KeyedVectors.load(fasttext_path, mmap='r')
    word2vec_model = KeyedVectors.load(word2vec_path, mmap='r')
    glove_model = KeyedVectors.load(glove_path, mmap='r')

    return fasttext_model, word2vec_model, glove_model

fasttext_model, word2vec_model, glove_model = load_models()

embedding_models = [('FastText', fasttext_model), 
                    ('Word2Vec', word2vec_model), 
                    ('GloVe', glove_model)]

classifiers = [('Naive Bayes', MultinomialNB()), 
               ('Logistic Regression', LogisticRegression()), 
               ('Random Forest', RandomForestClassifier())]

# Load CSV data
@st.cache_data
def load_domain_summary_table():
    df_ent = pd.read_csv("assets/Entertainment_summary.csv")
    df_lit = pd.read_csv("assets/Literature_summary.csv")
    df_new = pd.read_csv("assets/News_summary.csv")
    df_med = pd.read_csv("assets/Social Media_summary.csv")
    df_spo = pd.read_csv("assets/Sport_summary.csv")
    return df_ent, df_lit, df_new, df_med, df_spo

df_ent, df_lit, df_new, df_med, df_spo = load_domain_summary_table()

def line_space(num):
  for _ in range(num):
    st.write("")

# Read the Excel file
ent_sum = pd.read_csv('assets/Entertainment_summary.csv')
lit_sum = pd.read_csv('assets/Literature_summary.csv')
new_sum = pd.read_csv('assets/News_summary.csv')
med_sum = pd.read_csv('assets/Social Media_summary.csv')
spo_sum = pd.read_csv('assets/Sport_summary.csv')
fin_sum = pd.read_csv('assets/Final_summary.csv')

# def create_table_ent(user_text):
#     model_data = ['FastText + Logistic Regression', 'FastText + Naive Bayes', 'FastText + Random Forest', 'GloVe + Logistic Regression', 'GloVe + Naive Bayes', 'GloVe + Random Forest', 'Word2Vec + Logistic Regression', 'Word2Vec + Naive Bayes', 'Word2Vec + Random Forest']
#     answer_data = [user_text] * len(model_data)  # Replace with actual code

#     data = {'Model': model_data, 'Answer': answer_data}
#     df = pd.DataFrame(data)
#     st.table(df)

def create_table_ent(user_text):
    if user_text.strip():
        domain_name ="Entertainment"
        predictions = process_user_input(user_text, domain_name, embedding_models, classifiers)

        model_data = []
        answer_data = []
        for clf_name, embedding_predictions in predictions.items():
            for embedding_name, prediction in embedding_predictions.items():
                model_data.append(f"{clf_name} + {embedding_name}")
                answer_data.append(prediction)
    else:
        model_data = []
        answer_data = []
        for clf_name, _ in classifiers:
            for embedding_name, _ in embedding_models:
                model_data.append(f"{clf_name} + {embedding_name}")
                answer_data.append("")

    data = {'Model': model_data, 'Answer': answer_data}
    df = pd.DataFrame(data)
    st.table(df)

def create_table_lit(user_text):
    if user_text.strip():
        domain_name ="Literature"
        predictions = process_user_input(user_text, domain_name, embedding_models, classifiers)

        model_data = []
        answer_data = []
        for clf_name, embedding_predictions in predictions.items():
            for embedding_name, prediction in embedding_predictions.items():
                model_data.append(f"{clf_name} + {embedding_name}")
                answer_data.append(prediction)
    else:
        model_data = []
        answer_data = []
        for clf_name, _ in classifiers:
            for embedding_name, _ in embedding_models:
                model_data.append(f"{clf_name} + {embedding_name}")
                answer_data.append("")

    data = {'Model': model_data, 'Answer': answer_data}
    df = pd.DataFrame(data)
    st.table(df)

def create_table_new(user_text):
    if user_text.strip():
        domain_name ="News"
        predictions = process_user_input(user_text, domain_name, embedding_models, classifiers)

        model_data = []
        answer_data = []
        for clf_name, embedding_predictions in predictions.items():
            for embedding_name, prediction in embedding_predictions.items():
                model_data.append(f"{clf_name} + {embedding_name}")
                answer_data.append(prediction)
    else:
        model_data = []
        answer_data = []
        for clf_name, _ in classifiers:
            for embedding_name, _ in embedding_models:
                model_data.append(f"{clf_name} + {embedding_name}")
                answer_data.append("")

    data = {'Model': model_data, 'Answer': answer_data}
    df = pd.DataFrame(data)
    st.table(df)

def create_table_med(user_text):
    if user_text.strip():
        domain_name ="Social Media"
        predictions = process_user_input(user_text, domain_name, embedding_models, classifiers)

        model_data = []
        answer_data = []
        for clf_name, embedding_predictions in predictions.items():
            for embedding_name, prediction in embedding_predictions.items():
                model_data.append(f"{clf_name} + {embedding_name}")
                answer_data.append(prediction)
    else:
        model_data = []
        answer_data = []
        for clf_name, _ in classifiers:
            for embedding_name, _ in embedding_models:
                model_data.append(f"{clf_name} + {embedding_name}")
                answer_data.append("")

    data = {'Model': model_data, 'Answer': answer_data}
    df = pd.DataFrame(data)
    st.table(df)

def create_table_spo(user_text):
    if user_text.strip():
        domain_name ="Sport"
        predictions = process_user_input(user_text, domain_name, embedding_models, classifiers)

        model_data = []
        answer_data = []
        for clf_name, embedding_predictions in predictions.items():
            for embedding_name, prediction in embedding_predictions.items():
                model_data.append(f"{clf_name} + {embedding_name}")
                answer_data.append(prediction)
    else:
        model_data = []
        answer_data = []
        for clf_name, _ in classifiers:
            for embedding_name, _ in embedding_models:
                model_data.append(f"{clf_name} + {embedding_name}")
                answer_data.append("")

    data = {'Model': model_data, 'Answer': answer_data}
    df = pd.DataFrame(data)
    st.table(df)

# MAIN PART
with st.sidebar:
    st.title('💻 Comparison Analysis of Word Embedding Techniques in NLP')
    selected_page = st.radio("Choose a Page", ("Pipechart & Research Scope", "Confusion Matrix & Real-Time Testing", "Models Comparison & Final Result"))


# Display content based on selected page
### PAGE 1 ### PAGE 1 ### PAGE 1 ### PAGE 1 ### PAGE 1 ### PAGE 1 ### PAGE 1
### PAGE 1 ### PAGE 1 ### PAGE 1 ### PAGE 1 ### PAGE 1 ### PAGE 1 ### PAGE 1
### PAGE 1 ### PAGE 1 ### PAGE 1 ### PAGE 1 ### PAGE 1 ### PAGE 1 ### PAGE 1

if selected_page == "Pipechart & Research Scope":
    st.markdown("<h1 style='text-align: center;'>Pipechart</h1>", unsafe_allow_html=True)
    
    st.markdown(
        "<p style='text-align: justify; font-size:18px; line-height: 1.6;'>"
        "This is a research and analysis project called Comparative Analysis of Word Embedding in Natural "
        "Language Processing (NLP). To compare the word embeddings, an experimental setup was conducted. "
        "Below is the pipe chart representing the overall pipeline workflow. An explanation of each process "
        "is provided below the figure."
        "</p>", 
        unsafe_allow_html=True
    )
    
    # Responsive image container
    st.image("assets/flowchart_dashboard_dark.png", use_column_width=True)
    st.divider()

    # Workflow Steps in 2 clean balanced columns
    pc1, pc2 = st.columns(2, gap='large')
    with pc1:
        st.markdown(
            """
            <div style='font-size: 16px; line-height: 1.6;'>
            <p><b>1) Start/End:</b> Circle shape where the flow begins and concludes. At initialization, domain dataset index [d], word embedding [w], and classifier [c] start at index 1.</p>
            <p><b>2) Domain Dataset:</b> Diamond checkpoint where a 2000-row domain dataset is processed (1: Entertainment, 2: Literature, 3: News, 4: Social Media, 5: Sports).</p>
            <p><b>3) Preprocess Data:</b> Arrow shape taking 70% of dataset X for text cleaning (lowercasing, punctuation/whitespace removal, stopword removal, tokenization, lemmatization).</p>
            <p><b>4) Word Embedding:</b> Diamond checkpoint selecting one embedding model (1: FastText, 2: GloVe, 3: Word2Vec).</p>
            <p><b>5) Create Document Embedding:</b> Vectorizes documents using mutually existing vocabulary between text X and the selected embedding model.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with pc2:
        st.markdown(
            """
            <div style='font-size: 16px; line-height: 1.6;'>
            <p><b>6) Classifier:</b> Diamond checkpoint selecting the active classifier (1: Logistic Regression, 2: Naïve Bayes, 3: Random Forest).</p>
            <p><b>7) Train Model:</b> Trains the selected classifier using vectorized features from dataset X.</p>
            <p><b>8) Test Model:</b> Evaluates the trained model against the 30% unseen test split (y).</p>
            <p><b>9) Evaluate Model:</b> Generates confusion matrices and computes accuracy, precision, recall, and F1-score.</p>
            <p><b>10) Record Confusion Matrix:</b> Cylinder shape storing metrics and matrices into persistent summary tables.</p>
            </div>
            """,
            unsafe_allow_html=True
        )    

    st.divider()
    st.markdown("<h1 style='text-align: center;'>Research Scope</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p style='text-align: center; font-size:18px;'>"
        "The research scope is organized across 3 dimensions: Word Embeddings, Domain Datasets, and Classifiers."
        "</p>", 
        unsafe_allow_html=True
    )
    
    # Helper function for uniform donut styling
    def create_scope_donut(df, val_col, name_col, center_title, font_size=18):
        fig = px.pie(df, values=val_col, names=name_col, hole=0.6)
        fig.update_layout(
            showlegend=False,
            height=260,
            margin=dict(t=10, b=10, l=10, r=10)
        )
        fig.add_annotation(text=center_title, x=0.5, y=0.5, showarrow=False, font=dict(size=font_size, color="white"))
        return fig

    # --- SECTION 1: WORD EMBEDDINGS ---
    st.markdown("<h3 style='text-align: center; margin-top: 20px;'>Word Embedding Models</h3>", unsafe_allow_html=True)
    we_col1, we_col2, we_col3 = st.columns(3, gap='medium')

    with we_col1:
        df_ft = pd.DataFrame({'Origin': ['Facebook'], 'Since': [2016]})
        st.plotly_chart(create_scope_donut(df_ft, 'Since', 'Origin', 'FastText', 20), use_container_width=True)
        st.caption("<p style='text-align:center;'>Origin: Facebook (2016)</p>", unsafe_allow_html=True)

    with we_col2:
        df_gv = pd.DataFrame({'Origin': ['Stanford'], 'Since': [2014]})
        st.plotly_chart(create_scope_donut(df_gv, 'Since', 'Origin', 'GloVe', 20), use_container_width=True)
        st.caption("<p style='text-align:center;'>Origin: Stanford (2014)</p>", unsafe_allow_html=True)

    with we_col3:
        df_w2v = pd.DataFrame({'Origin': ['Google'], 'Since': [2013]})
        st.plotly_chart(create_scope_donut(df_w2v, 'Since', 'Origin', 'Word2Vec', 20), use_container_width=True)
        st.caption("<p style='text-align:center;'>Origin: Google (2013)</p>", unsafe_allow_html=True)

    # --- SECTION 2: DOMAIN DATASETS ---
    st.markdown("<h3 style='text-align: center; margin-top: 25px;'>Domain Datasets (Class Distribution)</h3>", unsafe_allow_html=True)
    ds1, ds2, ds3, ds4, ds5 = st.columns(5, gap='small')

    with ds1:
        df_d1 = pd.DataFrame({'Class': ['Negative', 'Positive'], 'Row': [989, 1011]})
        st.plotly_chart(create_scope_donut(df_d1, 'Row', 'Class', 'Entertainment', 14), use_container_width=True)
        st.caption("<p style='text-align:center;'>2 Classes (2,000 rows)</p>", unsafe_allow_html=True)

    with ds2:
        df_d2 = pd.DataFrame({'Class': ['Anger', 'Fear', 'Joy', 'Love', 'Sadness', 'Surprise'], 'Row': [245, 551, 535, 159, 323, 187]})
        st.plotly_chart(create_scope_donut(df_d2, 'Row', 'Class', 'Literature', 14), use_container_width=True)
        st.caption("<p style='text-align:center;'>6 Classes (2,000 rows)</p>", unsafe_allow_html=True)

    with ds3:
        df_d3 = pd.DataFrame({'Class': ['Real', 'Fake'], 'Row': [589, 1411]})
        st.plotly_chart(create_scope_donut(df_d3, 'Row', 'Class', 'News', 14), use_container_width=True)
        st.caption("<p style='text-align:center;'>2 Classes (2,000 rows)</p>", unsafe_allow_html=True)

    with ds4:
        df_d4 = pd.DataFrame({'Class': ['Irrelevant', 'Neutral', 'Negative', 'Positive'], 'Row': [330, 433, 603, 634]})
        st.plotly_chart(create_scope_donut(df_d4, 'Row', 'Class', 'Social Media', 13), use_container_width=True)
        st.caption("<p style='text-align:center;'>4 Classes (2,000 rows)</p>", unsafe_allow_html=True)

    with ds5:
        df_d5 = pd.DataFrame({'Class': ['Archery', 'Athletics', 'Badminton', 'Esports', 'Swimming'], 'Row': [396, 399, 396, 403, 406]})
        st.plotly_chart(create_scope_donut(df_d5, 'Row', 'Class', 'Sports', 14), use_container_width=True)
        st.caption("<p style='text-align:center;'>5 Classes (2,000 rows)</p>", unsafe_allow_html=True)

    # --- SECTION 3: CLASSIFIERS ---
    st.markdown("<h3 style='text-align: center; margin-top: 25px;'>Classification Algorithms</h3>", unsafe_allow_html=True)
    cs_col1, cs_col2, cs_col3 = st.columns(3, gap='medium')

    with cs_col1:
        df_lr = pd.DataFrame({'Origin': ['Berkson'], 'Since': [1944]})
        st.plotly_chart(create_scope_donut(df_lr, 'Since', 'Origin', 'Logistic<br>Regression', 17), use_container_width=True)
        st.caption("<p style='text-align:center;'>Joseph Berkson (1944)</p>", unsafe_allow_html=True)

    with cs_col2:
        df_nb = pd.DataFrame({'Origin': ['Pierre-Simon Laplace'], 'Since': [1960]})
        st.plotly_chart(create_scope_donut(df_nb, 'Since', 'Origin', 'Naive<br>Bayes', 17), use_container_width=True)
        st.caption("<p style='text-align:center;'>Laplace / Bayes Rule</p>", unsafe_allow_html=True)

    with cs_col3:
        df_rf = pd.DataFrame({'Origin': ['Leo Breiman'], 'Since': [2001]})
        st.plotly_chart(create_scope_donut(df_rf, 'Since', 'Origin', 'Random<br>Forest', 17), use_container_width=True)
        st.caption("<p style='text-align:center;'>Leo Breiman (2001)</p>", unsafe_allow_html=True)


### PAGE 2 ### PAGE 2 ### PAGE 2 ### PAGE 2 ### PAGE 2 ### PAGE 2 ### PAGE 2
### PAGE 2 ### PAGE 2 ### PAGE 2 ### PAGE 2 ### PAGE 2 ### PAGE 2 ### PAGE 2
### PAGE 2 ### PAGE 2 ### PAGE 2 ### PAGE 2 ### PAGE 2 ### PAGE 2 ### PAGE 2

elif selected_page == "Confusion Matrix & Real-Time Testing":
    st.markdown("<h1 style='text-align: center;'>Confusion Matrix & Real-Time Testing</h1>", unsafe_allow_html=True)
    
    st.markdown(
        "<p style='text-align: justify; font-size:18px; line-height: 1.6;'>"
        "Evaluate the experimental results across all five domains. The confusion matrices display the performance "
        "of each Word Embedding and Classifier combination. Use the real-time testing panel to input custom text "
        "and observe instant predictions across all trained models."
        "</p>", 
        unsafe_allow_html=True
    )
    st.divider()

    # Reusable Component for Domain Sections
    def render_domain_section(domain_title, domain_key, prefix, desc_text, label_items, create_table_func):
        st.markdown(f"<h2 style='text-align: center; margin-bottom: 20px;'>{domain_title}</h2>", unsafe_allow_html=True)
        
        col_matrix, col_test = st.columns((3.8, 2.7), gap='large')

        with col_matrix:
            st.markdown("<h4 style='text-align: center; margin-bottom: 10px;'>Model Confusion Matrices</h4>", unsafe_allow_html=True)
            
            # --- Header Row (Column Names) ---
            h_lbl, h_ft, h_gv, h_w2v = st.columns((1.0, 1.8, 1.8, 1.8), gap='small')
            with h_ft:
                st.markdown("<p style='text-align: center; font-weight: bold; margin: 0;'>FastText</p>", unsafe_allow_html=True)
            with h_gv:
                st.markdown("<p style='text-align: center; font-weight: bold; margin: 0;'>GloVe</p>", unsafe_allow_html=True)
            with h_w2v:
                st.markdown("<p style='text-align: center; font-weight: bold; margin: 0;'>Word2Vec</p>", unsafe_allow_html=True)

            # --- Row 1: Naive Bayes ---
            r1_lbl, r1_ft, r1_gv, r1_w2v = st.columns((1.0, 1.8, 1.8, 1.8), gap='small')
            with r1_lbl:
                st.markdown("<div style='display: flex; height: 100%; align-items: center; justify-content: center; font-weight: bold; font-size: 14px; text-align: center; margin-top: 35%;'>Naive<br>Bayes</div>", unsafe_allow_html=True)
            with r1_ft:
                st.image(f"conf_matrix/{prefix}/{prefix[0]}FN.jpg", use_column_width=True)
            with r1_gv:
                st.image(f"conf_matrix/{prefix}/{prefix[0]}GN.jpg", use_column_width=True)
            with r1_w2v:
                st.image(f"conf_matrix/{prefix}/{prefix[0]}WN.jpg", use_column_width=True)

            # --- Row 2: Logistic Regression ---
            r2_lbl, r2_ft, r2_gv, r2_w2v = st.columns((1.0, 1.8, 1.8, 1.8), gap='small')
            with r2_lbl:
                st.markdown("<div style='display: flex; height: 100%; align-items: center; justify-content: center; font-weight: bold; font-size: 14px; text-align: center; margin-top: 35%;'>Logistic<br>Regression</div>", unsafe_allow_html=True)
            with r2_ft:
                st.image(f"conf_matrix/{prefix}/{prefix[0]}FL.jpg", use_column_width=True)
            with r2_gv:
                st.image(f"conf_matrix/{prefix}/{prefix[0]}GL.jpg", use_column_width=True)
            with r2_w2v:
                st.image(f"conf_matrix/{prefix}/{prefix[0]}WL.jpg", use_column_width=True)

            # --- Row 3: Random Forest ---
            r3_lbl, r3_ft, r3_gv, r3_w2v = st.columns((1.0, 1.8, 1.8, 1.8), gap='small')
            with r3_lbl:
                st.markdown("<div style='display: flex; height: 100%; align-items: center; justify-content: center; font-weight: bold; font-size: 14px; text-align: center; margin-top: 35%;'>Random<br>Forest</div>", unsafe_allow_html=True)
            with r3_ft:
                st.image(f"conf_matrix/{prefix}/{prefix[0]}FR.jpg", use_column_width=True)
            with r3_gv:
                st.image(f"conf_matrix/{prefix}/{prefix[0]}GR.jpg", use_column_width=True)
            with r3_w2v:
                st.image(f"conf_matrix/{prefix}/{prefix[0]}WR.jpg", use_column_width=True)

        with col_test:
            st.markdown("<h4 style='text-align: center;'>Real-Time Inference</h4>", unsafe_allow_html=True)
            user_input = st.text_input(f"Enter sample {domain_title.lower()} text:", "", key=domain_key, placeholder="Type here and press Enter...")
            
            create_table_func(user_input)

            # Domain Description Card
            labels_html = "".join([f"<li><b>{lbl}</b></li>" for lbl in label_items])
            st.markdown(
                f"""
                <div style='background-color: rgba(255, 255, 255, 0.05); padding: 15px; border-radius: 8px; margin-top: 15px;'>
                    <p style='font-size: 15px; line-height: 1.5; margin-bottom: 8px;'>{desc_text}</p>
                    <p style='font-size: 15px; font-weight: bold; margin-bottom: 5px;'>Target Classes:</p>
                    <ul style='font-size: 14px; margin-bottom: 0px;'>
                        {labels_html}
                    </ul>
                </div>
                """, 
                unsafe_allow_html=True
            )

        st.divider()

    # --- 1. ENTERTAINMENT ---
    render_domain_section(
        domain_title="Entertainment",
        domain_key="ent",
        prefix="Ent",
        desc_text="The <b>Entertainment</b> domain dataset contains 2,000 movie reviews labelled by sentiment polarity.",
        label_items=["Positive", "Negative"],
        create_table_func=create_table_ent
    )

    # --- 2. LITERATURE ---
    render_domain_section(
        domain_title="Literature",
        domain_key="lit",
        prefix="Lit",
        desc_text="The <b>Literature</b> domain dataset contains 2,000 poem excerpts classified across emotional expressions.",
        label_items=["Anger", "Fear", "Joy", "Love", "Sadness", "Surprise"],
        create_table_func=create_table_lit
    )

    # --- 3. NEWS ---
    render_domain_section(
        domain_title="News",
        domain_key="new",
        prefix="New",
        desc_text="The <b>News</b> domain dataset contains 2,000 news clippings evaluated for factual authenticity.",
        label_items=["Real", "Fake"],
        create_table_func=create_table_new
    )

    # --- 4. SOCIAL MEDIA ---
    render_domain_section(
        domain_title="Social Media",
        domain_key="med",
        prefix="Med",
        desc_text="The <b>Social Media</b> domain dataset contains 2,000 microblog posts (X/Twitter) classified by sentiment tone.",
        label_items=["Positive", "Negative", "Neutral", "Irrelevant"],
        create_table_func=create_table_med
    )

    # --- 5. SPORTS ---
    render_domain_section(
        domain_title="Sports",
        domain_key="spo",
        prefix="Spo",
        desc_text="The <b>Sports</b> domain dataset contains 2,000 headline articles classified into respective sports disciplines.",
        label_items=["Archery", "Athletics", "Badminton", "Esports", "Swimming"],
        create_table_func=create_table_spo
    )

### PAGE 3 ### PAGE 3 ### PAGE 3 ### PAGE 3 ### PAGE 3 ### PAGE 3 ### PAGE 3
### PAGE 3 ### PAGE 3 ### PAGE 3 ### PAGE 3 ### PAGE 3 ### PAGE 3 ### PAGE 3
### PAGE 3 ### PAGE 3 ### PAGE 3 ### PAGE 3 ### PAGE 3 ### PAGE 3 ### PAGE 3


elif selected_page == "Models Comparison & Final Result":
    st.markdown("<h1 style='text-align: center;'>Models Comparison</h1>", unsafe_allow_html=True)
    
    st.markdown(
        "<p style='text-align: justify; font-size:18px; line-height: 1.6;'>"
        "This section highlights the comparative evaluation across all experimental domains. For each domain, "
        "the model achieving the highest aggregate metric performance (Accuracy, Precision, Recall, F1-score) "
        "is identified. Summary data tables and stacked performance charts display granular performance benchmarks."
        "</p>", 
        unsafe_allow_html=True
    )
    st.divider()

    # Reusable Component to render each domain row aligned across 3 columns
    def render_comparison_domain(domain_title, best_embedding, best_classifier, summary_df, chart_path):
        st.markdown(f"<h2 style='text-align: center; margin-bottom: 15px;'>{domain_title} Domain</h2>", unsafe_allow_html=True)
        
        c_model, c_table, c_chart = st.columns((1.1, 1.8, 1.8), gap='medium')

        with c_model:
            st.markdown("<h4 style='text-align: center;'>Best Model</h4>", unsafe_allow_html=True)
            st.markdown(
                f"<p style='text-align: justify; font-size: 15px; line-height: 1.5;'>"
                f"For the <b>{domain_title}</b> domain, the following combination demonstrates the highest overall capability:"
                f"</p>",
                unsafe_allow_html=True
            )
            df_best = pd.DataFrame({
                'Word Embedding': [best_embedding],
                'Classifier': [best_classifier]
            })
            st.table(df_best)

        with c_table:
            st.markdown("<h4 style='text-align: center;'>Performance Summary</h4>", unsafe_allow_html=True)
            st.dataframe(summary_df, use_container_width=True)

        with c_chart:
            st.markdown("<h4 style='text-align: center;'>Stacked Metric Chart</h4>", unsafe_allow_html=True)
            st.image(chart_path, use_column_width=True)

        st.divider()

    # --- 1. ENTERTAINMENT ---
    render_comparison_domain(
        domain_title="Entertainment",
        best_embedding="FastText",
        best_classifier="Random Forest",
        summary_df=ent_sum,
        chart_path="stacked_bar_charts/Ent_bar.jpg"
    )

    # --- 2. LITERATURE ---
    render_comparison_domain(
        domain_title="Literature",
        best_embedding="GloVe",
        best_classifier="Random Forest",
        summary_df=lit_sum,
        chart_path="stacked_bar_charts/Lit_bar.jpg"
    )

    # --- 3. NEWS ---
    render_comparison_domain(
        domain_title="News",
        best_embedding="GloVe",
        best_classifier="Logistic Regression",
        summary_df=new_sum,
        chart_path="stacked_bar_charts/New_bar.jpg"
    )

    # --- 4. SOCIAL MEDIA ---
    render_comparison_domain(
        domain_title="Social Media",
        best_embedding="Word2Vec",
        best_classifier="Random Forest",
        summary_df=med_sum,
        chart_path="stacked_bar_charts/Med_bar.jpg"
    )

    # --- 5. SPORTS ---
    render_comparison_domain(
        domain_title="Sports",
        best_embedding="GloVe",
        best_classifier="Logistic Regression",
        summary_df=spo_sum,
        chart_path="stacked_bar_charts/Spo_bar.jpg"
    )

    # --- FINAL OVERALL RESULT SECTION ---
    st.markdown("<h1 style='text-align: center; margin-top: 20px;'>Final Result</h1>", unsafe_allow_html=True)
    
    st.markdown(
        "<p style='text-align: center; font-size: 18px; margin-bottom: 25px;'>"
        "The all-rounder baseline models aggregated across all 5 experimental domains."
        "</p>", 
        unsafe_allow_html=True
    )
    
    fn1, fn2 = st.columns((1.5, 2.0), gap='large')

    with fn1:
        st.markdown("<h4 style='text-align: center;'>Overall Champion Models</h4>", unsafe_allow_html=True)
        st.markdown(
            "<p style='text-align: justify; font-size: 15px; line-height: 1.5;'>"
            "Selected based on cumulative performance and frequency across the five domain benchmarks."
            "</p>", 
            unsafe_allow_html=True
        )
        final_best_data = {
            'Category': ['Word Embedding', 'Classifier', 'Word Embedding + Classifier'],
            'Best Model': ['GloVe', 'Random Forest', 'GloVe + Logistic Regression']
        }
        st.table(pd.DataFrame(final_best_data))
    
    with fn2:
        st.markdown("<h4 style='text-align: center;'>Final Aggregate Summary Table</h4>", unsafe_allow_html=True)
        st.dataframe(fin_sum, use_container_width=True)

else:
    st.write("Please select a page from the sidebar.")
