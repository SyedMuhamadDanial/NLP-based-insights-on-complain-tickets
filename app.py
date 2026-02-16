import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from nlp_processor import NLPProcessor
from insights_engine import InsightsEngine
import os

# Page Config
st.set_page_config(page_title="Customer Insights AI", page_icon="🤖", layout="wide")

@st.cache_resource
def load_models():
    processor = NLPProcessor()
    engine = InsightsEngine(processor)
    return processor, engine

@st.cache_data
def load_data():
    if os.path.exists("customer_support_tickets.csv"):
        return pd.read_csv("customer_support_tickets.csv")
    else:
        st.error("Data file not found. Run generate_data.py first.")
        return pd.DataFrame()

processor, engine = load_models()
df = load_data()

st.title("🤖 Customer Support Insights System")
st.markdown("""
This system uses **Sentence Transformers** for semantic search and **K-Means Clustering** + **DeepSeek LLM** to identify and summarize recurring issues in customer support tickets.
""")

if not df.empty:
    # Sidebar
    st.sidebar.header("Settings")
    n_clusters = st.sidebar.slider("Number of Ticket Clusters", 2, 10, 5)
    
    if st.sidebar.button("Retrain Clustering Model"):
        st.cache_data.clear()

    # Main Tabs
    tab1, tab2, tab3 = st.tabs(["📊 Cluster Analysis", "🔍 Semantic Search", "📋 Raw Data"])

    # --- CLUSTER ANALYSIS ---
    with tab1:
        st.subheader("Topic Modeling & Clustering")
        
        with st.spinner("Generating embeddings and clustering tickets..."):
            # Embeddings are cached by the processor internally or we can cache here
            documents = df['text'].tolist()
            
            # Simple check to avoid re-clustering on every rerun if not needed
            if 'cluster' not in df.columns:
                 labels = engine.cluster_documents(documents, n_clusters=n_clusters)
                 df['cluster'] = labels
            
            # 2D Visualization (using PCA for simplicity if UMAP not identifying)
            # Actually, let's use the embeddings we just made
            masks = engine.processor.generate_embeddings(documents)
            
            # Reduce to 2D for plotting
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            components = pca.fit_transform(masks)
            
            df['x'] = components[:, 0]
            df['y'] = components[:, 1]
            
            fig = px.scatter(
                df, x='x', y='y', color='cluster',
                hover_data=['text', 'category'],
                title=f"Semantic Map of {len(df)} Support Tickets",
                template="plotly_dark",
                color_continuous_scale=px.colors.qualitative.Bold
            )
            st.plotly_chart(fig, use_container_width=True)
            
        # Cluster Insights
        st.subheader("Cluster Insights (DeepSeek Powered)")
        
        cols = st.columns(n_clusters)
        
        for i in range(n_clusters):
            with cols[i]:
                st.info(f"**Cluster {i}**")
                
                # Top Keywords
                keywords = engine.get_top_keywords(i, top_k=5)
                st.write(f"🏷️ *{', '.join(keywords)}*")
                
                # Ground Truth Breakdown
                cluster_df = df[df['cluster'] == i]
                top_cat = cluster_df['category'].mode()[0]
                st.write(f"📂 Most common: **{top_cat}**")
                
                # Summarize
                if st.button(f"Summarize Cluster {i}", key=f"btn_{i}"):
                    with st.spinner("Asking DeepSeek LLM..."):
                        summary = engine.generate_cluster_summary(i, method="deepseek")
                        st.success(summary)
                
                with st.expander("View Samples"):
                    st.write(cluster_df['text'].head(3).values)

    # --- SEMANTIC SEARCH ---
    with tab2:
        st.subheader("Semantic Search")
        query = st.text_input("Enter a query (e.g., 'package stolen' or 'app login failure')", "")
        
        if query:
            # Build index if not already (in memory for this demo)
            processor.build_index(df['text'].tolist(), df.to_dict('records'))
            
            results = processor.search(query, top_k=5)
            
            st.write(f"Found {len(results)} relevant tickets for **'{query}'**:")
            for r in results:
                with st.container():
                    st.write(f"**Score**: {r['score']:.4f}")
                    st.write(f"📝 {r['text']}")
                    st.caption(f"Category: {r['metadata']['category']} | Date: {r['metadata']['timestamp']}")
                    st.divider()

    # --- RAW DATA ---
    with tab3:
        st.dataframe(df)

else:
    st.warning("Please generate data first.")
