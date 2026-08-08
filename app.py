import streamlit as st
import matplotlib.pyplot as plt
import networkx as nx
from ocr_engine import extract_text
from ie_pipeline import process_bill_text

st.set_page_config(page_title="Utility Bill IE System", layout="wide")
st.title(" Utility Bill Information Extraction Dashboard")

uploaded_file = st.file_uploader(
    "Upload Utility Bill (PNG, JPG, or PDF)", 
    type=["png", "jpg", "jpeg", "pdf"]
)

if uploaded_file:
    with st.spinner("Processing document and generating entity graphs..."):
        try:
            image_bytes = uploaded_file.read()
            text = extract_text(image_bytes, uploaded_file.type)
            
            if not text.strip():
                st.error("No text detected. Please upload a clearer image or document.")
            else:
                df_pos, df_entities, df_relations, df_events, G_rel, G_temp = process_bill_text(text)

                st.success("Extraction Complete!")
                
                # --- Tabular Data Deliverables ---
                c1, c2 = st.columns(2)
                with c1:
                    st.subheader("1. Named Entities")
                    st.dataframe(df_entities, use_container_width=True)
                    
                    st.subheader("2. Entity Relations")
                    st.dataframe(df_relations, use_container_width=True)

                with c2:
                    st.subheader("3. Event Sequence Timeline")
                    st.dataframe(df_events, use_container_width=True)

                st.markdown("---")

                # --- Visual Graph Deliverables ---
                g1, g2 = st.columns(2)
                
                with g1:
                    st.subheader("4. Entity & Relation Diagram (Knowledge Graph)")
                    if len(G_rel.nodes) > 0:
                        fig1, ax1 = plt.subplots(figsize=(6, 4))
                        pos1 = nx.spring_layout(G_rel, k=0.9, seed=42)
                        
                        # Draw nodes and edges
                        nx.draw_networkx_nodes(G_rel, pos1, node_color='lightgreen', node_size=2500, ax=ax1)
                        nx.draw_networkx_edges(G_rel, pos1, edge_color='gray', arrows=True, arrowsize=15, ax=ax1)
                        nx.draw_networkx_labels(G_rel, pos1, font_size=8, font_weight='bold', ax=ax1)
                        
                        # Draw edge relation labels
                        edge_labels1 = nx.get_edge_attributes(G_rel, 'label')
                        nx.draw_networkx_edge_labels(G_rel, pos1, edge_labels=edge_labels1, font_size=7, ax=ax1)
                        
                        plt.axis('off')
                        st.pyplot(fig1)
                    else:
                        st.info("No explicit entity relationships extracted to draw diagram.")

                with g2:
                    st.subheader("5. Temporal Event DAG")
                    if len(G_temp.nodes) > 0:
                        fig2, ax2 = plt.subplots(figsize=(6, 4))
                        pos2 = nx.spring_layout(G_temp, k=0.9, seed=42)
                        
                        # Draw nodes and edges
                        nx.draw_networkx_nodes(G_temp, pos2, node_color='skyblue', node_size=2500, ax=ax2)
                        nx.draw_networkx_edges(G_temp, pos2, edge_color='blue', arrows=True, arrowsize=15, ax=ax2)
                        nx.draw_networkx_labels(G_temp, pos2, font_size=8, font_weight='bold', ax=ax2)
                        
                        # Draw edge relation labels
                        edge_labels2 = nx.get_edge_attributes(G_temp, 'label')
                        nx.draw_networkx_edge_labels(G_temp, pos2, edge_labels=edge_labels2, font_size=7, ax=ax2)
                        
                        plt.axis('off')
                        st.pyplot(fig2)
                    else:
                        st.info("No dated events found to build temporal graph.")

                # --- Expanders for extra details ---
                with st.expander("Show Extracted Raw OCR Text"):
                    st.text(text)

                with st.expander("Show Parts-of-Speech (POS) Breakdown"):
                    st.dataframe(df_pos, use_container_width=True)

        except Exception as e:
            st.error(f"Error executing pipeline: {e}")