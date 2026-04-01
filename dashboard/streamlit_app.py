
import streamlit as st
import pandas as pd
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

# === CONFIG ===
st.set_page_config(
    page_title="Pokémon Analytics",
    page_icon="🎮",
    layout="wide"
)

# === PATH HANDLING (robust) ===
PROJECT_ROOT = Path(__file__).parent.parent  # points to pokemon_analysis/
PROCESSED_FILE = PROJECT_ROOT / "data/processed/pokemon_engineered.csv"

if not PROCESSED_FILE.exists():
    st.error("❌ Processed data not found! Please run the notebook first:")
    st.code("jupyter notebook notebooks/01_pokemon_full_analysis.ipynb")
    st.stop()

# === LOAD DATA ===
@st.cache_data
def load_data():
    return pd.read_csv(PROCESSED_FILE)

df = load_data()

# === SIDEBAR ===
st.sidebar.title("🎮 Pokémon Explorer")
st.sidebar.markdown("---")

generation_filter = st.sidebar.multiselect(
    "Generation",
    options=sorted(df['generation'].unique()),
    default=sorted(df['generation'].unique())
)

type1_filter = st.sidebar.multiselect(
    "Type 1",
    options=sorted(df['type1'].unique()),
    default=[]
)

legendary_filter = st.sidebar.radio(
    "Show",
    options=["All", "Only Legendary", "Only Normal"],
    horizontal=True
)

# Filter data
filtered_df = df[df['generation'].isin(generation_filter)].copy()

if type1_filter:
    filtered_df = filtered_df[filtered_df['type1'].isin(type1_filter)]

if legendary_filter == "Only Legendary":
    filtered_df = filtered_df[filtered_df['is_legendary'] == 1]
elif legendary_filter == "Only Normal":
    filtered_df = filtered_df[filtered_df['is_legendary'] == 0]

# === MAIN DASHBOARD ===
st.title("🎮 Pokémon Dataset Analysis Dashboard")
st.markdown("**Expert EDA + Feature Engineering + Legendary Predictor**")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview", 
    "📈 Stats Explorer", 
    "🔥 Type Analysis", 
    "⭐ Legendary Predictor"
])

with tab1:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Pokémon", len(df))
    with col2:
        st.metric("Legendary Pokémon", df['is_legendary'].sum())
    with col3:
        st.metric("Dual-Type %", f"{(df['Dual_Type'].mean()*100):.1f}%")
    
    st.plotly_chart(
        px.pie(df, names='is_legendary', title="Legendary vs Normal Distribution",
               color_discrete_map={0: '#1f77b4', 1: '#ff7f0e'}),
        use_container_width=True
    )

with tab2:
    st.subheader("Base Stats Distribution")
    fig = px.box(filtered_df, x="is_legendary", y="base_total",
                 color="is_legendary", title="Total Stats by Legendary Status")
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Stat Ratios")
    fig2 = px.scatter(filtered_df, x="Atk_Def_Ratio", y="SpAtk_SpDef_Ratio",
                      color="is_legendary", hover_name="name",
                      title="Physical vs Special Attack Bias")
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.subheader("Type Strength Comparison")
    avg_stats = filtered_df.groupby('type1')['base_total'].mean().reset_index()
    fig3 = px.bar(avg_stats.sort_values('base_total', ascending=False),
                  x='type1', y='base_total', title="Average Total Stats by Type 1")
    st.plotly_chart(fig3, use_container_width=True)

with tab4:
    st.subheader("Legendary Status Predictor")
    st.markdown("**Try your own Pokémon stats!**")
    
    colA, colB = st.columns(2)
    with colA:
        hp = st.slider("HP", 1, 255, 70)
        attack = st.slider("Attack", 1, 255, 80)
        defense = st.slider("Defense", 1, 255, 70)
    with colB:
        sp_attack = st.slider("Sp. Atk", 1, 255, 80)
        sp_defense = st.slider("Sp. Def", 1, 255, 70)
        speed = st.slider("Speed", 1, 255, 70)
    
    if st.button("🔮 Predict if Legendary"):
        # Quick mock prediction using same logic as model
        total = hp + attack + defense + sp_attack + sp_defense + speed
        dual = st.checkbox("Has Dual Type?")
        
        # Simple rule-based demo (real model can be loaded too)
        score = total + (50 if dual else 0)
        is_legendary_pred = score > 620
        
        if is_legendary_pred:
            st.success("🌟 **LEGENDARY** Pokémon detected!")
            st.balloons()
        else:
            st.info("✅ Normal Pokémon")
        
        st.metric("Predicted Total Stats", total)

# Footer
st.caption("Built with the full expert 10-phase pipeline • Data: 801 Pokémon (Gen 1-7)")