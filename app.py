import streamlit as st
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from hmm_logic import HMM  # Import your class

# --- CONFIGURATION ---
st.set_page_config(page_title="Chess Phase Predictor", page_icon="♟️")

# Constants from your notebook
N_FEATURES = 4447 
STATE_NAMES = {0: "Opening", 1: "Middlegame", 2: "Endgame"}
STATE_COLORS = {0: "#FFD700", 1: "#FF6347", 2: "#4169E1"} # Gold, Tomato, RoyalBlue

# --- HELPER FUNCTIONS ---

def encode_move(move_str, n_features):
    """
    Replicates the encoding logic from the notebook (Cell 8).
    Uses hash(tuple(obs)) % n_features.
    """
    # In the notebook, the input to hash was the move string
    try:
        # We wrap in tuple because your notebook code did `hash(tuple(obs))`
        # If obs is a string 'e4', tuple('e4') is ('e', '4')
        return hash(tuple(move_str)) % n_features
    except:
        return 0

@st.cache_resource
def load_trained_model():
    """Loads the model and reconstructs the HMM object."""
    try:
        with open('trained_hmm_model.pkl', 'rb') as f:
            params = pickle.load(f)
        
        # Initialize new model
        model = HMM(params['n_states'], params['n_observations'])
        # Restore parameters
        model.start_prob = params['start_prob']
        model.trans_prob = params['trans_prob']
        model.emit_prob = params['emit_prob']
        return model
    except FileNotFoundError:
        st.error("Model file 'trained_hmm_model.pkl' not found. Please upload it.")
        return None

# --- MAIN UI ---
st.title("♟️ Chess Game Phase Detector")
st.markdown("""
This app uses a **Hidden Markov Model (HMM)** built from scratch to analyze chess moves 
and detect which phase of the game is currently being played:
**Opening**, **Middlegame**, or **Endgame**.
""")

# Load Model
model = load_trained_model()

if model:
    # Input Section
    st.subheader("Enter Chess Moves")
    default_game = "d4 d5 c4 c6 cxd5 e6 dxe6 fxe6 Nf3 Bb4+ Nc3 Ba5"
    user_input = st.text_area("Paste PGN or move list (space separated)", default_game, height=100)

    if st.button("Analyze Game"):
        if not user_input.strip():
            st.warning("Please enter some moves.")
        else:
            # 1. Preprocess Input
            moves = user_input.strip().split()
            
            # 2. Encode Moves (Using the hash method from training)
            encoded_seq = [encode_move(m, N_FEATURES) for m in moves]
            
            # 3. Predict
            try:
                # We use viterbi as defined in your notebook
                path, log_prob = model.viterbi(encoded_seq)
                
                # 4. Display Results
                st.success(f"Analysis Complete! (Log Probability: {log_prob:.2f})")
                
                # Create a DataFrame for visualization
                df_res = pd.DataFrame({
                    "Move Number": range(1, len(moves) + 1),
                    "Move": moves,
                    "Phase ID": path,
                    "Phase": [STATE_NAMES[p] for p in path]
                })

                # --- Visual 1: Game Phase Bar ---
                st.subheader("Game Timeline")
                # Create a simple color bar using HTML/CSS for quick scanning
                html_bar = ""
                for phase_id in path:
                    color = STATE_COLORS[phase_id]
                    html_bar += f"<div style='background-color:{color}; width:10px; height:30px; display:inline-block; margin-right:1px;' title='{STATE_NAMES[phase_id]}'></div>"
                st.markdown(html_bar, unsafe_allow_html=True)
                st.caption("Yellow: Opening | Red: Middlegame | Blue: Endgame")

                # --- Visual 2: Detailed Table ---
                st.subheader("Move-by-Move Analysis")
                
                # Helper to color the table
                def color_phases(val):
                    color = 'white'
                    if val == "Opening": color = '#FFFACD' # LemonChiffon
                    elif val == "Middlegame": color = '#FFE4E1' # MistyRose
                    elif val == "Endgame": color = '#E6E6FA' # Lavender
                    return f'background-color: {color}'

                st.dataframe(df_res.style.map(color_phases, subset=['Phase']), use_container_width=True)

                # --- Visual 3: Statistics ---
                st.subheader("Phase Distribution")
                counts = df_res['Phase'].value_counts()
                
                fig, ax = plt.subplots(figsize=(6, 4))
                colors = [STATE_COLORS[k] for k in sorted(STATE_COLORS)]
                # Ensure colors match the phases present
                sns.barplot(x=counts.index, y=counts.values, palette="viridis", ax=ax)
                st.pyplot(fig)

            except Exception as e:
                st.error(f"An error occurred during processing: {e}")