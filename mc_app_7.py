import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy.spatial import distance

# --- 1. SETUP & REAL-WORLD US DATA (WITH 2020 CENSUS 538 EVs) ---
us_data = {
    "AL": {"Pop": 5108000, "Ideo": 0.5, "EV": 9}, "AK": {"Pop": 733000, "Ideo": 0.3, "EV": 3},
    "AZ": {"Pop": 7431000, "Ideo": 0.0, "EV": 11}, "AR": {"Pop": 3067000, "Ideo": 0.5, "EV": 6},
    "CA": {"Pop": 38965000,"Ideo":-0.6, "EV": 54}, "CO": {"Pop": 5877000, "Ideo": -0.2, "EV": 10},
    "CT": {"Pop": 3617000, "Ideo":-0.3, "EV": 7}, "DE": {"Pop": 1031000, "Ideo": -0.3, "EV": 3},
    "FL": {"Pop": 22610000,"Ideo": 0.2, "EV": 30}, "GA": {"Pop": 11029000,"Ideo": 0.0, "EV": 16},
    "HI": {"Pop": 1435000, "Ideo":-0.6, "EV": 4}, "ID": {"Pop": 1964000, "Ideo": 0.5, "EV": 4},
    "IL": {"Pop": 12549000,"Ideo":-0.4, "EV": 19}, "IN": {"Pop": 6862000, "Ideo": 0.3, "EV": 11},
    "IA": {"Pop": 3207000, "Ideo": 0.2, "EV": 6}, "KS": {"Pop": 2940000, "Ideo": 0.3, "EV": 6},
    "KY": {"Pop": 4526000, "Ideo": 0.5, "EV": 8}, "LA": {"Pop": 4573000, "Ideo": 0.4, "EV": 8},
    "ME": {"Pop": 1395000, "Ideo":-0.2, "EV": 4}, "MD": {"Pop": 6180000, "Ideo": -0.5, "EV": 10},
    "MA": {"Pop": 7001000, "Ideo":-0.6, "EV": 11}, "MI": {"Pop": 10037000,"Ideo": 0.0, "EV": 15},
    "MN": {"Pop": 5737000, "Ideo":-0.1, "EV": 10}, "MS": {"Pop": 2939000, "Ideo": 0.4, "EV": 6},
    "MO": {"Pop": 6196000, "Ideo": 0.3, "EV": 10}, "MT": {"Pop": 1132000, "Ideo": 0.4, "EV": 4},
    "NE": {"Pop": 1978000, "Ideo": 0.4, "EV": 5}, "NV": {"Pop": 3194000, "Ideo": 0.0, "EV": 6},
    "NH": {"Pop": 1402000, "Ideo":-0.1, "EV": 4}, "NJ": {"Pop": 9290000, "Ideo": -0.3, "EV": 14},
    "NM": {"Pop": 2114000, "Ideo":-0.2, "EV": 5}, "NY": {"Pop": 19571000,"Ideo": -0.5, "EV": 28},
    "NC": {"Pop": 10835000,"Ideo": 0.1, "EV": 16}, "ND": {"Pop": 783000,  "Ideo": 0.5, "EV": 3},
    "OH": {"Pop": 11785000,"Ideo": 0.2, "EV": 17}, "OK": {"Pop": 4053000, "Ideo": 0.6, "EV": 7},
    "OR": {"Pop": 4233000, "Ideo":-0.3, "EV": 8}, "PA": {"Pop": 12961000,"Ideo": 0.0, "EV": 19},
    "RI": {"Pop": 1095000, "Ideo":-0.4, "EV": 4}, "SC": {"Pop": 5373000, "Ideo": 0.3, "EV": 9},
    "SD": {"Pop": 919000,  "Ideo": 0.5, "EV": 3}, "TN": {"Pop": 7126000, "Ideo": 0.4, "EV": 11},
    "TX": {"Pop": 30503000,"Ideo": 0.2, "EV": 40}, "UT": {"Pop": 3417000, "Ideo": 0.4, "EV": 6},
    "VT": {"Pop": 647000,  "Ideo":-0.6, "EV": 3}, "VA": {"Pop": 8715000, "Ideo": -0.2, "EV": 13},
    "WA": {"Pop": 7812000, "Ideo":-0.4, "EV": 12}, "WV": {"Pop": 1770000, "Ideo": 0.6, "EV": 4},
    "WI": {"Pop": 5910000, "Ideo": 0.0, "EV": 10}, "WY": {"Pop": 584000,  "Ideo": 0.7, "EV": 3},
    "DC": {"Pop": 678000,  "Ideo":-0.8, "EV": 3}
}

# Assign per-state standard deviations based on ideological extremeness
for state, data in us_data.items():
    ideo_abs = abs(data["Ideo"])
    if ideo_abs >= 0.6: data["StdDev"] = 0.45   # Flattens Deep Safe states (CA, WY) to reveal minorities
    elif ideo_abs >= 0.4: data["StdDev"] = 0.35 # Solid Safe states (NY, AL)
    elif ideo_abs >= 0.2: data["StdDev"] = 0.30 # Lean states (TX, FL)
    else: data["StdDev"] = 0.20                 # Tightens Swing states (PA, MI, AZ)

df_states = pd.DataFrame.from_dict(us_data, orient='index').reset_index()
df_states.columns = ['State', 'Population', 'Ideology_Mean', 'EV', 'StdDev']
total_pop = df_states['Population'].sum()

# --- 2. SPAWN VOTER AGENTS ---
@st.cache_data
def generate_voters():
    np.random.seed(42)
    voters = []
    SCALE = 150000
    for state, data in us_data.items():
        num_agents = max(1, int(data["Pop"] / SCALE))
        x_coords = np.random.normal(loc=data["Ideo"], scale=data["StdDev"], size=num_agents)
        for x in x_coords:
            voters.append({"State": state, "X": np.clip(x, -1, 1), "Pop_Weight": data["Pop"], "EV_Weight": data["EV"]})
    return pd.DataFrame(voters)

df_voters = generate_voters()
cand_coords = np.array([[-0.4], [0.0], [0.4]])

# --- 3. MULTI-AGENT ELECTION ENGINE (WITH TURNOUT MECHANIC) ---
def simulate_3_player_election(voters_df, budgets_matrix, system, method, behavior, fpv_ratio, target_cand):
    voter_x = voters_df[['X']].values
    
    initial_distances = distance.cdist(voter_x, cand_coords, 'euclidean')
    distances = np.copy(initial_distances)
    
    n_voters = len(voters_df)
    turnout = np.ones(n_voters) * 0.55 
    
    for cand_idx in range(3):
        state_spend_map = dict(zip(df_states['State'], budgets_matrix[cand_idx]))
        budget_allocated = voters_df['State'].map(state_spend_map).values
        
        # 1. PERSUASION
        spend_impact = budget_allocated * 0.05
        distances[:, cand_idx] = np.maximum(0, distances[:, cand_idx] - spend_impact)
        
        # 2. MOBILIZATION
        base_alignment = np.maximum(0, 0.5 - initial_distances[:, cand_idx]) * 2.0 
        turnout_boost = (budget_allocated / 100.0) * 0.40 * base_alignment
        turnout += turnout_boost
        
    turnout = np.clip(turnout, 0.1, 1.0) 

    is_strat = np.zeros(len(voters_df), dtype=bool)
    if behavior == "Strategic (Universal)": is_strat[:] = True
    elif behavior == "Asymmetric (Left Side Strategic)": is_strat = voters_df['X'].values < 0
    elif behavior == "Asymmetric (Right Side Strategic)": is_strat = voters_df['X'].values > 0

    ballots = np.zeros((n_voters, 3))
    matrices = np.zeros((n_voters, 3, 3)) if "Schulze" in method else None
    
    favorite = np.argmin(distances, axis=1)
    second_favorite = np.argsort(distances, axis=1)[:, 1]

    if method == "Plurality":
        ballots[np.arange(n_voters), favorite] = 1
    elif method == "Approval":
        ballots = (distances <= 0.6).astype(int)
        if is_strat.any():
            strat_idx = np.where(is_strat)[0]
            ballots[strat_idx] = 0
            ballots[strat_idx, favorite[strat_idx]] = 1
    elif method == "Score (0-5)":
        ballots = np.clip(5 - np.floor(distances * 3), 0, 5).astype(int)
        if is_strat.any():
            strat_idx = np.where(is_strat)[0]
            ballots[strat_idx] = 0
            ballots[strat_idx, favorite[strat_idx]] = 5
    elif method == "STAR":
        ballots = np.clip(5 - np.floor(distances * 3), 0, 5).astype(int)
        if is_strat.any():
            strat_idx = np.where(is_strat)[0]
            ballots[strat_idx] = 0
            ballots[strat_idx, favorite[strat_idx]] = 5
            ballots[strat_idx, second_favorite[strat_idx]] = 2
    elif "Schulze" in method:
        for i in range(3):
            for j in range(3):
                if i != j:
                    matrices[:, i, j] = (distances[:, i] < distances[:, j]).astype(int)
        if is_strat.any():
            strat_idx = np.where(is_strat)[0]
            for idx in strat_idx:
                fav = favorite[idx]
                matrices[idx, fav, :] = 1
                matrices[idx, :, fav] = 0

    state_results = []
    for state, state_df in voters_df.groupby('State'):
        state_idx = state_df.index
        state_turnout = turnout[state_idx]
        turnout_sum = np.sum(state_turnout)
        
        if "Schulze" in method:
            weighted_matrices = matrices[state_idx] * state_turnout[:, np.newaxis, np.newaxis]
            state_matrix = np.sum(weighted_matrices, axis=0)
            state_results.append({'State': state, 'Matrix': state_matrix, 'EV': state_df['EV_Weight'].iloc[0], 'Voters': turnout_sum})
        else:
            weighted_ballots = ballots[state_idx] * state_turnout[:, np.newaxis]
            sums = np.sum(weighted_ballots, axis=0)
            
            if method == "STAR":
                top_2 = np.argsort(sums)[-2:]
                runoff_votes = np.zeros(3)
                state_ballots = ballots[state_idx]
                for i, b in enumerate(state_ballots):
                    if b[top_2[0]] > b[top_2[1]]: runoff_votes[top_2[0]] += state_turnout[i]
                    elif b[top_2[1]] > b[top_2[0]]: runoff_votes[top_2[1]] += state_turnout[i]
                state_winner_scores = runoff_votes
            else:
                state_winner_scores = sums
            state_results.append({'State': state, 'Scores': state_winner_scores, 'EV': state_df['EV_Weight'].iloc[0], 'Voters': turnout_sum})
        
    res_df = pd.DataFrame(state_results)
    
    # SYSTEM AGGREGATION
    scores = np.zeros(3)
    if "Schulze" in method:
        nat_matrix = np.sum(np.stack(res_df['Matrix'].values), axis=0)
        def resolve_condorcet(matrix):
            margins = matrix - matrix.T
            np.fill_diagonal(margins, np.inf)
            return np.min(margins, axis=1)
            
        if system == "National Popular Vote":
            scores = resolve_condorcet(nat_matrix)
        elif system in ["Electoral College", "Confederalist (1 State = 1 Vote)"]:
            evs = np.zeros(3)
            for _, row in res_df.iterrows():
                state_scores = resolve_condorcet(row['Matrix'])
                evs[np.argmax(state_scores)] += row['EV'] if system == "Electoral College" else 1
            scores = evs
        elif system == "Federalist Popular Vote":
            nat_weight = fpv_ratio / 100.0
            state_weight_multiplier = (1.0 - nat_weight) / 51.0
            total_national_turnout = sum(row['Voters'] for _, row in res_df.iterrows())
            weighted_matrix = (nat_matrix / total_national_turnout) * nat_weight
            for _, row in res_df.iterrows():
                weighted_matrix += (row['Matrix'] / row['Voters']) * state_weight_multiplier
            scores = resolve_condorcet(weighted_matrix)
    else:
        if system == "National Popular Vote":
            scores = np.sum(np.stack(res_df['Scores'].values), axis=0)
        elif system in ["Electoral College", "Confederalist (1 State = 1 Vote)"]:
            evs = np.zeros(3)
            for _, row in res_df.iterrows():
                evs[np.argmax(row['Scores'])] += row['EV'] if system == "Electoral College" else 1
            scores = evs
        elif system == "Federalist Popular Vote":
            nat_weight = fpv_ratio / 100.0
            state_weight = (1.0 - nat_weight) / 51.0
            nat_totals = np.sum(np.stack(res_df['Scores'].values), axis=0)
            nat_shares = nat_totals / (np.sum(nat_totals) + 1e-9)
            state_shares = np.zeros(3)
            for _, row in res_df.iterrows():
                s = row['Scores']
                state_shares += (s / (np.sum(s) + 1e-9)) * state_weight
            scores = (nat_shares * nat_weight) + state_shares

    opponents = [s for i, s in enumerate(scores) if i != target_cand]
    return scores[target_cand] - max(opponents)

# --- 4. THE COMPETITIVE MONTE CARLO LOOP ---
def run_battleground_monte_carlo(system, method, behavior, fpv_ratio, iterations=1000):
    base_defense = np.ones(51) * (100.0 / 51.0) 
    
    np.random.seed(None)
    random_budgets = np.random.dirichlet(np.ones(51), size=iterations) * 100
    
    all_best_spends = []
    progress_bar = st.progress(0)
    
    for target_cand in range(3):
        cand_scores = []
        for i, budget in enumerate(random_budgets):
            test_matrix = np.array([base_defense, base_defense, base_defense])
            test_matrix[target_cand] = budget
            
            margin = simulate_3_player_election(df_voters, test_matrix, system, method, behavior, fpv_ratio, target_cand)
            cand_scores.append(margin)
            
            if i % 10 == 0:
                current_step = (target_cand * iterations) + i
                progress_bar.progress((current_step + 1) / (iterations * 3))
                
        top_indices = np.argsort(cand_scores)[-max(1, int(iterations * 0.05)):]
        optimal_cand_spend = np.mean(random_budgets[top_indices], axis=0)
        all_best_spends.append(optimal_cand_spend)
        
    progress_bar.progress(1.0)
        
    universal_battleground_spend = np.mean(all_best_spends, axis=0)
    return universal_battleground_spend

# --- 5. STREAMLIT UI ---
st.set_page_config(layout="wide")
st.title("Universal Battlegrounds (3-Player Game Theory)")
st.markdown("This runs 3,000 simulations (1,000 per candidate) where campaigns compete. The heatmap shows the **aggregate winning strategy** (where the system forces money to pool).")

col1, col2 = st.columns([1, 3])

with col1:
    system = st.selectbox("Electoral System", 
        ["National Popular Vote", "Electoral College", "Federalist Popular Vote", "Confederalist (1 State = 1 Vote)"])
    method = st.selectbox("Voting Method", 
        ["Plurality", "Approval", "Score (0-5)", "STAR", "Schulze (Condorcet)"])
    behavior = st.selectbox("Voter Behavior", 
        ["Honest", "Strategic (Universal)", "Asymmetric (Left Side Strategic)", "Asymmetric (Right Side Strategic)"])
    
    fpv_ratio = 50 
    if system == "Federalist Popular Vote":
        fpv_ratio = st.slider("Federalist Ratio", 0, 100, 50, 10)
    
    if st.button("Calculate Battlegrounds (~2 Minutes)"):
        with st.spinner("Running 3-player competitive simulations (3,000 total)..."):
            battleground_spend = run_battleground_monte_carlo(system, method, behavior, fpv_ratio, iterations=1000)
            df_states['Emergent_Spend_%'] = battleground_spend

            fig = px.choropleth(df_states, locations='State', locationmode="USA-states", 
                                color='Emergent_Spend_%', color_continuous_scale="Viridis", 
                                range_color=[1.4, 5], scope="usa",
                                title=f"Universal Battlegrounds: {system} via {method} ({behavior})")
            fig.update_layout(margin={"r":0,"t":40,"l":0,"b":0})
            st.session_state['fig'] = fig

with col2:
    if 'fig' in st.session_state:
        st.plotly_chart(st.session_state['fig'], use_container_width=True)
    else:
        st.info("Click to simulate the competitive battlegrounds.")