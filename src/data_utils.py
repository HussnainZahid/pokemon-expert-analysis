
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple

def load_raw_data(raw_path: str = "data/raw/pokemon.csv") -> pd.DataFrame:
    """
    Load the raw Pokémon CSV.
    Returns: Full dataset (801 rows × 41 columns)
    """
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data not found at {raw_path}")
    
    df = pd.read_csv(raw_path)
    print(f"✅ Loaded raw data: {df.shape[0]} Pokémon, {df.shape[1]} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset:
    - Keep only relevant columns
    - Handle missing values meaningfully
    - Convert types
    """
    core_cols = [
        'name', 'type1', 'type2', 'hp', 'attack', 'defense',
        'sp_attack', 'sp_defense', 'speed', 'base_total',
        'generation', 'is_legendary', 'classfication'
    ]
    
    # Keep core + all matchup columns
    matchup_cols = [col for col in df.columns if col.startswith('against_')]
    keep_cols = core_cols + matchup_cols
    
    df_clean = df[keep_cols].copy()
    
    # Meaningful missing value handling
    df_clean['type2'] = df_clean['type2'].fillna('None')          # Single-type Pokémon
    df_clean['percentage_male'] = df_clean.get('percentage_male', -1).fillna(-1)  # Genderless = -1
    
    # Ensure correct dtypes
    df_clean['generation'] = df_clean['generation'].astype('category')
    df_clean['is_legendary'] = df_clean['is_legendary'].astype('int8')
    
    print(f"✅ Cleaned data: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns")
    print(f"   • Single-type Pokémon: {(df_clean['type2'] == 'None').sum()}")
    print(f"   • Legendary Pokémon: {df_clean['is_legendary'].sum()}")
    
    return df_clean


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Advanced Feature Engineering (Phase 5 of expert pipeline)
    Creates 10+ powerful features for analysis and modeling.
    """
    df_eng = df.copy()
    
    # 1. Basic flags
    df_eng['Dual_Type'] = (df_eng['type2'] != 'None').astype('int8')
    df_eng['Type_Combo'] = df_eng.apply(
        lambda x: f"{x['type1']}-{x['type2']}" if x['type2'] != 'None' else x['type1'], axis=1
    )
    
    # 2. Stat ratios (battle style indicators)
    df_eng['Atk_Def_Ratio'] = df_eng['attack'] / (df_eng['defense'] + 1)
    df_eng['SpAtk_SpDef_Ratio'] = df_eng['sp_attack'] / (df_eng['sp_defense'] + 1)
    df_eng['Physical_Bias'] = (df_eng['attack'] + df_eng['defense']) / \
                              (df_eng['sp_attack'] + df_eng['sp_defense'] + 1)
    
    # 3. Matchup-based features (using all against_* columns)
    against_cols = [col for col in df_eng.columns if col.startswith('against_')]
    df_eng['Avg_Weakness'] = df_eng[against_cols].mean(axis=1)
    df_eng['Strongest_Defense'] = df_eng[against_cols].min(axis=1)
    df_eng['Weakness_Variance'] = df_eng[against_cols].std(axis=1)
    
    # 4. Power flags
    median_total = df_eng['base_total'].median()
    df_eng['High_Power'] = (df_eng['base_total'] > median_total).astype('int8')
    
    # 5. Balanced Stat Flag (legendaries often very balanced)
    df_eng['Stat_Balance'] = df_eng[['hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed']].std(axis=1)
    
    print(f"✅ Engineered {len([col for col in df_eng.columns if col not in df.columns])} new features")
    print(f"   • Top new features: Dual_Type, Atk_Def_Ratio, Avg_Weakness, High_Power")
    
    return df_eng


def save_processed_data(df: pd.DataFrame, filename: str = "pokemon_engineered.csv") -> None:
    """
    Save processed data to data/processed/
    """
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    save_path = processed_dir / filename
    df.to_csv(save_path, index=False)
    print(f"✅ Saved processed data → {save_path}")