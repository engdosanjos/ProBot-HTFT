import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime, timedelta
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import roc_auc_score

class GoalPredictor:
    def __init__(self, db_path='data/events.db'):
        self.db_path = db_path
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.feature_importance = {}
        
        # Parâmetros do sistema de apostas
        self.HT_REWARD = 0.2    # Ganho HT correto
        self.FT_EARLY_REWARD = 0.1  # Ganho FT antes 45min
        self.FT_LATE_REWARD = 0.2   # Ganho FT após 46min
        self.LOSS_PENALTY = -1.0    # Perda por entrada errada
        
        # Limites temporais
        self.HT_CUTOFF = 35     # Não entrar em HT após 35min
        self.FT_CUTOFF = 80     # Não entrar em FT após 80min
        
        # Thresholds de confiança
        self.HT_THRESHOLD = 0.75    # Confiança mínima para HT
        self.FT_THRESHOLD = 0.70    # Confiança mínima para FT
        
    def connect_db(self):
        """Conecta ao banco SQLite"""
        return sqlite3.connect(self.db_path)
        
    def load_data(self):
        """Carrega dados do banco com joins e agregações"""
        conn = self.connect_db()
        
        query = """
        SELECT 
            t.*,
            m.league,
            m.home,
            m.away,
            -- Flags de gol
            CASE WHEN 
                (LEAD(t.goals_home) OVER (PARTITION BY t.event_id ORDER BY t.ts) > t.goals_home OR
                 LEAD(t.goals_away) OVER (PARTITION BY t.event_id ORDER BY t.ts) > t.goals_away)
                AND LEAD(t.minute) OVER (PARTITION BY t.event_id ORDER BY t.ts) <= 45
                THEN 1 ELSE 0 
            END as goal_ht_next,
            
            CASE WHEN 
                (LEAD(t.goals_home) OVER (PARTITION BY t.event_id ORDER BY t.ts) > t.goals_home OR
                 LEAD(t.goals_away) OVER (PARTITION BY t.event_id ORDER BY t.ts) > t.goals_away)
                AND LEAD(t.minute) OVER (PARTITION BY t.event_id ORDER BY t.ts) <= 90
                THEN 1 ELSE 0 
            END as goal_ft_next
            
        FROM ticks t
        JOIN matches m ON t.event_id = m.event_id
        WHERE t.minute IS NOT NULL 
        AND t.minute BETWEEN 1 AND 89
        ORDER BY t.event_id, t.ts
        """
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        print(f"Dados carregados: {len(df)} ticks de {df['event_id'].nunique()} partidas")
        return df
        
    def create_features(self, df):
        """Cria features para ML"""
        print("Criando features...")
        
        # Features temporais
        df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 90)
        df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 90)
        df['is_first_half'] = (df['minute'] <= 45).astype(int)
        df['minutes_to_ht'] = np.maximum(0, 45 - df['minute'])
        df['minutes_to_ft'] = np.maximum(0, 90 - df['minute'])
        
        # Features de pressão e intensidade
        df['total_shots'] = df['st_home'].fillna(0) + df['st_away'].fillna(0)
        df['shot_accuracy'] = np.where(
            df['total_shots'] > 0,
            (df['sot_home'].fillna(0) + df['sot_away'].fillna(0)) / df['total_shots'],
            0
        )
        
        df['pressure_home'] = (
            df['sot_home'].fillna(0) * 3 + 
            df['soff_home'].fillna(0) * 1.5 + 
            df['da_home'].fillna(0) * 0.5 + 
            df['corners_home'].fillna(0) * 0.5
        )
        
        df['pressure_away'] = (
            df['sot_away'].fillna(0) * 3 + 
            df['soff_away'].fillna(0) * 1.5 + 
            df['da_away'].fillna(0) * 0.5 + 
            df['corners_away'].fillna(0) * 0.5
        )
        
        df['pressure_total'] = df['pressure_home'] + df['pressure_away']
        df['pressure_balance'] = df['pressure_home'] - df['pressure_away']
        
        # Features de gols
        df['total_goals'] = df['goals_home'].fillna(0) + df['goals_away'].fillna(0)
        df['goal_difference'] = df['goals_home'].fillna(0) - df['goals_away'].fillna(0)
        df['has_goals'] = (df['total_goals'] > 0).astype(int)
        
        # Features de big chances e xG
        df['big_chances_total'] = df['bc_home'].fillna(0) + df['bc_away'].fillna(0)
        df['xg_total'] = df['xg_home'].fillna(0) + df['xg_away'].fillna(0)
        df['xg_difference'] = df['xg_home'].fillna(0) - df['xg_away'].fillna(0)
        
        # Features por partida (rolling features)
        for col in ['pressure_total', 'total_shots', 'shot_accuracy']:
            df[f'{col}_ma3'] = df.groupby('event_id')[col].rolling(3, min_periods=1).mean().values
            df[f'{col}_ma5'] = df.groupby('event_id')[col].rolling(5, min_periods=1).mean().values
        
        # Features de tendência (diferença entre ticks)
        for col in ['pressure_home', 'pressure_away', 'st_home', 'st_away']:
            df[f'{col}_trend'] = df.groupby('event_id')[col].diff().fillna(0)
            
        # Encoding categórico
        if 'league' not in self.encoders:
            self.encoders['league'] = LabelEncoder()
            df['league_encoded'] = self.encoders['league'].fit_transform(df['league'].fillna('Unknown'))
        else:
            df['league_encoded'] = self.encoders['league'].transform(df['league'].fillna('Unknown'))
            
        return df
        
    def create_team_features(self, df):
        """Cria features específicas dos times baseadas no histórico"""
        print("Criando features dos times...")
        
        # Estatísticas por time (últimas 10 partidas)
        team_stats = {}
        
        for team in pd.concat([df['home'], df['away']]).unique():
            # Jogos como mandante
            home_games = df[df['home'] == team].groupby('event_id').agg({
                'goals_home': 'max',
                'goals_away': 'max', 
                'pressure_home': 'mean',
                'st_home': 'max'
            }).tail(10)
            
            # Jogos como visitante  
            away_games = df[df['away'] == team].groupby('event_id').agg({
                'goals_home': 'max',
                'goals_away': 'max',
                'pressure_away': 'mean', 
                'st_away': 'max'
            }).tail(10)
            
            # Médias do time
            goals_scored = pd.concat([home_games['goals_home'], away_games['goals_away']]).mean()
            goals_conceded = pd.concat([home_games['goals_away'], away_games['goals_home']]).mean()
            avg_pressure = pd.concat([home_games['pressure_home'], away_games['pressure_away']]).mean()
            avg_shots = pd.concat([home_games['st_home'], away_games['st_away']]).mean()
            
            team_stats[team] = {
                'avg_goals_scored': goals_scored,
                'avg_goals_conceded': goals_conceded,
                'avg_pressure': avg_pressure,
                'avg_shots': avg_shots,
                'games_played': len(home_games) + len(away_games)
            }
        
        # Adiciona features dos times ao dataframe
        df['home_avg_goals'] = df['home'].map(lambda x: team_stats.get(x, {}).get('avg_goals_scored', 1.0))
        df['away_avg_goals'] = df['away'].map(lambda x: team_stats.get(x, {}).get('avg_goals_scored', 1.0))
        df['home_avg_pressure'] = df['home'].map(lambda x: team_stats.get(x, {}).get('avg_pressure', 5.0))
        df['away_avg_pressure'] = df['away'].map(lambda x: team_stats.get(x, {}).get('avg_pressure', 5.0))
        
        return df
        
    def create_league_features(self, df):
        """Cria features específicas das ligas"""
        print("Criando features das ligas...")
        
        # Estatísticas por liga
        league_stats = df.groupby('league').agg({
            'total_goals': 'mean',
            'pressure_total': 'mean', 
            'total_shots': 'mean',
            'goal_ht_next': 'mean',
            'goal_ft_next': 'mean'
        }).to_dict('index')
        
        # Adiciona features da liga
        df['league_avg_goals'] = df['league'].map(lambda x: league_stats.get(x, {}).get('total_goals', 2.5))
        df['league_avg_pressure'] = df['league'].map(lambda x: league_stats.get(x, {}).get('pressure_total', 10.0))
        df['league_ht_rate'] = df['league'].map(lambda x: league_stats.get(x, {}).get('goal_ht_next', 0.3))
        df['league_ft_rate'] = df['league'].map(lambda x: league_stats.get(x, {}).get('goal_ft_next', 0.7))
        
        return df
        
    def select_features(self):
        """Define features para os modelos"""
        return [
            # Temporais
            'minute', 'minute_sin', 'minute_cos', 'is_first_half',
            'minutes_to_ht', 'minutes_to_ft',
            
            # Pressão e intensidade
            'pressure_home', 'pressure_away', 'pressure_total', 'pressure_balance',
            'pressure_total_ma3', 'pressure_total_ma5',
            'pressure_home_trend', 'pressure_away_trend',
            
            # Estatísticas de jogo
            'total_shots', 'shot_accuracy', 'total_shots_ma3', 'shot_accuracy_ma5',
            'st_home', 'st_away', 'sot_home', 'sot_away',
            'st_home_trend', 'st_away_trend',
            'corners_home', 'corners_away', 'da_home', 'da_away',
            
            # Big chances e xG (quando disponível)
            'big_chances_total', 'xg_total', 'xg_difference',
            
            # Contexto da partida
            'total_goals', 'goal_difference', 'has_goals',
            
            # Features dos times
            'home_avg_goals', 'away_avg_goals', 
            'home_avg_pressure', 'away_avg_pressure',
            
            # Features da liga
            'league_avg_goals', 'league_avg_pressure',
            'league_ht_rate', 'league_ft_rate',
            'league_encoded'
        ]
        
    def train_models(self, df):
        """Treina modelos para HT e FT"""
        print("Preparando dados para treinamento...")
        
        # Cria todas as features
        df = self.create_features(df)
        df = self.create_team_features(df)  
        df = self.create_league_features(df)
        
        feature_cols = self.select_features()
        
        # Remove linhas com NaN nas features essenciais
        df_clean = df[feature_cols + ['goal_ht_next', 'goal_ft_next']].dropna()
        
        X = df_clean[feature_cols]
        y_ht = df_clean['goal_ht_next']
        y_ft = df_clean['goal_ft_next']
        
        print(f"Dados limpos: {len(X)} amostras")
        print(f"Taxa HT positiva: {y_ht.mean():.3f}")
        print(f"Taxa FT positiva: {y_ft.mean():.3f}")
        
        # Normalização
        self.scalers['features'] = StandardScaler()
        X_scaled = self.scalers['features'].fit_transform(X)
        
        # Split temporal para validação
        tscv = TimeSeriesSplit(n_splits=5)
        
        print("\nTreinando modelo HT...")
        # Modelo HT - Gradient Boosting (com pesos por amostra)
        gb_ht = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42
        )

        # Validação cruzada temporal manual (para suportar sample_weight)
        ht_scores = []
        for train_idx, test_idx in tscv.split(X_scaled):
            X_tr, X_te = X_scaled[train_idx], X_scaled[test_idx]
            y_tr, y_te = y_ht.iloc[train_idx], y_ht.iloc[test_idx]

            sw_tr = compute_sample_weight(class_weight="balanced", y=y_tr)
            model_cv = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42
            )
            model_cv.fit(X_tr, y_tr, sample_weight=sw_tr)
            proba = model_cv.predict_proba(X_te)[:, 1]
            ht_scores.append(roc_auc_score(y_te, proba))

        print(f"HT ROC-AUC CV: {np.mean(ht_scores):.3f} ± {np.std(ht_scores):.3f}")

        # Treino final HT com pesos
        sw_ht = compute_sample_weight(class_weight="balanced", y=y_ht)
        gb_ht.fit(X_scaled, y_ht, sample_weight=sw_ht)
        self.models['ht'] = gb_ht

        
        print("\nTreinando modelo FT...")
        pos_rate = max(y_ft.mean(), 1e-6)
        scale_pos_weight = (1 - pos_rate) / pos_rate

        self.models['ft'] = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            objective="binary:logistic",
            eval_metric="auc",
            scale_pos_weight=scale_pos_weight,
            tree_method="hist"
        )

        ft_scores = cross_val_score(self.models['ft'], X_scaled, y_ft, cv=tscv, scoring='roc_auc')
        print(f"FT ROC-AUC CV: {ft_scores.mean():.3f} ± {ft_scores.std():.3f}")

        self.models['ft'].fit(X_scaled, y_ft)

        
        # Feature importance
        if hasattr(self.models['ht'], 'feature_importances_'):
            self.feature_importance['ht'] = dict(zip(feature_cols, self.models['ht'].feature_importances_))
        
        if hasattr(self.models['ft'], 'feature_importances_'):
            self.feature_importance['ft'] = dict(zip(feature_cols, self.models['ft'].feature_importances_))
            
        # Análise de performance
        self.analyze_performance(X_scaled, y_ht, y_ft, df_clean)
        
        print("\nTreinamento concluído!")
        
    def analyze_performance(self, X, y_ht, y_ft, df):
        """Analisa performance dos modelos"""
        print("\n=== ANÁLISE DE PERFORMANCE ===")
        
        # Predições
        ht_pred_proba = self.models['ht'].predict_proba(X)[:, 1]
        ft_pred_proba = self.models['ft'].predict_proba(X)[:, 1]
        
        ht_pred = (ht_pred_proba >= self.HT_THRESHOLD).astype(int)
        ft_pred = (ft_pred_proba >= self.FT_THRESHOLD).astype(int)
        
        # Métricas HT
        print(f"\nHT (threshold {self.HT_THRESHOLD}):")
        print(classification_report(y_ht, ht_pred, zero_division=0))
        
        # Métricas FT
        print(f"\nFT (threshold {self.FT_THRESHOLD}):")
        print(classification_report(y_ft, ft_pred, zero_division=0))
        
        # Simulação de lucro
        df_sim = df.copy()
        df_sim['ht_proba'] = ht_pred_proba
        df_sim['ft_proba'] = ft_pred_proba
        df_sim['ht_signal'] = (ht_pred_proba >= self.HT_THRESHOLD) & (df_sim['minute'] <= self.HT_CUTOFF)
        df_sim['ft_signal'] = (ft_pred_proba >= self.FT_THRESHOLD) & (df_sim['minute'] <= self.FT_CUTOFF)
        
        # Cálculo de P&L
        ht_pnl = self.calculate_pnl(df_sim, 'ht')
        ft_pnl = self.calculate_pnl(df_sim, 'ft')
        
        print(f"\n=== SIMULAÇÃO P&L ===")
        print(f"HT: {ht_pnl['total']:.2f} units ({ht_pnl['trades']} trades, {ht_pnl['win_rate']:.1%} win rate)")
        print(f"FT: {ft_pnl['total']:.2f} units ({ft_pnl['trades']} trades, {ft_pnl['win_rate']:.1%} win rate)")
        
        # Top features
        print(f"\n=== TOP FEATURES ===")
        for model_name in ['ht', 'ft']:
            if model_name in self.feature_importance:
                top_features = sorted(
                    self.feature_importance[model_name].items(), 
                    key=lambda x: x[1], 
                    reverse=True
                )[:10]
                print(f"\n{model_name.upper()}:")
                for feat, imp in top_features:
                    print(f"  {feat}: {imp:.4f}")
                    
    def calculate_pnl(self, df, signal_type):
        """Calcula P&L para um tipo de sinal"""
        signal_col = f'{signal_type}_signal'
        target_col = f'goal_{signal_type}_next'
        
        signals = df[df[signal_col] == True]
        
        if len(signals) == 0:
            return {'total': 0, 'trades': 0, 'win_rate': 0}
            
        wins = (signals[target_col] == 1).sum()
        losses = (signals[target_col] == 0).sum()
        
        if signal_type == 'ht':
            total_pnl = wins * self.HT_REWARD + losses * self.LOSS_PENALTY
        else:  # ft
            # Separa early vs late
            early_signals = signals[signals['minute'] <= 45]
            late_signals = signals[signals['minute'] > 45]
            
            early_wins = (early_signals[target_col] == 1).sum()
            late_wins = (late_signals[target_col] == 1).sum()
            
            total_pnl = (
                early_wins * self.FT_EARLY_REWARD + 
                late_wins * self.FT_LATE_REWARD + 
                losses * self.LOSS_PENALTY
            )
            
        return {
            'total': total_pnl,
            'trades': len(signals),
            'win_rate': wins / len(signals) if len(signals) > 0 else 0
        }
        
    def predict_live(self, match_data):
        """Faz predição em tempo real"""
        # Converte para DataFrame
        if isinstance(match_data, dict):
            df = pd.DataFrame([match_data])
        else:
            df = match_data.copy()
            
        # Cria features (versão simplificada para tempo real)
        df = self.create_features_live(df)
        
        feature_cols = self.select_features()
        
        # Garante que todas as features existem
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0
                
        X = df[feature_cols].fillna(0)
        X_scaled = self.scalers['features'].transform(X)
        
        # Predições
        ht_proba = self.models['ht'].predict_proba(X_scaled)[0, 1]
        ft_proba = self.models['ft'].predict_proba(X_scaled)[0, 1]
        
        # Verifica se deve emitir sinal
        minute = df['minute'].iloc[0]
        
        ht_signal = (ht_proba >= self.HT_THRESHOLD and minute <= self.HT_CUTOFF)
        ft_signal = (ft_proba >= self.FT_THRESHOLD and minute <= self.FT_CUTOFF)
        
        return {
            'ht_probability': float(ht_proba),
            'ft_probability': float(ft_proba), 
            'ht_signal': bool(ht_signal),
            'ft_signal': bool(ft_signal),
            'minute': int(minute)
        }
        
    def create_features_live(self, df):
        """Versão simplificada de features para predição ao vivo"""
        # Features básicas que não dependem de histórico
        df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 90)
        df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 90)
        df['is_first_half'] = (df['minute'] <= 45).astype(int)
        df['minutes_to_ht'] = np.maximum(0, 45 - df['minute'])
        df['minutes_to_ft'] = np.maximum(0, 90 - df['minute'])
        
        # Features de pressão
        df['pressure_home'] = (
            df['sot_home'].fillna(0) * 3 + 
            df['soff_home'].fillna(0) * 1.5 + 
            df['da_home'].fillna(0) * 0.5 + 
            df['corners_home'].fillna(0) * 0.5
        )
        
        df['pressure_away'] = (
            df['sot_away'].fillna(0) * 3 + 
            df['soff_away'].fillna(0) * 1.5 + 
            df['da_away'].fillna(0) * 0.5 + 
            df['corners_away'].fillna(0) * 0.5
        )
        
        df['pressure_total'] = df['pressure_home'] + df['pressure_away']
        df['pressure_balance'] = df['pressure_home'] - df['pressure_away']
        
        # Features de gols e estatísticas básicas
        df['total_goals'] = df['goals_home'].fillna(0) + df['goals_away'].fillna(0)
        df['goal_difference'] = df['goals_home'].fillna(0) - df['goals_away'].fillna(0)
        df['has_goals'] = (df['total_goals'] > 0).astype(int)
        df['total_shots'] = df['st_home'].fillna(0) + df['st_away'].fillna(0)
        df['shot_accuracy'] = np.where(
            df['total_shots'] > 0,
            (df['sot_home'].fillna(0) + df['sot_away'].fillna(0)) / df['total_shots'],
            0
        )
        
        # Features com valores padrão para features que dependem de histórico
        for col in ['pressure_total_ma3', 'pressure_total_ma5', 'total_shots_ma3', 
                   'shot_accuracy_ma5', 'pressure_home_trend', 'pressure_away_trend',
                   'st_home_trend', 'st_away_trend']:
            df[col] = 0
            
        # Features dos times e ligas (usar médias globais se não disponível)
        df['home_avg_goals'] = df.get('home_avg_goals', 1.2)
        df['away_avg_goals'] = df.get('away_avg_goals', 1.1) 
        df['home_avg_pressure'] = df.get('home_avg_pressure', 8.0)
        df['away_avg_pressure'] = df.get('away_avg_pressure', 7.5)
        df['league_avg_goals'] = df.get('league_avg_goals', 2.5)
        df['league_avg_pressure'] = df.get('league_avg_pressure', 15.0)
        df['league_ht_rate'] = df.get('league_ht_rate', 0.3)
        df['league_ft_rate'] = df.get('league_ft_rate', 0.7)
        
        # Big chances e xG
        df['big_chances_total'] = df['bc_home'].fillna(0) + df['bc_away'].fillna(0)
        df['xg_total'] = df['xg_home'].fillna(0) + df['xg_away'].fillna(0)
        df['xg_difference'] = df['xg_home'].fillna(0) - df['xg_away'].fillna(0)
        
        # Encoding da liga
        if 'league_encoded' not in df.columns:
            if hasattr(self.encoders.get('league'), 'classes_'):
                try:
                    df['league_encoded'] = self.encoders['league'].transform(df['league'].fillna('Unknown'))
                except:
                    df['league_encoded'] = 0
            else:
                df['league_encoded'] = 0
                
        return df
        
    def save_models(self, path='models/'):
        """Salva modelos treinados"""
        import os
        os.makedirs(path, exist_ok=True)
        
        joblib.dump(self.models, f'{path}/models.pkl')
        joblib.dump(self.scalers, f'{path}/scalers.pkl') 
        joblib.dump(self.encoders, f'{path}/encoders.pkl')
        joblib.dump(self.feature_importance, f'{path}/feature_importance.pkl')
        
        print(f"Modelos salvos em {path}")
        
    def load_models(self, path='models/'):
        """Carrega modelos salvos"""
        try:
            self.models = joblib.load(f'{path}/models.pkl')
            self.scalers = joblib.load(f'{path}/scalers.pkl')
            self.encoders = joblib.load(f'{path}/encoders.pkl')
            self.feature_importance = joblib.load(f'{path}/feature_importance.pkl')
            print(f"Modelos carregados de {path}")
            return True
        except Exception as e:
            print(f"Erro ao carregar modelos: {e}")
            return False

def main():
    """Função principal para treinar os modelos"""
    print("=== GOAL PREDICTOR ML SYSTEM ===\n")
    
    # Inicializa o sistema
    predictor = GoalPredictor()
    
    # Carrega dados
    df = predictor.load_data()
    
    if len(df) == 0:
        print("Erro: Nenhum dado encontrado no banco!")
        return
        
    # Treina modelos
    predictor.train_models(df)
    
    # Salva modelos
    predictor.save_models()
    
    print("\n=== SISTEMA PRONTO PARA PRODUÇÃO ===")
    
    # Exemplo de predição
    example_data = {
        'minute': 25,
        'goals_home': 0,
        'goals_away': 0,
        'st_home': 3,
        'st_away': 2,
        'sot_home': 1,
        'sot_away': 1,
        'soff_home': 2,
        'soff_away': 1,
        'da_home': 8,
        'da_away': 5,
        'corners_home': 2,
        'corners_away': 1,
        'bc_home': 1,
        'bc_away': 0,
        'xg_home': 0.8,
        'xg_away': 0.3,
        'league': 'Premier League'
    }
    
    prediction = predictor.predict_live(example_data)
    print(f"\nExemplo de predição (min {example_data['minute']}):")
    print(f"HT Probability: {prediction['ht_probability']:.3f}")
    print(f"FT Probability: {prediction['ft_probability']:.3f}")
    print(f"HT Signal: {prediction['ht_signal']}")
    print(f"FT Signal: {prediction['ft_signal']}")

if __name__ == "__main__":
    main()


# =============================================================================
# SISTEMA DE RETREINAMENTO AUTOMATIZADO (CRON JOB PARA 03:00)
# =============================================================================

class AutoRetrainer:
    """Sistema de retreinamento automático às 3:00 AM"""
    
    def __init__(self, predictor_instance=None):
        self.predictor = predictor_instance or GoalPredictor()
        self.retrain_log_path = 'logs/retrain_log.txt'
        
    def should_retrain(self):
        """Verifica se há dados novos suficientes para retreinar"""
        conn = self.predictor.connect_db()
        
        # Últimos 7 dias de dados
        query = """
        SELECT COUNT(*) as new_ticks
        FROM ticks t 
        JOIN matches m ON t.event_id = m.event_id
        WHERE t.ts >= ?
        """
        
        week_ago = int((datetime.now() - timedelta(days=7)).timestamp() * 1000)
        result = conn.execute(query, (week_ago,)).fetchone()
        conn.close()
        
        new_ticks = result[0] if result else 0
        
        # Retreina se há pelo menos 1000 novos ticks na semana
        return new_ticks >= 1000
        
    def log_retrain_event(self, message):
        """Registra evento de retreinamento"""
        import os
        os.makedirs(os.path.dirname(self.retrain_log_path), exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.retrain_log_path, 'a') as f:
            f.write(f"[{timestamp}] {message}\n")
            
    def daily_retrain(self):
        """Executa retreinamento diário às 3:00 AM"""
        try:
            self.log_retrain_event("Iniciando verificação de retreinamento...")
            
            if not self.should_retrain():
                self.log_retrain_event("Dados insuficientes para retreinamento. Pulando...")
                return False
                
            self.log_retrain_event("Dados suficientes encontrados. Iniciando retreinamento...")
            
            # Carrega dados mais recentes
            df = self.predictor.load_data()
            
            if len(df) == 0:
                self.log_retrain_event("ERRO: Nenhum dado encontrado!")
                return False
                
            # Faz backup dos modelos atuais
            import shutil
            import os
            
            backup_dir = f"models/backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            if os.path.exists('models/'):
                shutil.copytree('models/', backup_dir)
                self.log_retrain_event(f"Backup dos modelos salvos em: {backup_dir}")
            
            # Retreina modelos
            self.predictor.train_models(df)
            
            # Salva novos modelos
            self.predictor.save_models()
            
            self.log_retrain_event("Retreinamento concluído com sucesso!")
            return True
            
        except Exception as e:
            self.log_retrain_event(f"ERRO durante retreinamento: {str(e)}")
            return False

# =============================================================================
# INTEGRAÇÃO COM O LIVE ANALYZER EXISTENTE  
# =============================================================================

class LiveGoalAnalyzer:
    """Integra ML predictions com o sistema de scraping existente"""
    
    def __init__(self):
        self.predictor = GoalPredictor()
        self.predictor.load_models()
        self.active_signals = {}  # Controla sinais ativos por evento
        
    async def on_tick_analyze(self, tick_data):
        """Chamada principal para análise ao vivo (integra com seu scraper)"""
        event_id = tick_data['event_id']
        
        try:
            # Prepara dados do tick atual
            match_data = {
                'minute': tick_data['minute'],
                'goals_home': tick_data['goals_home'],
                'goals_away': tick_data['goals_away'],
                'st_home': tick_data.get('st_home', 0),
                'st_away': tick_data.get('st_away', 0),
                'sot_home': tick_data.get('sot_home', 0),
                'sot_away': tick_data.get('sot_away', 0),
                'soff_home': tick_data.get('soff_home', 0),
                'soff_away': tick_data.get('soff_away', 0),
                'da_home': tick_data.get('da_home', 0),
                'da_away': tick_data.get('da_away', 0),
                'corners_home': tick_data.get('corners_home', 0),
                'corners_away': tick_data.get('corners_away', 0),
                'bc_home': tick_data.get('bc_home', 0),
                'bc_away': tick_data.get('bc_away', 0),
                'xg_home': tick_data.get('xg_home', 0.0),
                'xg_away': tick_data.get('xg_away', 0.0),
                'league': tick_data['league'],
                'home': tick_data['home'],
                'away': tick_data['away']
            }
            
            # Faz predição
            prediction = self.predictor.predict_live(match_data)
            
            # Salva predição no banco
            await self.save_prediction(event_id, tick_data['ts'], prediction)
            
            # Verifica se deve emitir sinal
            await self.check_and_emit_signals(event_id, tick_data, prediction)
            
        except Exception as e:
            print(f"Erro na análise ML para {event_id}: {e}")
            
    async def save_prediction(self, event_id, timestamp, prediction):
        """Salva predição no banco de dados"""
        # Integra com seu sistema de DB existente
        store = require('../db')  # Adaptação necessária
        
        prediction_data = {
            'event_id': event_id,
            'ts': timestamp,
            'ht_probability': prediction['ht_probability'],
            'ft_probability': prediction['ft_probability'],
            'minute': prediction['minute']
        }
        
        # store.savePrediction(prediction_data)  # Implementar na sua estrutura
        
    async def check_and_emit_signals(self, event_id, tick_data, prediction):
        """Verifica e emite sinais baseados nas predições"""
        
        # Evita sinais duplicados
        if event_id in self.active_signals:
            return
            
        signals_to_emit = []
        
        # Sinal HT
        if prediction['ht_signal']:
            signal = {
                'type': 'HT',
                'event_id': event_id,
                'league': tick_data['league'],
                'home': tick_data['home'],
                'away': tick_data['away'],
                'minute': tick_data['minute'],
                'probability': prediction['ht_probability'],
                'expected_return': self.predictor.HT_REWARD,
                'risk': abs(self.predictor.LOSS_PENALTY),
                'timestamp': tick_data['ts']
            }
            signals_to_emit.append(signal)
            
        # Sinal FT  
        if prediction['ft_signal']:
            expected_return = (
                self.predictor.FT_EARLY_REWARD if tick_data['minute'] <= 45 
                else self.predictor.FT_LATE_REWARD
            )
            
            signal = {
                'type': 'FT',
                'event_id': event_id,
                'league': tick_data['league'], 
                'home': tick_data['home'],
                'away': tick_data['away'],
                'minute': tick_data['minute'],
                'probability': prediction['ft_probability'],
                'expected_return': expected_return,
                'risk': abs(self.predictor.LOSS_PENALTY),
                'timestamp': tick_data['ts']
            }
            signals_to_emit.append(signal)
            
        # Emite sinais
        for signal in signals_to_emit:
            await self.emit_signal(signal)
            
        # Marca como tendo sinais ativos
        if signals_to_emit:
            self.active_signals[event_id] = {
                'signals': signals_to_emit,
                'timestamp': tick_data['ts']
            }
            
    async def emit_signal(self, signal):
        """Emite sinal para o painel/sistema de apostas"""
        print(f"\n🚨 SINAL EMITIDO 🚨")
        print(f"Tipo: {signal['type']}")
        print(f"Jogo: {signal['home']} vs {signal['away']}")
        print(f"Liga: {signal['league']}")
        print(f"Minuto: {signal['minute']}")
        print(f"Probabilidade: {signal['probability']:.1%}")
        print(f"Retorno Esperado: +{signal['expected_return']:.1f} units")
        print(f"Risco: {signal['risk']:.1f} units")
        print("=" * 50)
        
        # Integra com seu sistema de notificações/painel
        # await notify_panel(signal)
        # await log_signal_to_db(signal)
        
    def cleanup_finished_matches(self):
        """Remove sinais de jogos finalizados"""
        # Implementar lógica para limpar sinais antigos
        pass

# =============================================================================
# SCRIPT DE INSTALAÇÃO DO CRON JOB
# =============================================================================

def setup_daily_retrain_cron():
    """Configura cron job para retreinamento às 3:00 AM"""
    import subprocess
    import os
    
    script_path = os.path.abspath(__file__)
    cron_command = f"0 3 * * * cd {os.path.dirname(script_path)} && python3 {script_path} --retrain"
    
    try:
        # Adiciona entrada no crontab
        result = subprocess.run(
            f'(crontab -l 2>/dev/null; echo "{cron_command}") | crontab -',
            shell=True,
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print(f"✅ Cron job configurado: Retreinamento diário às 3:00 AM")
            print(f"Comando: {cron_command}")
        else:
            print(f"❌ Erro ao configurar cron job: {result.stderr}")
            
    except Exception as e:
        print(f"❌ Erro ao configurar cron job: {e}")

# =============================================================================
# CLI PARA DIFERENTES OPERAÇÕES
# =============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "--retrain":
            # Retreinamento automático
            retrainer = AutoRetrainer()
            success = retrainer.daily_retrain()
            sys.exit(0 if success else 1)
            
        elif sys.argv[1] == "--setup-cron":
            # Configurar cron job
            setup_daily_retrain_cron()
            
        elif sys.argv[1] == "--predict":
            # Teste de predição
            predictor = GoalPredictor()
            if predictor.load_models():
                # Exemplo de uso
                test_data = {
                    'minute': 28,
                    'goals_home': 0,
                    'goals_away': 1,
                    'st_home': 5,
                    'st_away': 3,
                    'sot_home': 2,
                    'sot_away': 2,
                    'league': 'Premier League'
                }
                result = predictor.predict_live(test_data)
                print("Predição de teste:")
                print(result)
            else:
                print("Erro: Modelos não encontrados. Execute treinamento primeiro.")
                
    else:
        # Treinamento inicial
        main()