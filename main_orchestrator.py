#!/usr/bin/env python3
"""
Sistema Orquestrador Principal - Goal Prediction System
Coordena: Scraper -> Database -> ML Predictor -> Web Panel

Execução: python main_orchestrator.py
"""

import asyncio
import json
import logging
import sqlite3
import threading
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
import subprocess
import sys
import os

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/system.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('GoalPredictionSystem')

class DatabaseManager:
    """Gerencia conexões e operações do banco de dados"""
    
    def __init__(self, db_path='data/events.db'):
        self.db_path = db_path
        self.ensure_tables()
        
    def ensure_tables(self):
        """Garante que todas as tabelas existem"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        with sqlite3.connect(self.db_path) as conn:
            # Tabelas do scraper (já existentes)
            conn.execute('''
                CREATE TABLE IF NOT EXISTS matches (
                    event_id TEXT PRIMARY KEY,
                    url TEXT,
                    league TEXT,
                    home TEXT,
                    away TEXT,
                    created_at INTEGER
                )
            ''')
            
            conn.execute('''
                CREATE TABLE IF NOT EXISTS ticks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT,
                    ts INTEGER,
                    minute INTEGER,
                    status TEXT,
                    goals_home INTEGER,
                    goals_away INTEGER,
                    st_home INTEGER, st_away INTEGER,
                    sot_home INTEGER, sot_away INTEGER,
                    soff_home INTEGER, soff_away INTEGER,
                    da_home INTEGER, da_away INTEGER,
                    corners_home INTEGER, corners_away INTEGER,
                    sblk_home INTEGER, sblk_away INTEGER,
                    bc_home INTEGER, bc_away INTEGER,
                    xg_home REAL, xg_away REAL
                )
            ''')
            
            # Novas tabelas para o sistema ML
            conn.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT,
                    ts INTEGER,
                    minute INTEGER,
                    ht_probability REAL,
                    ft_probability REAL,
                    model_version TEXT,
                    created_at INTEGER
                )
            ''')
            
            conn.execute('''
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT,
                    signal_type TEXT,  -- 'HT' ou 'FT'
                    minute INTEGER,
                    probability REAL,
                    expected_return REAL,
                    risk REAL,
                    status TEXT,  -- 'ACTIVE', 'WIN', 'LOSS'
                    entry_time INTEGER,
                    close_time INTEGER,
                    result_goals_home INTEGER,
                    result_goals_away INTEGER,
                    pnl REAL
                )
            ''')
            
            conn.execute('''
                CREATE TABLE IF NOT EXISTS system_stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT,
                    total_signals INTEGER,
                    winning_signals INTEGER,
                    total_pnl REAL,
                    bankroll REAL,
                    win_rate REAL,
                    updated_at INTEGER
                )
            ''')
            
            conn.commit()
            
    def get_active_matches(self) -> List[Dict]:
        """Retorna jogos ativos sendo monitorados"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute('''
                SELECT DISTINCT m.*, 
                       t.minute, t.status, t.goals_home, t.goals_away,
                       t.ts as last_update
                FROM matches m
                JOIN ticks t ON m.event_id = t.event_id
                WHERE t.ts = (
                    SELECT MAX(ts) FROM ticks t2 WHERE t2.event_id = m.event_id
                )
                AND (t.status NOT LIKE '%Encerrado%' 
                     AND t.status NOT LIKE '%Final%'
                     AND t.status NOT LIKE '%Terminado%')
                ORDER BY t.ts DESC
            ''')
            return [dict(row) for row in cursor.fetchall()]
            
    def save_prediction(self, prediction_data: Dict):
        """Salva predição no banco"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT INTO predictions 
                (event_id, ts, minute, ht_probability, ft_probability, model_version, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                prediction_data['event_id'],
                prediction_data['ts'],
                prediction_data['minute'],
                prediction_data['ht_probability'],
                prediction_data['ft_probability'],
                prediction_data.get('model_version', '1.0'),
                int(time.time() * 1000)
            ))
            conn.commit()
            
    def save_signal(self, signal_data: Dict):
        """Salva sinal emitido"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT INTO signals 
                (event_id, signal_type, minute, probability, expected_return, risk, 
                 status, entry_time)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                signal_data['event_id'],
                signal_data['type'],
                signal_data['minute'],
                signal_data['probability'],
                signal_data['expected_return'],
                signal_data['risk'],
                'ACTIVE',
                signal_data['timestamp']
            ))
            conn.commit()
            
    def get_dashboard_data(self) -> Dict:
        """Retorna dados para o painel"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            # Jogos ativos
            active_matches = self.get_active_matches()
            
            # Sinais ativos
            active_signals = conn.execute('''
                SELECT s.*, m.home, m.away, m.league
                FROM signals s
                JOIN matches m ON s.event_id = m.event_id
                WHERE s.status = 'ACTIVE'
                ORDER BY s.entry_time DESC
            ''').fetchall()
            
            # Estatísticas do dia
            today = datetime.now().strftime('%Y-%m-%d')
            stats = conn.execute('''
                SELECT COUNT(*) as total_signals,
                       SUM(CASE WHEN status = 'WIN' THEN 1 ELSE 0 END) as wins,
                       SUM(CASE WHEN status = 'LOSS' THEN 1 ELSE 0 END) as losses,
                       SUM(pnl) as total_pnl
                FROM signals 
                WHERE date(entry_time/1000, 'unixepoch') = ?
            ''', (today,)).fetchone()
            
            return {
                'active_matches': [dict(match) for match in active_matches],
                'active_signals': [dict(signal) for signal in active_signals],
                'daily_stats': dict(stats) if stats else {
                    'total_signals': 0, 'wins': 0, 'losses': 0, 'total_pnl': 0.0
                },
                'last_update': int(time.time() * 1000)
            }

class MLPredictor:
    """Wrapper para o sistema ML de predições"""
    
    def __init__(self):
        self.predictor = None
        self.is_loaded = False
        self.load_models()
        
    def load_models(self):
        """Carrega modelos ML"""
        try:
            # Importa o sistema ML que criamos
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
            from goal_predictor import GoalPredictor
            
            self.predictor = GoalPredictor()
            self.is_loaded = self.predictor.load_models()
            
            if not self.is_loaded:
                logger.warning("Modelos ML não encontrados. Executando treinamento inicial...")
                # Auto-treina se não existir modelo
                self.train_initial_models()
                
        except Exception as e:
            logger.error(f"Erro ao carregar ML: {e}")
            self.is_loaded = False
            
    def train_initial_models(self):
        """Treina modelos iniciais se não existirem"""
        try:
            df = self.predictor.load_data()
            if len(df) > 1000:  # Mínimo de dados
                logger.info("Iniciando treinamento inicial dos modelos...")
                self.predictor.train_models(df)
                self.predictor.save_models()
                self.is_loaded = True
                logger.info("Treinamento inicial concluído!")
            else:
                logger.warning("Dados insuficientes para treinamento inicial")
        except Exception as e:
            logger.error(f"Erro no treinamento inicial: {e}")
            
    def predict(self, match_data: Dict) -> Optional[Dict]:
        """Faz predição para um tick de jogo"""
        if not self.is_loaded:
            return None
            
        try:
            return self.predictor.predict_live(match_data)
        except Exception as e:
            logger.error(f"Erro na predição: {e}")
            return None

class SignalManager:
    """Gerencia sinais de entrada e saída"""
    
    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager
        self.active_signals = {}
        self.bankroll = 100.0  # Bankroll inicial: 100 unidades
        
    async def process_prediction(self, event_id: str, tick_data: Dict, prediction: Dict):
        """Processa predição e emite sinais se necessário"""
        
        # Evita sinais duplicados para o mesmo jogo
        if event_id in self.active_signals:
            return
            
        signals_to_emit = []
        
        # Verifica sinal HT
        if prediction.get('ht_signal', False):
            signal = {
                'event_id': event_id,
                'type': 'HT',
                'minute': tick_data['minute'],
                'probability': prediction['ht_probability'],
                'expected_return': 0.2,
                'risk': 1.0,
                'timestamp': tick_data['ts'],
                'match_info': {
                    'home': tick_data['home'],
                    'away': tick_data['away'],
                    'league': tick_data['league']
                }
            }
            signals_to_emit.append(signal)
            
        # Verifica sinal FT
        if prediction.get('ft_signal', False):
            expected_return = 0.1 if tick_data['minute'] <= 45 else 0.2
            
            signal = {
                'event_id': event_id,
                'type': 'FT',
                'minute': tick_data['minute'],
                'probability': prediction['ft_probability'],
                'expected_return': expected_return,
                'risk': 1.0,
                'timestamp': tick_data['ts'],
                'match_info': {
                    'home': tick_data['home'],
                    'away': tick_data['away'],
                    'league': tick_data['league']
                }
            }
            signals_to_emit.append(signal)
            
        # Emite sinais
        for signal in signals_to_emit:
            await self.emit_signal(signal)
            
    async def emit_signal(self, signal: Dict):
        """Emite sinal e registra no sistema"""
        try:
            # Calcula stake (10% da banca)
            stake = self.bankroll * 0.1
            
            logger.info(f"🚨 SINAL EMITIDO: {signal['type']} - "
                       f"{signal['match_info']['home']} vs {signal['match_info']['away']} "
                       f"(Min {signal['minute']}) - Prob: {signal['probability']:.1%}")
            
            # Salva no banco
            self.db.save_signal(signal)
            
            # Marca como ativo
            self.active_signals[signal['event_id']] = {
                'signals': [signal],
                'entry_time': signal['timestamp']
            }
            
            # Notifica painel web (via WebSocket futuramente)
            await self.notify_panel(signal)
            
        except Exception as e:
            logger.error(f"Erro ao emitir sinal: {e}")
            
    async def notify_panel(self, signal: Dict):
        """Notifica painel web sobre novo sinal"""
        # Implementação futura com WebSockets
        pass
        
    def check_signal_results(self):
        """Verifica resultados dos sinais ativos"""
        # Implementação para verificar se sinais foram winners ou losers
        # Atualiza bankroll baseado nos resultados
        pass

class ScraperManager:
    """Gerencia o processo do scraper Node.js"""
    
    def __init__(self):
        self.scraper_process = None
        self.scraper_path = "src/scraper/livescore_scraper.js"
        
    def start_scraper(self):
        """Inicia o scraper em processo separado"""
        try:
            if not os.path.exists(self.scraper_path):
                logger.error(f"Scraper não encontrado em: {self.scraper_path}")
                return False
                
            logger.info("Iniciando scraper...")
            self.scraper_process = subprocess.Popen(
                ['node', self.scraper_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=os.path.dirname(os.path.abspath(self.scraper_path))
            )
            
            logger.info(f"Scraper iniciado com PID: {self.scraper_process.pid}")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao iniciar scraper: {e}")
            return False
            
    def stop_scraper(self):
        """Para o scraper"""
        if self.scraper_process:
            try:
                self.scraper_process.terminate()
                self.scraper_process.wait(timeout=10)
                logger.info("Scraper parado com sucesso")
            except subprocess.TimeoutExpired:
                self.scraper_process.kill()
                logger.warning("Scraper forçado a parar")
            except Exception as e:
                logger.error(f"Erro ao parar scraper: {e}")
                
    def is_running(self) -> bool:
        """Verifica se o scraper está rodando"""
        return (self.scraper_process and 
                self.scraper_process.poll() is None)

class WebPanelManager:
    """Gerencia o painel web"""
    
    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager
        self.web_process = None
        
    def start_web_panel(self):
        """Inicia servidor web para o painel"""
        try:
            # Será implementado - por enquanto só logger
            logger.info("Painel web iniciaria aqui...")
            return True
        except Exception as e:
            logger.error(f"Erro ao iniciar painel web: {e}")
            return False

class SystemOrchestrator:
    """Orquestrador principal do sistema"""
    
    def __init__(self):
        # Inicializa componentes
        self.db = DatabaseManager()
        self.ml_predictor = MLPredictor()
        self.signal_manager = SignalManager(self.db)
        self.scraper_manager = ScraperManager()
        self.web_manager = WebPanelManager(self.db)
        
        # Estado do sistema
        self.is_running = False
        self.last_tick_check = 0
        
        # Configurações
        self.tick_check_interval = 5  # Verifica novos ticks a cada 5s
        
    async def start_system(self):
        """Inicia todo o sistema"""
        logger.info("🚀 Iniciando Goal Prediction System...")
        
        try:
            # 1. Inicia scraper
            if not self.scraper_manager.start_scraper():
                logger.error("Falha ao iniciar scraper. Sistema abortado.")
                return False
                
            # Aguarda scraper inicializar
            await asyncio.sleep(10)
            
            # 2. Inicia painel web
            if not self.web_manager.start_web_panel():
                logger.warning("Falha ao iniciar painel web. Continuando...")
                
            # 3. Inicia loop principal
            self.is_running = True
            logger.info("✅ Sistema iniciado com sucesso!")
            
            await self.main_loop()
            
        except Exception as e:
            logger.error(f"Erro crítico na inicialização: {e}")
            traceback.print_exc()
            await self.shutdown()
            return False
            
    async def main_loop(self):
        """Loop principal do sistema"""
        logger.info("Iniciando loop principal...")
        
        while self.is_running:
            try:
                # Verifica se scraper ainda está rodando
                if not self.scraper_manager.is_running():
                    logger.warning("Scraper parou. Tentando reiniciar...")
                    self.scraper_manager.start_scraper()
                    await asyncio.sleep(10)
                    continue
                    
                # Processa novos ticks
                await self.process_new_ticks()
                
                # Verifica resultados de sinais
                self.signal_manager.check_signal_results()
                
                # Aguarda próximo ciclo
                await asyncio.sleep(self.tick_check_interval)
                
            except KeyboardInterrupt:
                logger.info("Interrupção pelo usuário. Parando sistema...")
                break
            except Exception as e:
                logger.error(f"Erro no loop principal: {e}")
                await asyncio.sleep(self.tick_check_interval)
                
        await self.shutdown()
        
    async def process_new_ticks(self):
        """Processa novos ticks do banco de dados"""
        try:
            current_time = int(time.time() * 1000)
            
            # Busca ticks novos desde a última verificação
            with sqlite3.connect(self.db.db_path) as conn:
                conn.row_factory = sqlite3.Row
                
                cursor = conn.execute('''
                    SELECT t.*, m.home, m.away, m.league
                    FROM ticks t
                    JOIN matches m ON t.event_id = m.event_id
                    WHERE t.ts > ?
                    AND t.minute IS NOT NULL
                    AND t.minute BETWEEN 1 AND 89
                    ORDER BY t.ts ASC
                ''', (self.last_tick_check,))
                
                new_ticks = cursor.fetchall()
                
            if new_ticks:
                logger.info(f"Processando {len(new_ticks)} novos ticks...")
                
                for tick_row in new_ticks:
                    await self.process_single_tick(dict(tick_row))
                    
                # Atualiza timestamp da última verificação
                self.last_tick_check = current_time
                
        except Exception as e:
            logger.error(f"Erro ao processar ticks: {e}")
            
    async def process_single_tick(self, tick_data: Dict):
        """Processa um único tick"""
        try:
            event_id = tick_data['event_id']
            
            # Prepara dados para ML
            ml_data = {
                'minute': tick_data['minute'],
                'goals_home': tick_data.get('goals_home', 0),
                'goals_away': tick_data.get('goals_away', 0),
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
                'league': tick_data.get('league', 'Unknown'),
                'home': tick_data.get('home', ''),
                'away': tick_data.get('away', '')
            }
            
            # Faz predição
            prediction = self.ml_predictor.predict(ml_data)
            
            if prediction:
                # Salva predição
                pred_data = {
                    'event_id': event_id,
                    'ts': tick_data['ts'],
                    'minute': tick_data['minute'],
                    'ht_probability': prediction['ht_probability'],
                    'ft_probability': prediction['ft_probability']
                }
                self.db.save_prediction(pred_data)
                
                # Processa possíveis sinais
                await self.signal_manager.process_prediction(event_id, tick_data, prediction)
                
        except Exception as e:
            logger.error(f"Erro ao processar tick {tick_data.get('event_id', 'unknown')}: {e}")
            
    async def shutdown(self):
        """Para todos os componentes do sistema"""
        logger.info("🛑 Parando sistema...")
        
        self.is_running = False
        
        # Para scraper
        self.scraper_manager.stop_scraper()
        
        # Para painel web (se implementado)
        # self.web_manager.stop_web_panel()
        
        logger.info("Sistema parado com sucesso.")
        
    def get_system_status(self) -> Dict:
        """Retorna status atual do sistema"""
        return {
            'is_running': self.is_running,
            'scraper_running': self.scraper_manager.is_running(),
            'ml_loaded': self.ml_predictor.is_loaded,
            'active_signals': len(self.signal_manager.active_signals),
            'bankroll': self.signal_manager.bankroll,
            'last_tick_check': self.last_tick_check
        }

# =====================================================
# FUNÇÕES DE CLI E INICIALIZAÇÃO
# =====================================================

async def main():
    """Função principal"""
    
    # Cria diretórios necessários
    os.makedirs('data', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Inicializa sistema
    orchestrator = SystemOrchestrator()
    
    # Handlers para parar graciosamente
    import signal
    
    def signal_handler(signum, frame):
        logger.info(f"Sinal {signum} recebido. Parando sistema...")
        orchestrator.is_running = False
        
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # Inicia sistema
        await orchestrator.start_system()
        
    except Exception as e:
        logger.error(f"Erro fatal: {e}")
        traceback.print_exc()
    finally:
        await orchestrator.shutdown()

def print_usage():
    """Mostra instruções de uso"""
    print("""
🎯 Goal Prediction System - Sistema Orquestrador

Uso:
    python main_orchestrator.py              # Inicia sistema completo
    python main_orchestrator.py --status     # Mostra status do sistema
    python main_orchestrator.py --setup      # Configuração inicial

Componentes:
    ✅ Scraper (Node.js)     - Coleta dados ao vivo
    ✅ Database              - Armazena ticks e sinais  
    ✅ ML Predictor          - Análise e predições
    ✅ Signal Manager        - Gestão de sinais
    📋 Web Panel (futuro)    - Interface de monitoramento

Configuração inicial necessária:
    1. Node.js instalado
    2. Dependências Python: pip install -r requirements.txt
    3. Scraper em: src/scraper/livescore_scraper.js
    """)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "--status":
            print("Verificando status do sistema...")
            # Implementar verificação de status
            
        elif sys.argv[1] == "--setup":
            print("Executando configuração inicial...")
            # Implementar setup inicial
            
        elif sys.argv[1] == "--help":
            print_usage()
            
        else:
            print_usage()
    else:
        # Execução normal
        try:
            asyncio.run(main())
        except KeyboardInterrupt:
            print("\nSistema interrompido pelo usuário.")
        except Exception as e:
            logger.error(f"Erro na execução: {e}")
            traceback.print_exc()
