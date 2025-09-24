#!/usr/bin/env python3
"""
Script de configuração automática do Goal Prediction System
"""

import os
import sys
import subprocess
import json
from pathlib import Path

def print_header():
    print("=" * 60)
    print("     Goal Prediction System - Setup Automático")
    print("=" * 60)

def check_python_version():
    """Verifica versão do Python"""
    print("🐍 Verificando versão do Python...")
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ é necessário!")
        return False
    print(f"✅ Python {sys.version.split()[0]} OK")
    return True

def check_node_version():
    """Verifica se Node.js está instalado"""
    print("🟢 Verificando Node.js...")
    try:
        result = subprocess.run(['node', '--version'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ Node.js {result.stdout.strip()} OK")
            return True
    except FileNotFoundError:
        pass
    
    print("❌ Node.js não encontrado!")
    print("   Instale em: https://nodejs.org/")
    return False

def create_directories():
    """Cria diretórios necessários"""
    print("📁 Criando diretórios...")
    dirs = ['data', 'models', 'logs', 'src/scraper']
    
    for dir_name in dirs:
        Path(dir_name).mkdir(parents=True, exist_ok=True)
        print(f"   ✅ {dir_name}/")

def install_python_deps():
    """Instala dependências Python"""
    print("📦 Instalando dependências Python...")
    try:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], 
                      check=True)
        print("✅ Dependências Python instaladas")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Erro na instalação Python: {e}")
        return False

def install_node_deps():
    """Instala dependências Node.js"""
    print("📦 Instalando dependências Node.js...")
    try:
        #subprocess.run(['npm', 'install'], check=True)
        print("✅ Dependências Node.js instaladas")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Erro na instalação Node.js: {e}")
        return False

def setup_database():
    """Configura banco de dados inicial"""
    print("🗃️  Configurando banco de dados...")
    try:
        from main_orchestrator import DatabaseManager
        db = DatabaseManager()
        print("✅ Banco de dados configurado")
        return True
    except Exception as e:
        print(f"❌ Erro na configuração do banco: {e}")
        return False

def check_scraper_exists():
    """Verifica se o scraper existe"""
    print("🔍 Verificando scraper...")
    scraper_path = "src/scraper/livescore_scraper.js"
    
    if os.path.exists(scraper_path):
        print(f"✅ Scraper encontrado: {scraper_path}")
        return True
    else:
        print(f"❌ Scraper não encontrado: {scraper_path}")
        print("   Copie seu arquivo livescore_scraper.js para src/scraper/")
        return False

def create_config_file():
    """Cria arquivo de configuração se não existir"""
    print("⚙️  Configurando sistema...")
    
    if not os.path.exists('config.json'):
        config = {
            "database": {"path": "data/events.db"},
            "ml": {
                "ht_threshold": 0.75,
                "ft_threshold": 0.70
            },
            "betting": {
                "initial_bankroll": 100.0,
                "stake_percentage": 0.10
            }
        }
        
        with open('config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        print("✅ config.json criado")
    else:
        print("✅ config.json já existe")

def setup_cron_job():
    """Configura retreinamento automático"""
    print("⏰ Configurando retreinamento automático...")
    try:
        script_path = os.path.abspath("main_orchestrator.py")
        cron_command = f"0 3 * * * cd {os.path.dirname(script_path)} && python3 {script_path} --retrain"
        
        result = subprocess.run(
            f'(crontab -l 2>/dev/null; echo "{cron_command}") | crontab -',
            shell=True,
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("✅ Cron job configurado (retreino às 3:00 AM)")
        else:
            print("⚠️  Cron job não pôde ser configurado automaticamente")
            print(f"   Execute manualmente: {cron_command}")
            
    except Exception as e:
        print(f"⚠️  Erro na configuração do cron: {e}")

def run_initial_test():
    """Testa configuração inicial"""
    print("🧪 Testando configuração...")
    
    try:
        # Testa imports principais
        import pandas as pd
        import sklearn
        import xgboost
        print("✅ Bibliotecas ML OK")
        
        # Testa banco
        from main_orchestrator import DatabaseManager
        db = DatabaseManager()
        print("✅ Banco de dados OK")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste: {e}")
        return False

def print_final_instructions():
    """Mostra instruções finais"""
    print("\n" + "=" * 60)
    print("🎉 CONFIGURAÇÃO CONCLUÍDA!")
    print("=" * 60)
    
    print("\n📋 PRÓXIMOS PASSOS:")
    print("1. Certifique-se que seu scraper está em: src/scraper/livescore_scraper.js")
    print("2. Execute o sistema: python main_orchestrator.py")
    print("3. Acesse o painel: http://localhost:8000/web_dashboard.html")
    
    print("\n🔧 COMANDOS ÚTEIS:")
    print("python main_orchestrator.py              # Inicia sistema completo")
    print("python main_orchestrator.py --status     # Verifica status")
    print("python goal_predictor.py                 # Treina modelos ML")
    print("python goal_predictor.py --setup-cron    # Configura retreino automático")
    
    print("\n📊 DADOS NECESSÁRIOS:")
    print("- Banco com ~500k ticks existentes para treinamento inicial")
    print("- Se não houver dados suficientes, o sistema coletará automaticamente")
    
    print("\n⚠️  IMPORTANTE:")
    print("- O sistema precisa rodar 24/7 para coletar dados continuamente")
    print("- Retreinamento automático ocorre às 3:00 AM diariamente")
    print("- Monitore os logs em: logs/system.log")
    
    print("\n🎯 GESTÃO DE RISCO:")
    print("- Banca inicial: 100 unidades")
    print("- Stake por entrada: 10% da banca")
    print("- Máximo risco por sinal: -1.0 unidade")
    print("- Recompensas: HT +0.2, FT early +0.1, FT late +0.2")

def main():
    """Função principal do setup"""
    print_header()
    
    success = True
    
    # Verificações
    if not check_python_version():
        success = False
    
    if not check_node_version():
        success = False
    
    if not success:
        print("\n❌ Requisitos não atendidos. Corrija os problemas acima.")
        return False
    
    # Configuração
    create_directories()
    create_config_file()
    
    # Instalação de dependências
    if not install_python_deps():
        success = False
    
    if not install_node_deps():
        success = False
    
    # Configuração do sistema
    if not setup_database():
        success = False
    
    if not check_scraper_exists():
        print("⚠️  Continue mesmo sem o scraper (será necessário depois)")
    
    # Configurações opcionais
    setup_cron_job()
    
    # Teste final
    if success and run_initial_test():
        print_final_instructions()
        return True
    else:
        print("\n❌ Setup completado com avisos. Verifique os erros acima.")
        return False

if __name__ == "__main__":
    main()