"""
Servidor web para o painel de monitoramento
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
import json
import asyncio
import sqlite3
from datetime import datetime
import uvicorn
import os
from typing import List

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except:
                self.active_connections.remove(connection)

app = FastAPI(title="Goal Prediction Dashboard")
manager = ConnectionManager()

# Serve arquivos estáticos
@app.get("/")
async def dashboard():
    """Serve o painel principal"""
    try:
        with open("web_dashboard.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse("Dashboard não encontrado. Execute setup.py primeiro.")

@app.get("/api/data")
async def get_dashboard_data():
    """API para dados do dashboard"""
    try:
        from main_orchestrator import DatabaseManager
        db = DatabaseManager()
        data = db.get_dashboard_data()
        return data
    except Exception as e:
        return {"error": str(e)}

@app.get("/api/system/status")
async def get_system_status():
    """Status do sistema"""
    return {
        "timestamp": int(datetime.now().timestamp() * 1000),
        "status": "running",
        "version": "1.0.0"
    }

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket para updates em tempo real"""
    await manager.connect(websocket)
    try:
        while True:
            # Envia dados a cada 5 segundos
            from main_orchestrator import DatabaseManager
            db = DatabaseManager()
            data = db.get_dashboard_data()
            await websocket.send_text(json.dumps(data))
            await asyncio.sleep(5)
    except WebSocketDisconnect:
        manager.disconnect(websocket)

async def notify_new_signal(signal_data):
    """Notifica clientes sobre novo sinal"""
    message = {
        "type": "new_signal",
        "data": signal_data
    }
    await manager.broadcast(json.dumps(message))

def start_web_server(host="localhost", port=8000):
    """Inicia servidor web"""
    uvicorn.run(app, host=host, port=port, log_level="info")

if __name__ == "__main__":
    start_web_server()