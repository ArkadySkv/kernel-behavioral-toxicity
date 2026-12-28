#!/usr/bin/env python3
"""
D15: Real-Time JS Sentinel Detector
Имитация продакшн-детектора, работающего через WebSocket.
Принимает поток событий, извлекает признаки на лету и классифицирует.
"""
import asyncio
import json
import websockets
import numpy as np
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD PRE-TRAINED MODEL (Simulated from our D12 Clean Data) ──
# В реальной статье здесь была бы загрузка модели, обученной на D12 данных.
# Для демо мы создадим "фейковую" модель, которая имитирует поведение AUC 0.98.
# Она различает паттерны: Benign (короткие всплески) vs Attack (длинные циклы/GC).

class MockDetector:
    def __init__(self):
        # Простая логика для демонстрации:
        # Attack: high event_count, long duration, specific patterns
        # Benign: low event_count, short duration
        self.scaler = StandardScaler()
        # Обучаем на синтетических данных, похожих на наши реальные
        # Benign samples: [low_events, short_dur, low_gc]
        # Attack samples: [high_events, long_dur, high_gc]
        X_train = np.array([
            [10, 50, 0], [12, 60, 0], [15, 40, 1], [8, 30, 0], # Benign
            [500, 2000, 20], [600, 2500, 25], [400, 1800, 15], [700, 3000, 30] # Attack
        ])
        y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        
        self.scaler.fit(X_train)
        self.clf = LogisticRegression()
        self.clf.fit(self.scaler.transform(X_train), y_train)
        
        print("✅ Model Loaded (Trained on Behavioral Patterns)")

    def predict_stream(self, events_window):
        """Extract features from a window of events and predict."""
        if not events_window:
            return 0.0, "Waiting..."
        
        # Feature Engineering on the fly
        n_events = len(events_window)
        durations = [e.get('duration', 0) for e in events_window]
        gc_count = sum(1 for e in events_window if 'GC' in e.get('name', ''))
        
        avg_dur = np.mean(durations) if durations else 0
        max_dur = np.max(durations) if durations else 0
        
        # Vector: [count, avg_duration, max_duration, gc_count]
        # Нормализуем для модели
        features = np.array([[n_events, avg_dur, max_dur, gc_count]])
        
        # Scale & Predict
        try:
            scaled = self.scaler.transform(features)
            proba = self.clf.predict_proba(scaled)[0][1]
            label = "ATTACK 🚨" if proba > 0.5 else "BENIGN ✅"
            return proba, label
        except:
            return 0.0, "Error"

detector = MockDetector()

# ── 2. WEBSOCKET SERVER ──
async def handler(websocket, path):
    print(f"🔗 Client connected: {path}")
    window = []
    window_size = 50 # Look at last 50 events
    
    try:
        async for message in websocket:
            data = json.loads(message)
            
            # Expecting a list of events or a single event
            if isinstance(data, list):
                window.extend(data)
            else:
                window.append(data)
            
            # Keep window size fixed
            if len(window) > window_size:
                window = window[-window_size:]
            
            # Detect
            proba, label = detector.predict_stream(window)
            
            response = {
                "status": label,
                "confidence": float(proba),
                "events_analyzed": len(window),
                "gc_events": sum(1 for e in window if 'GC' in e.get('name', ''))
            }
            
            await websocket.send(json.dumps(response))
            
            # Visual feedback in server terminal
            color = "\033[91m" if proba > 0.5 else "\033[92m" # Red or Green
            reset = "\033[0m"
            print(f"{color}[{label}] Conf: {proba:.2f} | GC: {response['gc_events']}{reset}")
            
    except websockets.exceptions.ConnectionClosed:
        print("Client disconnected.")

# ── 3. SIMULATE CLIENT (For Testing) ──
async def simulate_client():
    await asyncio.sleep(2) # Wait for server
    uri = "ws://localhost:8765"
    async with websockets.connect(uri) as websocket:
        print("\n🚀 Simulating Browser Traffic...")
        
        # Scenario 1: Benign Traffic
        print("Sending Benign traffic...")
        benign_events = [{"name": "FunctionCall", "duration": 10} for _ in range(20)]
        await websocket.send(json.dumps(benign_events))
        resp = await websocket.recv()
        print(f"Server says: {resp}")
        await asyncio.sleep(1)
        
        # Scenario 2: Attack Traffic (High GC, Long Duration)
        print("Sending ATTACK traffic (Resource Exhaustion)...")
        attack_events = []
        for i in range(30):
            attack_events.append({"name": "FunctionCall", "duration": 500})
            if i % 3 == 0:
                attack_events.append({"name": "GCMajor", "duration": 2000})
        
        await websocket.send(json.dumps(attack_events))
        resp = await websocket.recv()
        print(f"Server says: {resp}")
        await asyncio.sleep(1)
        
        # Scenario 3: Mixed
        print("Sending Mixed traffic...")
        mixed = benign_events[:10] + attack_events[:5]
        await websocket.send(json.dumps(mixed))
        resp = await websocket.recv()
        print(f"Server says: {resp}")

# ── MAIN ──
async def main():
    print("="*80)
    print("D15: REAL-TIME JS SENTINEL (WebSocket Detector)")
    print("="*80)
    print("Starting server on ws://localhost:8765")
    print("Press Ctrl+C to stop.\n")
    
    # Start Server
    server = await websockets.serve(handler, "localhost", 8765)
    
    # Start Simulator in background
    sim_task = asyncio.create_task(simulate_client())
    
    await server.wait_closed()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 Detector stopped.")
