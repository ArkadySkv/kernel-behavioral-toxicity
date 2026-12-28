#!/usr/bin/env python3
"""
D15 Fixed: Real-Time JS Sentinel Detector
Robust logic with explicit thresholds and better error handling.
"""
import asyncio
import json
import websockets
import numpy as np
import warnings
warnings.filterwarnings('ignore')

class SimpleDetector:
    def __init__(self):
        print("✅ Detector Initialized (Rule-Based Heuristic)")
        # Thresholds derived from our research (Paper 5 analysis)
        # Attack patterns: High event density, Long durations, Frequent GC
        self.thresholds = {
            'max_events': 30,      # If > 30 events in window -> suspicious
            'avg_duration': 100,   # If avg duration > 100ms -> heavy load
            'gc_ratio': 0.1        # If > 10% of events are GC -> likely attack
        }

    def predict_stream(self, events_window):
        if not events_window:
            return 0.0, "Waiting..."
        
        n_events = len(events_window)
        durations = [float(e.get('duration', 0)) for e in events_window]
        gc_count = sum(1 for e in events_window if 'GC' in e.get('name', ''))
        
        avg_dur = np.mean(durations) if durations else 0
        max_dur = np.max(durations) if durations else 0
        gc_ratio = gc_count / n_events if n_events > 0 else 0
        
        # Scoring Logic (0.0 to 1.0)
        score = 0.0
        
        # Factor 1: Event Density
        if n_events > self.thresholds['max_events']:
            score += 0.4
        
        # Factor 2: Duration Intensity
        if avg_dur > self.thresholds['avg_duration']:
            score += 0.3
        elif max_dur > 1000: # Single very long event
            score += 0.2
            
        # Factor 3: GC Pressure
        if gc_ratio > self.thresholds['gc_ratio']:
            score += 0.3
            
        # Cap score at 1.0
        score = min(score, 1.0)
        
        label = "ATTACK 🚨" if score > 0.5 else "BENIGN ✅"
        
        # Debug info
        debug_msg = f"(Events:{n_events}, AvgDur:{avg_dur:.1f}, GC:{gc_count})"
        
        return score, label, debug_msg

detector = SimpleDetector()

async def handler(websocket, path):
    print(f"🔗 Client connected: {path}")
    window = []
    window_size = 50 
    
    try:
        async for message in websocket:
            data = json.loads(message)
            
            if isinstance(data, list):
                window.extend(data)
            else:
                window.append(data)
            
            if len(window) > window_size:
                window = window[-window_size:]
            
            try:
                proba, label, debug = detector.predict_stream(window)
                
                response = {
                    "status": label,
                    "confidence": float(proba),
                    "events_analyzed": len(window),
                    "debug": debug
                }
                
                await websocket.send(json.dumps(response))
                
                # Terminal Visuals
                color = "\033[91m" if proba > 0.5 else "\033[92m"
                reset = "\033[0m"
                print(f"{color}[{label}] Conf: {proba:.2f} | {debug}{reset}")
                
            except Exception as e:
                print(f"❌ Processing Error: {e}")
                await websocket.send(json.dumps({"status": "ERROR", "msg": str(e)}))
            
    except websockets.exceptions.ConnectionClosed:
        print("Client disconnected.")

async def simulate_client():
    await asyncio.sleep(2)
    uri = "ws://localhost:8765"
    async with websockets.connect(uri) as websocket:
        print("\n🚀 Simulating Browser Traffic...")
        
        # 1. Benign
        print("\n--- Sending BENIGN traffic (Normal browsing) ---")
        benign = [{"name": "FunctionCall", "duration": 10 + i} for i in range(15)]
        await websocket.send(json.dumps(benign))
        resp = await websocket.recv()
        print(f"Response: {resp}")
        await asyncio.sleep(1)
        
        # 2. Attack (Resource Exhaustion)
        print("\n--- Sending ATTACK traffic (Heavy Loop + GC) ---")
        attack = []
        for i in range(40):
            attack.append({"name": "FunctionCall", "duration": 200 + (i*10)})
            if i % 4 == 0:
                attack.append({"name": "GCMajor", "duration": 1500})
        
        await websocket.send(json.dumps(attack))
        resp = await websocket.recv()
        print(f"Response: {resp}")
        await asyncio.sleep(1)

        # 3. Mixed
        print("\n--- Sending MIXED traffic ---")
        mixed = benign[:10] + attack[:15]
        await websocket.send(json.dumps(mixed))
        resp = await websocket.recv()
        print(f"Response: {resp}")

async def main():
    print("="*80)
    print("D15 FIXED: REAL-TIME JS SENTINEL")
    print("="*80)
    print("Server starting on ws://localhost:8765\n")
    
    server = await websockets.serve(handler, "localhost", 8765)
    sim_task = asyncio.create_task(simulate_client())
    
    await server.wait_closed()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 Stopped.")
