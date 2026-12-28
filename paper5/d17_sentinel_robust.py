#!/usr/bin/env python3
"""
D17: Robust Sentinel Framework with Fixed Logic & Context Reset.
Fixes:
1. False Positives in CWE-94 (distinguishing normal calls from eval).
2. State Leakage (Window management & Session Reset).
"""
import asyncio
import json
import websockets
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Dict, Any
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────
# 1. PLUGIN INTERFACE
# ──────────────────────────────────────────────────────────────
class CWEPlugin(ABC):
    def __init__(self, cwe_id: str, name: str):
        self.cwe_id = cwe_id
        self.name = name
        self.active = True

    @abstractmethod
    def analyze(self, window: List[Dict[str, Any]]) -> Dict[str, Any]:
        pass

# ──────────────────────────────────────────────────────────────
# 2. IMPROVED PLUGINS
# ──────────────────────────────────────────────────────────────

class ResourceExhaustionPlugin(CWEPlugin):
    """CWE-400: Fixed to use relative ratios, less sensitive to absolute counts."""
    def __init__(self):
        super().__init__("CWE-400", "Resource Exhaustion")

    def analyze(self, window):
        if len(window) < 5: return {'detected': False, 'confidence': 0.0, 'reason': 'Insufficient data'}
        
        durations = [e.get('duration', 0) for e in window]
        gc_count = sum(1 for e in window if 'GC' in e.get('name', ''))
        
        avg_dur = np.mean(durations)
        gc_ratio = gc_count / len(window)
        
        # Logic: Only trigger if BOTH duration is high AND GC pressure exists
        # This reduces false positives from just "long running benign tasks"
        score = 0.0
        if avg_dur > 150: score += 0.5  # Higher threshold
        if gc_ratio > 0.15: score += 0.5 # Higher threshold
        
        return {
            'detected': score >= 1.0, # Must have both factors
            'confidence': score,
            'reason': f"AvgDur={avg_dur:.1f}ms, GC_Ratio={gc_ratio:.2f}"
        }

class CodeInjectionPlugin(CWEPlugin):
    """CWE-94: FIXED logic. Ignores generic 'FunctionCall', looks for dynamic exec."""
    def __init__(self):
        super().__init__("CWE-94", "Code Injection")
        # Specific keywords that indicate dynamic code execution, NOT normal calls
        self.suspicious_keywords = ['eval', 'newfunction', 'settimeout_string', 'setinterval_string', 'compilescript']

    def analyze(self, window):
        if not window: return {'detected': False, 'confidence': 0.0, 'reason': 'No data'}
        
        suspicious_count = 0
        for e in window:
            name = e.get('name', '').lower()
            # Check for specific dangerous patterns
            if any(k in name for k in self.suspicious_keywords):
                suspicious_count += 1
            # Also check if 'FunctionCall' has a specific 'source' indicating eval
            if name == 'functioncall' and e.get('source_type') == 'dynamic':
                suspicious_count += 1

        ratio = suspicious_count / len(window)
        
        # Trigger only if significant portion is suspicious
        detected = suspicious_count >= 3 or ratio > 0.2
        
        return {
            'detected': detected,
            'confidence': min(ratio * 3, 1.0) if detected else 0.0,
            'reason': f"Suspicious dynamic exec: {suspicious_count} events (Ignored generic FunctionCalls)"
        }

class XSSPlugin(CWEPlugin):
    """CWE-79: Looks for rapid DOM mutations."""
    def __init__(self):
        super().__init__("CWE-79", "XSS")
        self.dom_keywords = ['createelement', 'innerhtml', 'insertadjacent', 'setattribute']

    def analyze(self, window):
        if len(window) < 5: return {'detected': False, 'confidence': 0.0, 'reason': 'No data'}
        
        dom_count = sum(1 for e in window if any(k in e.get('name', '').lower() for k in self.dom_keywords))
        ratio = dom_count / len(window)
        
        detected = ratio > 0.4 or dom_count > 20
        
        return {
            'detected': detected,
            'confidence': min(ratio * 2, 1.0) if detected else 0.0,
            'reason': f"DOM mutations: {dom_count} ({ratio:.1%} of window)"
        }

# ──────────────────────────────────────────────────────────────
# 3. CORE ENGINE WITH SESSION MANAGEMENT
# ──────────────────────────────────────────────────────────────
class SentinelCore:
    def __init__(self):
        self.plugins = [ResourceExhaustionPlugin(), CodeInjectionPlugin(), XSSPlugin()]
        self.window_size = 50
        self.event_window = []
        self.session_id = 0
        print(f"✅ Robust Sentinel Initialized ({len(self.plugins)} plugins).")

    def reset_session(self):
        """Clears the window to prevent state leakage between tests."""
        self.session_id += 1
        self.event_window = []
        print(f"   🔄 Session Reset #{self.session_id} (Window Cleared)")

    def process_events(self, new_events: List[Dict], reset: bool = False):
        if reset:
            self.reset_session()
            
        self.event_window.extend(new_events)
        if len(self.event_window) > self.window_size:
            self.event_window = self.event_window[-self.window_size:]
        
        results = []
        for plugin in self.plugins:
            if plugin.active:
                res = plugin.analyze(self.event_window)
                res['cwe_id'] = plugin.cwe_id
                res['name'] = plugin.name
                results.append(res)
        return results

core = SentinelCore()

async def handler(websocket, path):
    print(f"🔗 Client connected")
    try:
        async for message in websocket:
            data = json.loads(message)
            
            # Check for reset command
            reset = False
            events = []
            
            if isinstance(data, dict) and data.get('command') == 'reset':
                reset = True
            elif isinstance(data, list):
                events = data
            elif isinstance(data, dict) and 'events' in data:
                events = data['events']
                if data.get('reset'): reset = True
            
            detections = core.process_events(events, reset=reset)
            active_threats = [d for d in detections if d['detected']]
            
            response = {
                "session": core.session_id,
                "window_size": len(core.event_window),
                "status": "ALERT 🚨" if active_threats else "SAFE ✅",
                "threats": active_threats
            }
            await websocket.send(json.dumps(response))
            
            if active_threats:
                print(f"\n⚠️  ALERT (Session {core.session_id}):")
                for t in active_threats:
                    print(f"   [{t['cwe_id']}] {t['name']} (Conf: {t['confidence']:.2f})")
                    print(f"      -> {t['reason']}")
            else:
                print(f"✅ Session {core.session_id}: Safe ({len(core.event_window)} events)")

    except Exception as e:
        print(f"Error: {e}")

async def simulate_client():
    await asyncio.sleep(1)
    uri = "ws://localhost:8767"
    async with websockets.connect(uri) as websocket:
        print("\n🚀 Starting ROBUST Simulation...\n")
        
        # TEST 1: Benign Traffic (Should be SAFE)
        print("--- Test 1: Normal Browsing (Generic FunctionCalls) ---")
        # Send reset first
        await websocket.send(json.dumps({"command": "reset"}))
        await asyncio.sleep(0.2)
        
        benign = [{"name": "FunctionCall", "duration": 10, "source_type": "static"} for _ in range(15)]
        benign.append({"name": "GCMajor", "duration": 50}) # Some GC is normal
        await websocket.send(json.dumps(benign))
        resp = json.loads(await websocket.recv())
        print(f"Result: {resp['status']} | Reason: No threats expected.")
        assert resp['status'] == "SAFE ✅", "FALSE POSITIVE DETECTED!"
        await asyncio.sleep(1)
        
        # TEST 2: Real Attack (CWE-94)
        print("\n--- Test 2: Code Injection (Real Eval) ---")
        await websocket.send(json.dumps({"command": "reset"}))
        await asyncio.sleep(0.2)
        
        attack_94 = []
        for _ in range(10):
            # Simulate specific dangerous events
            attack_94.append({"name": "EvaluateScript", "duration": 50}) 
            attack_94.append({"name": "FunctionCall", "duration": 20, "source_type": "dynamic"}) # Dynamic call
        await websocket.send(json.dumps(attack_94))
        resp = json.loads(await websocket.recv())
        print(f"Result: {resp['status']}")
        if resp['threats']:
            print(f"   Detected: {resp['threats'][0]['name']}")
        assert resp['status'] == "ALERT 🚨", "FALSE NEGATIVE DETECTED!"
        await asyncio.sleep(1)

        # TEST 3: Real Attack (CWE-400) - Isolated Session
        print("\n--- Test 3: Resource Exhaustion (Isolated) ---")
        await websocket.send(json.dumps({"command": "reset"})) # CRITICAL: Reset window
        await asyncio.sleep(0.2)
        
        attack_400 = []
        for i in range(40):
            attack_400.append({"name": "FunctionCall", "duration": 400}) # High duration
            if i % 4 == 0: attack_400.append({"name": "GCMajor", "duration": 2000}) # High GC
        await websocket.send(json.dumps(attack_400))
        resp = json.loads(await websocket.recv())
        print(f"Result: {resp['status']}")
        if resp['threats']:
             print(f"   Detected: {resp['threats'][0]['name']}")
        assert resp['status'] == "ALERT 🚨", "FALSE NEGATIVE DETECTED!"
        
        print("\n✅ ALL TESTS PASSED. System is Robust.")

async def main():
    print("="*80)
    print("D17: ROBUST SENTINEL (Fixed FP & State Leakage)")
    print("="*80)
    server = await websockets.serve(handler, "localhost", 8767)
    sim_task = asyncio.create_task(simulate_client())
    await server.wait_closed()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 Stopped.")
