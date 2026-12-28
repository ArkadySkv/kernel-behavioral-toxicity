#!/usr/bin/env python3
"""
D16: Sentinel Framework with Pluggable CWE Detectors.
Architecture: Core Engine + Plugin System.
Ready for future Puppeteer/Marionette integration.
"""
import asyncio
import json
import websockets
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────
# 1. PLUGIN INTERFACE
# ──────────────────────────────────────────────────────────────
class CWEPlugin(ABC):
    """Base class for all CWE detection plugins."""
    
    def __init__(self, cwe_id: str, name: str, description: str):
        self.cwe_id = cwe_id
        self.name = name
        self.description = description
        self.active = True

    @abstractmethod
    def analyze(self, window: List[Dict[str, Any]]) -> Dict[str, Any]:
        pass

# ──────────────────────────────────────────────────────────────
# 2. BUILT-IN PLUGINS
# ──────────────────────────────────────────────────────────────

class ResourceExhaustionPlugin(CWEPlugin):
    """Detects CWE-400: Resource Exhaustion."""
    def __init__(self):
        super().__init__("CWE-400", "Resource Exhaustion", "High CPU/Memory load.")

    def analyze(self, window):
        if not window: return {'detected': False, 'confidence': 0.0, 'reason': 'No data'}
        n_events = len(window)
        durations = [e.get('duration', 0) for e in window]
        gc_count = sum(1 for e in window if 'GC' in e.get('name', ''))
        avg_dur = np.mean(durations)
        gc_ratio = gc_count / n_events if n_events > 0 else 0
        
        score = 0.0
        if n_events > 30: score += 0.4
        if avg_dur > 100: score += 0.3
        if gc_ratio > 0.1: score += 0.3
        
        return {
            'detected': score > 0.6,
            'confidence': min(score, 1.0),
            'reason': f"Load: {n_events} ev, AvgDur={avg_dur:.1f}ms, GC={gc_count}"
        }

class CodeInjectionPlugin(CWEPlugin):
    """Detects CWE-94: Code Injection."""
    def __init__(self):
        super().__init__("CWE-94", "Code Injection", "Dynamic code evaluation.")

    def analyze(self, window):
        if not window: return {'detected': False, 'confidence': 0.0, 'reason': 'No data'}
        eval_like = sum(1 for e in window if any(k in e.get('name', '').lower() for k in ['eval', 'function', 'compile']))
        total = len(window)
        ratio = eval_like / total if total > 0 else 0
        detected = ratio > 0.2 or eval_like > 5
        return {
            'detected': detected,
            'confidence': min(ratio * 2, 1.0) if detected else 0.0,
            'reason': f"Dynamic code: {eval_like} eval/compile events."
        }

class XSSPlugin(CWEPlugin):
    """Detects CWE-79: XSS."""
    def __init__(self):
        super().__init__("CWE-79", "XSS", "Aggressive DOM manipulation.")

    def analyze(self, window):
        if not window: return {'detected': False, 'confidence': 0.0, 'reason': 'No data'}
        dom_ops = sum(1 for e in window if any(k in e.get('name', '').lower() for k in ['createelement', 'innerhtml', 'setattribute', 'insert']))
        total = len(window)
        ratio = dom_ops / total if total > 0 else 0
        detected = ratio > 0.3 or dom_ops > 15
        return {
            'detected': detected,
            'confidence': min(ratio * 1.5, 1.0) if detected else 0.0,
            'reason': f"DOM burst: {dom_ops} operations."
        }

# ──────────────────────────────────────────────────────────────
# 3. CORE ENGINE
# ──────────────────────────────────────────────────────────────
class SentinelCore:
    def __init__(self):
        self.plugins: List[CWEPlugin] = []
        self.window_size = 50
        self.event_window = []
        self.register_plugin(ResourceExhaustionPlugin())
        self.register_plugin(CodeInjectionPlugin())
        self.register_plugin(XSSPlugin())
        print(f"✅ Sentinel Core Initialized with {len(self.plugins)} plugins.")

    def register_plugin(self, plugin: CWEPlugin):
        self.plugins.append(plugin)
        print(f"   ➕ Registered: {plugin.name} ({plugin.cwe_id})")

    def process_events(self, new_events: List[Dict]):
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

# ──────────────────────────────────────────────────────────────
# 4. SERVER & SIMULATION
# ──────────────────────────────────────────────────────────────
core = SentinelCore()

async def handler(websocket, path):
    print(f"🔗 Client connected: {path}")
    try:
        async for message in websocket:
            data = json.loads(message)
            if not isinstance(data, list): data = [data]
            
            detections = core.process_events(data)
            active_threats = [d for d in detections if d['detected']]
            
            response = {
                "status": "ALERT 🚨" if active_threats else "SAFE ✅",
                "threats": active_threats
            }
            await websocket.send(json.dumps(response))
            
            if active_threats:
                print("\n" + "="*40)
                print("⚠️  THREAT DETECTED!")
                for t in active_threats:
                    print(f"   [{t['cwe_id']}] {t['name']} (Conf: {t['confidence']:.2f})")
                    print(f"      Reason: {t['reason']}")
                print("="*40 + "\n")
            else:
                print(f"✅ Safe (Window: {len(core.event_window)})")
                
    except Exception as e:
        print(f"Error: {e}")

async def simulate_client():
    await asyncio.sleep(2)
    uri = "ws://localhost:8766"
    async with websockets.connect(uri) as websocket:
        print("\n🚀 Starting Simulation...\n")
        
        # 1. Benign
        print("--- 1. Normal Browsing ---")
        benign = [{"name": "FunctionCall", "duration": 10} for _ in range(10)]
        await websocket.send(json.dumps(benign))
        print(await websocket.recv())
        await asyncio.sleep(1)
        
        # 2. CWE-400
        print("\n--- 2. Resource Exhaustion (CWE-400) ---")
        attack_400 = []
        for i in range(40):
            attack_400.append({"name": "FunctionCall", "duration": 300})
            if i % 3 == 0: attack_400.append({"name": "GCMajor", "duration": 2000})
        await websocket.send(json.dumps(attack_400))
        print(await websocket.recv())
        await asyncio.sleep(1)
        
        # 3. CWE-94 (FIXED SYNTAX)
        print("\n--- 3. Code Injection (CWE-94) ---")
        attack_94 = []
        for _ in range(10):
            attack_94.append({"name": "EvaluateScript", "duration": 50})
            attack_94.append({"name": "CompileScript", "duration": 20})
        await websocket.send(json.dumps(attack_94))
        print(await websocket.recv())
        await asyncio.sleep(1)

        # 4. CWE-79
        print("\n--- 4. XSS (CWE-79) ---")
        attack_79 = []
        for _ in range(20):
            attack_79.append({"name": "CreateElement", "duration": 5})
            attack_79.append({"name": "SetInnerHTML", "duration": 15})
        await websocket.send(json.dumps(attack_79))
        print(await websocket.recv())

async def main():
    print("="*80)
    print("D16: SENTINEL FRAMEWORK (Pluggable)")
    print("="*80)
    server = await websockets.serve(handler, "localhost", 8766)
    sim_task = asyncio.create_task(simulate_client())
    await server.wait_closed()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 Stopped.")
