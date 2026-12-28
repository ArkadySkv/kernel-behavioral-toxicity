#!/usr/bin/env python3
"""
Paper 5 D4: Firefox Profiler via Marionette Protocol
Используем Marionette для программного старта/стопа profiler во время исполнения.
"""
import json
import pathlib
import subprocess
import tempfile
import shutil
import os
import time
import socket
import signal

OUTPUT_DIR = pathlib.Path("data/firefox_marionette_traces")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

class MarionetteClient:
    """Простой клиент для Firefox Marionette Protocol"""
    
    def __init__(self, host='127.0.0.1', port=2828):
        self.host = host
        self.port = port
        self.sock = None
        self.session_id = None
    
    def connect(self, timeout=10):
        """Подключение к Marionette server"""
        start = time.time()
        while time.time() - start < timeout:
            try:
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.connect((self.host, self.port))
                # Читаем приветствие
                self._read_response()
                return True
            except (ConnectionRefusedError, socket.error):
                self.sock = None
                time.sleep(0.5)
        return False
    
    def _read_response(self):
        """Чтение ответа от Marionette"""
        # Формат: <length>:<json>
        length_str = b''
        while True:
            byte = self.sock.recv(1)
            if byte == b':':
                break
            length_str += byte
        
        length = int(length_str.decode())
        data = b''
        while len(data) < length:
            data += self.sock.recv(length - len(data))
        
        return json.loads(data.decode())
    
    def _send_command(self, cmd_id, name, params=None):
        """Отправка команды"""
        msg = [cmd_id, name, params or {}]
        data = json.dumps(msg).encode()
        self.sock.send(f"{len(data)}:".encode() + data)
        return self._read_response()
    
    def new_session(self):
        """Создание новой сессии"""
        response = self._send_command(1, "newSession", {})
        if response and 'value' in response:
            self.session_id = response['value'].get('sessionId')
        return self.session_id
    
    def navigate(self, url):
        """Навигация на URL"""
        return self._send_command(2, "get", {"url": url})
    
    def execute_script(self, script):
        """Выполнение JavaScript"""
        return self._send_command(3, "executeScript", {"script": script})
    
    def close(self):
        """Закрытие сессии"""
        if self.session_id:
            self._send_command(4, "deleteSession", {})
        if self.sock:
            self.sock.close()


def collect_firefox_trace_marionette(url: str, payload: str = None, duration_s: int = 15, output_name: str = "trace"):
    """
    Сбор Firefox Profiler trace через Marionette protocol.
    """
    output_path = OUTPUT_DIR / f"{output_name}.json"
    profile_dir = tempfile.mkdtemp(prefix="firefox_profile_")
    
    # Отключаем e10s для single-process mode
    user_js = pathlib.Path(profile_dir) / "user.js"
    user_js.write_text("""
user_pref("browser.tabs.remote.autostart", false);
user_pref("browser.tabs.remote.autostart.2", false);
user_pref("fission.autostart", false);
user_pref("dom.ipc.processCount", 1);
user_pref("marionette.port", 2828);
user_pref("marionette.enabled", true);
""")
    
    env = os.environ.copy()
    env.update({
        'MOZ_PROFILER_STARTUP': '1',
        'MOZ_PROFILER_STARTUP_FEATURES': 'js,stackwalk,cpu,markers,jstracing',
        'MOZ_PROFILER_STARTUP_ENTRIES': '50000000',
        'MOZ_PROFILER_SHUTDOWN': str(output_path.resolve()),
    })
    
    # Запускаем Firefox с Marionette
    proc = subprocess.Popen(
        ['firefox', '--headless', '--marionette', '--new-instance', 
         '--profile', profile_dir, url],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    
    print(f"  Firefox PID: {proc.pid}, waiting for Marionette...")
    
    # Подключаемся к Marionette
    client = MarionetteClient()
    if not client.connect(timeout=15):
        print(f"  ✗ Failed to connect to Marionette")
        proc.kill()
        shutil.rmtree(profile_dir, ignore_errors=True)
        return None
    
    print(f"  ✓ Connected to Marionette")
    
    try:
        # Создаем сессию
        session_id = client.new_session()
        print(f"  ✓ Session: {session_id}")
        
        # Навигация (если еще не загружена)
        if url != "about:blank":
            client.navigate(url)
            print(f"  ✓ Navigated to {url}")
        
        # Ждем загрузки
        time.sleep(3)
        
        # Выполняем payload
        if payload:
            client.execute_script(payload)
            print(f"  ✓ Executed payload")
        
        # Ждем исполнения
        print(f"  Waiting {duration_s}s for execution...")
        time.sleep(duration_s)
        
    finally:
        client.close()
        # Graceful shutdown через SIGTERM
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        
        shutil.rmtree(profile_dir, ignore_errors=True)
    
    # Проверяем результат
    if output_path.exists() and output_path.stat().st_size > 1000:
        print(f"  ✓ Saved: {output_path} ({output_path.stat().st_size} bytes)")
        
        # Парсим и показываем статистику
        profile = json.loads(output_path.read_text())
        for thread in profile.get('threads', [])[:1]:
            markers = thread.get('markers', {})
            if isinstance(markers, dict):
                data = markers.get('data', [])
                print(f"  Thread '{thread.get('name')}': {len(data)} markers")
                if data:
                    from collections import Counter
                    names = [m.get('name') if isinstance(m, dict) else None for m in data[:50]]
                    print(f"    Sample: {Counter(filter(None, names)).most_common(5)}")
        
        return output_path
    else:
        print(f"  ✗ Failed: output too small or missing")
        return None


def main():
    print("=" * 80)
    print("Paper 5 D4: Firefox Profiler via Marionette")
    print("=" * 80)
    print()
    
    # Test 1: Benign trace
    print("[1/2] Collecting benign trace with Marionette...")
    benign = collect_firefox_trace_marionette(
        "https://www.wikipedia.org",
        duration_s=10,
        output_name="sm_benign_marionette"
    )
    
    print()
    
    # Test 2: Adversarial trace
    print("[2/2] Collecting adversarial trace with Marionette...")
    adv_payload = """
    for (let i = 0; i < 100; i++) {
        eval("eval('1+1')");
    }
    console.log("Eval chain done");
    """
    adv = collect_firefox_trace_marionette(
        "https://www.wikipedia.org",
        payload=adv_payload,
        duration_s=10,
        output_name="sm_adv_marionette"
    )
    
    print()
    print("=" * 80)
    if benign and adv:
        print("SUCCESS: Both traces collected")
        print(f"  Benign: {benign}")
        print(f"  Adversarial: {adv}")
    else:
        print("FAILED: One or both traces failed")
    print("=" * 80)


if __name__ == "__main__":
    main()
