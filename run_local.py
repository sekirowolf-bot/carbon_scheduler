"""
Local launcher for the Carbon-Aware ML Scheduler.
Starts all services as subprocesses with correct local environment variables.
No Docker required.

Usage:
    python run_local.py
"""

import subprocess
import sys
import os
import signal
import time
import socket
import atexit

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIGS_DIR = os.path.join(PROJECT_ROOT, "configs")

# Colors for terminal output
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    END = '\033[0m'

def log(msg, color=Colors.CYAN):
    print(f"{color}[launcher]{Colors.END} {msg}")

def check_redis():
    """Check if Redis is running locally on port 6379."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(2)
        result = s.connect_ex(('localhost', 6379))
        s.close()
        return result == 0
    except Exception:
        return False

def start_redis():
    """Try to start Redis server locally."""
    # Check common Windows Redis locations
    redis_paths = [
        os.path.join(PROJECT_ROOT, "redis-local", "redis-server.exe"),
        r"C:\Program Files\Redis\redis-server.exe",
        r"C:\Redis\redis-server.exe",
        os.path.expanduser(r"~\scoop\shims\redis-server.exe"),
    ]

    redis_cmd = None
    for p in redis_paths:
        if os.path.exists(p):
            redis_cmd = p
            break

    if redis_cmd is None:
        # Try PATH
        try:
            subprocess.run(["redis-server", "--version"], capture_output=True, check=True)
            redis_cmd = "redis-server"
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass

    if redis_cmd:
        log(f"Starting Redis from: {redis_cmd}", Colors.GREEN)
        proc = subprocess.Popen(
            [redis_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == 'win32' else 0
        )
        time.sleep(2)
        if check_redis():
            log("Redis started successfully!", Colors.GREEN)
            return proc
        else:
            log("Redis failed to start.", Colors.RED)
            proc.kill()
            return None
    else:
        log("redis-server not found on PATH or standard locations.", Colors.YELLOW)
        return None


# Shared env variables for all services
BASE_ENV = {
    **os.environ,
    "REDIS_HOST": "localhost",
    "CONFIG_PATH": os.path.join(CONFIGS_DIR, "nodes.yaml"),
    "CARBON_CONFIG_PATH": os.path.join(CONFIGS_DIR, "carbon_regions.yaml"),
    "PYTHONPATH": os.path.join(PROJECT_ROOT, "services") + os.pathsep + PROJECT_ROOT,
}

# Service definitions: (name, command, cwd, port, extra_env)
SERVICES = [
    {
        "name": "edge-south-india",
        "cmd": [sys.executable, "-m", "uvicorn", "node_agent:app", "--host", "0.0.0.0", "--port", "8001"],
        "cwd": os.path.join(PROJECT_ROOT, "edge-nodes"),
        "port": 8001,
        "env": {
            "NODE_ID": "edge-south-india",
            "REGION": "IN-SO",
            "CARBON_ZONE": "IN-SO",
            "NODE_PORT": "8001",
            "GPU_COUNT": "2",
            "CPU_CORES": "8",
            "MEMORY_GB": "32",
        },
    },
    {
        "name": "edge-denmark",
        "cmd": [sys.executable, "-m", "uvicorn", "node_agent:app", "--host", "0.0.0.0", "--port", "8002"],
        "cwd": os.path.join(PROJECT_ROOT, "edge-nodes"),
        "port": 8002,
        "env": {
            "NODE_ID": "edge-denmark",
            "REGION": "DK-DK1",
            "CARBON_ZONE": "DK-DK1",
            "NODE_PORT": "8002",
            "GPU_COUNT": "4",
            "CPU_CORES": "16",
            "MEMORY_GB": "64",
        },
    },
    {
        "name": "edge-iceland",
        "cmd": [sys.executable, "-m", "uvicorn", "node_agent:app", "--host", "0.0.0.0", "--port", "8003"],
        "cwd": os.path.join(PROJECT_ROOT, "edge-nodes"),
        "port": 8003,
        "env": {
            "NODE_ID": "edge-iceland",
            "REGION": "IS",
            "CARBON_ZONE": "IS",
            "NODE_PORT": "8003",
            "GPU_COUNT": "2",
            "CPU_CORES": "8",
            "MEMORY_GB": "32",
        },
    },
    {
        "name": "edge-germany",
        "cmd": [sys.executable, "-m", "uvicorn", "node_agent:app", "--host", "0.0.0.0", "--port", "8004"],
        "cwd": os.path.join(PROJECT_ROOT, "edge-nodes"),
        "port": 8004,
        "env": {
            "NODE_ID": "edge-germany",
            "REGION": "DE",
            "CARBON_ZONE": "DE",
            "NODE_PORT": "8004",
            "GPU_COUNT": "4",
            "CPU_CORES": "16",
            "MEMORY_GB": "64",
        },
    },
    {
        "name": "carbon-forecaster",
        "cmd": [sys.executable, "-m", "uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "8005"],
        "cwd": os.path.join(PROJECT_ROOT, "services", "carbon-forecaster"),
        "port": 8005,
        "env": {},
    },
    {
        "name": "scheduler",
        "cmd": [sys.executable, "-m", "scheduler.main"],
        "cwd": os.path.join(PROJECT_ROOT, "services"),
        "port": None,  # Not an HTTP service
        "env": {
            "REDIS_URL": "redis://localhost:6379/0",
        },
    },
    {
        "name": "node-monitor",
        "cmd": [sys.executable, "main.py"],
        "cwd": os.path.join(PROJECT_ROOT, "services", "node-monitor"),
        "port": 9090,
        "env": {},
    },
    {
        "name": "job-api",
        "cmd": [sys.executable, "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"],
        "cwd": os.path.join(PROJECT_ROOT, "services", "job-api"),
        "port": 8000,
        "env": {},
    },
]


def main():
    log(f"{Colors.BOLD}╔══════════════════════════════════════════════╗{Colors.END}")
    log(f"{Colors.BOLD}║  Carbon-Aware ML Scheduler — Local Launcher  ║{Colors.END}")
    log(f"{Colors.BOLD}╚══════════════════════════════════════════════╝{Colors.END}")
    log("")

    # Step 1: Check/start Redis
    redis_proc = None
    if check_redis():
        log("Redis is already running on localhost:6379 ✓", Colors.GREEN)
    else:
        log("Redis is not running. Attempting to start...", Colors.YELLOW)
        redis_proc = start_redis()
        if not redis_proc and not check_redis():
            log("═══════════════════════════════════════════════════════════", Colors.RED)
            log("FATAL: Redis is not available. Please install & start Redis.", Colors.RED)
            log("  Install: winget install Redis.Redis", Colors.RED)
            log("  Start:   redis-server", Colors.RED)
            log("═══════════════════════════════════════════════════════════", Colors.RED)
            sys.exit(1)

    # Step 2: Start all services
    processes = {}

    def cleanup():
        log("\nShutting down all services...", Colors.YELLOW)
        for name, proc in processes.items():
            try:
                proc.terminate()
                log(f"  Stopped {name}", Colors.YELLOW)
            except Exception:
                pass
        if redis_proc:
            try:
                redis_proc.terminate()
                log("  Stopped Redis", Colors.YELLOW)
            except Exception:
                pass

    atexit.register(cleanup)

    for svc in SERVICES:
        name = svc["name"]
        env = {**BASE_ENV, **svc["env"]}
        cmd = svc["cmd"]
        cwd = svc["cwd"]

        port_info = f" (port {svc['port']})" if svc['port'] else ""
        log(f"Starting {Colors.BOLD}{name}{Colors.END}{port_info}...")

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == 'win32' else 0,
            )
            processes[name] = proc
            time.sleep(1)  # Brief pause between launches

            if proc.poll() is not None:
                log(f"  {name} exited immediately with code {proc.returncode}", Colors.RED)
                # Read any error output
                out = proc.stdout.read().decode(errors='replace') if proc.stdout else ""
                if out:
                    for line in out.strip().split('\n')[-5:]:
                        log(f"    {line}", Colors.RED)
            else:
                log(f"  {name} started (PID {proc.pid}) ✓", Colors.GREEN)
        except Exception as e:
            log(f"  Failed to start {name}: {e}", Colors.RED)

    # Step 3: Print summary
    log("")
    log(f"{Colors.BOLD}═══════════════════════════════════════════════{Colors.END}")
    log(f"{Colors.BOLD}  All services launched! Endpoints:{Colors.END}")
    log(f"{Colors.BOLD}═══════════════════════════════════════════════{Colors.END}")
    log(f"  Job API:           {Colors.GREEN}http://localhost:8000{Colors.END}")
    log(f"  API Health:        {Colors.GREEN}http://localhost:8000/api/health{Colors.END}")
    log(f"  API Docs:          {Colors.GREEN}http://localhost:8000/docs{Colors.END}")
    log(f"  Carbon Forecaster: {Colors.GREEN}http://localhost:8005{Colors.END}")
    log(f"  Edge South India:  {Colors.GREEN}http://localhost:8001/status{Colors.END}")
    log(f"  Edge Denmark:      {Colors.GREEN}http://localhost:8002/status{Colors.END}")
    log(f"  Edge Iceland:      {Colors.GREEN}http://localhost:8003/status{Colors.END}")
    log(f"  Edge Germany:      {Colors.GREEN}http://localhost:8004/status{Colors.END}")
    log("")
    log(f"  Press {Colors.BOLD}Ctrl+C{Colors.END} to stop all services.")
    log("")

    # Step 4: Stream combined output
    try:
        while True:
            all_dead = True
            for name, proc in processes.items():
                if proc.poll() is None:
                    all_dead = False
                    # Read available output without blocking
                    if proc.stdout:
                        import select
                        # On Windows, use a non-blocking read approach
                        try:
                            line = proc.stdout.readline()
                            if line:
                                decoded = line.decode(errors='replace').rstrip()
                                if decoded:
                                    print(f"[{name}] {decoded}")
                        except Exception:
                            pass
                else:
                    pass

            if all_dead:
                log("All services have exited.", Colors.RED)
                break

            time.sleep(0.1)

    except KeyboardInterrupt:
        log("\nInterrupted by user.", Colors.YELLOW)
        cleanup()


if __name__ == "__main__":
    main()
