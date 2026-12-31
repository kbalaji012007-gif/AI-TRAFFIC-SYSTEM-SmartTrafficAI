"""Launch the Stage 6 three-device demonstration server on 0.0.0.0:8080.

Leaves any existing service on 127.0.0.1:8000 untouched.
"""

from __future__ import annotations

import argparse
import socket
import uvicorn


def detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.92.101.1", 80))
            return s.getsockname()[0]
    except OSError:
        return "10.92.101.198"


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6 Three-Device Demo Server")
    parser.add_argument("--port", type=int, default=8085, help="Port to bind on 0.0.0.0 (default: 8085; 8080 is used by Oracle TNSLSNR on this machine)")
    args = parser.parse_args()

    lan_ip = detect_lan_ip()
    port = args.port
    print("=" * 68)
    print("SmartTrafficAI — Stage 6 Three-Device Demonstration Server")
    print("=" * 68)
    print(f"Device 1 (Main Server Hub)      : http://127.0.0.1:{port}/")
    print(f"Device 2 (Laptop Monitor)       : http://{lan_ip}:{port}/monitor")
    print(f"Device 3 (Smartphone Emergency) : http://{lan_ip}:{port}/mobile")
    print(f"API Status Endpoint             : http://{lan_ip}:{port}/api/status")
    print("-" * 68)
    print("Note: If Device 2 / 3 cannot connect on Wi-Fi, run in Admin PowerShell:")
    print(
        f'  New-NetFirewallRule -DisplayName "SmartTrafficAI Dashboard (LAN)" '
        f'-Direction Inbound -Protocol TCP -LocalPort {port} -RemoteAddress 10.92.101.0/24 -Action Allow'
    )
    print("=" * 68)
    uvicorn.run("dashboard.main:app", host="0.0.0.0", port=port, reload=False)


if __name__ == "__main__":
    main()
