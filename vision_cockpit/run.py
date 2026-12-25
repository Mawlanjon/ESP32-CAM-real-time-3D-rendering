import socket
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import uvicorn

# 确保无论从哪个工作目录启动都能正确导入 backend
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import ESP32_STREAM_URL, SERVER_HOST, SERVER_PORT


def get_lan_ipv4_addresses() -> List[Tuple[str, str]]:
    """
    获取本机局域网 IPv4 地址列表 [(adapter_name, ip), ...]。
    优先返回物理网卡（WLAN / 以太网），排在虚拟网卡之前。
    """
    results: List[Tuple[str, str]] = []

    # 1) Windows 下通过 ipconfig / PowerShell 获取带网卡名的 IP，最直观
    if sys.platform.startswith("win"):
        try:
            cmd = (
                "Get-NetIPAddress -AddressFamily IPv4 | "
                "Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } | "
                "ForEach-Object { \"$($_.InterfaceAlias)|$($_.IPAddress)\" }"
            )
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", cmd],
                text=True,
                timeout=4,
            )
            for line in out.splitlines():
                if "|" in line:
                    alias, ip = line.strip().split("|", 1)
                    if ip:
                        results.append((alias, ip))
        except Exception:
            pass

    # 2) 回退方案：UDP 探测默认出口 IP
    if not results:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                results.append(("Default", s.getsockname()[0]))
        except Exception:
            results.append(("Localhost", "127.0.0.1"))

    # 排序：真实局域网（非 VMware / WSL / Clash / Wintun / vEthernet）靠前
    virtual_keywords = ("vmware", "vmnet", "vethernet", "wsl", "meta", "clash", "mihomo", "wintun", "virtual", "loopback")

    def sort_key(item: Tuple[str, str]) -> Tuple[int, str]:
        alias_lower = item[0].lower()
        is_virtual = any(k in alias_lower for k in virtual_keywords)
        # 与 ESP32 同网段 (192.168.1.x) 优先置顶
        same_subnet = 0 if item[1].startswith("192.168.1.") else 1
        return (1 if is_virtual else 0, str(same_subnet) + item[0])

    results.sort(key=sort_key)
    return results


def print_startup_banner() -> None:
    ips = get_lan_ipv4_addresses()
    print("\n" + "=" * 68)
    print("   ESP32-S3 桌面版视觉感知与 3D 中控系统 (Vision Cockpit)")
    print("=" * 68)
    print(f"  ESP32 图传源 : {ESP32_STREAM_URL}")
    print(f"  监听地址     : http://{SERVER_HOST}:{SERVER_PORT}")
    print("-" * 68)
    print("  请使用 iPad Safari（横屏）或本机浏览器访问以下地址：")
    print(f"    • 3D 中控台    : http://127.0.0.1:{SERVER_PORT}/")
    print(f"    • L1 桌面标定  : http://127.0.0.1:{SERVER_PORT}/arm")
    for alias, ip in ips:
        tag = "★ 推荐(同网段)" if ip.startswith("192.168.1.") else ""
        print(f"    • [{alias}] http://{ip}:{SERVER_PORT}/arm  {tag}")
    print("-" * 68)
    print("  提示：若 iPad 无法访问，请确认 PC 与 iPad 在同一 Wi-Fi，")
    print("        并放行 Windows 防火墙 TCP 8000 端口。")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    print_startup_banner()
    uvicorn.run(
        "backend.app:app",
        host=SERVER_HOST,
        port=SERVER_PORT,
        log_level="info",
    )
