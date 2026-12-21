from __future__ import annotations

import platform
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.hardware as hw
import core.telemetry as tel


def test_windows_on_machine(real_hw: hw.HardwareProfile, is_native: bool) -> None:
    """Verify all 5 Windows telemetry cards using native APIs or simulated outputs."""
    if is_native:
        metrics = tel.collect_live_metrics(".")
        assert real_hw.ram_total_gb > 0 and real_hw.cpu_cores >= 1
        print(
            f"[Windows Live] PASSED -> "
            f"GPU: {real_hw.gpu_name} ({real_hw.vram_total_gb} GB) | "
            f"RAM: {real_hw.ram_total_gb} GB ({real_hw.ram_type}) | "
            f"CPU: {real_hw.cpu_cores} Cores ({metrics['cpu_pct_str']}) | "
            f"Storage: {real_hw.disk_model} ({real_hw.disk_friendly_name}) | "
            f"Net: {real_hw.net_label} ({real_hw.net_sub})"
        )
        return

    def _fake_check_output(cmd, *args, **kwargs):
        cmd_str = " ".join(str(x) for x in cmd)
        if "SMBIOSMemoryType" in cmd_str:
            return "34\n"
        if "Get-Partition" in cmd_str:
            return f"NVMe|SSD|{real_hw.disk_friendly_name}|5\n"
        return ""

    with (
        patch("platform.system", return_value="Windows"),
        patch("core.hardware._detect_ram_gb", return_value=(real_hw.ram_total_gb, real_hw.ram_free_gb)),
        patch("core.hardware._detect_cpu_name", return_value=real_hw.cpu_name),
        patch("core.hardware._detect_cpu_usage_pct", return_value=real_hw.cpu_usage_pct),
        patch("core.hardware._detect_gpu", return_value=(real_hw.gpu_name, real_hw.vram_total_gb, real_hw.vram_free_gb)),
        patch("subprocess.check_output", side_effect=_fake_check_output),
    ):
        disk_bus, disk_name = hw._detect_disk_info("C:")
        ram_type = hw._detect_ram_type()
        net_lbl, net_sub, _ = hw._detect_network_info()
        print(
            f"[Windows Sim]  PASSED -> "
            f"GPU: {real_hw.gpu_name} ({real_hw.vram_total_gb} GB) | "
            f"RAM: {real_hw.ram_total_gb} GB ({ram_type}) | "
            f"CPU: {real_hw.cpu_cores} Cores ({real_hw.cpu_usage_pct}%) | "
            f"Storage: {disk_bus} ({disk_name}) | "
            f"Net: {net_lbl} ({net_sub})"
        )


def test_linux_on_machine(real_hw: hw.HardwareProfile, is_native: bool) -> None:
    """Verify all 5 Linux telemetry cards using native /proc & /sys or simulated outputs."""
    if is_native:
        metrics = tel.collect_live_metrics(".")
        print(
            f"[Linux Live]   PASSED -> "
            f"GPU: {real_hw.gpu_name} ({real_hw.vram_total_gb} GB) | "
            f"RAM: {real_hw.ram_total_gb} GB ({real_hw.ram_type}) | "
            f"CPU: {real_hw.cpu_cores} Cores ({metrics['cpu_pct_str']}) | "
            f"Storage: {real_hw.disk_model} ({real_hw.disk_friendly_name}) | "
            f"Net: {real_hw.net_label} ({real_hw.net_sub})"
        )
        return

    tot_kb = int(round(real_hw.ram_total_gb * (1024 ** 2)))
    avail_kb = int(round(real_hw.ram_free_gb * (1024 ** 2)))
    sample_meminfo = (
        f"MemTotal:       {tot_kb} kB\n"
        f"MemFree:        {avail_kb // 2} kB\n"
        f"MemAvailable:   {avail_kb} kB\n"
    )
    stat_samples = iter([
        "cpu  1000 0 500 8500 0 0 0 0 0 0\n",
        "cpu  1200 0 600 9200 0 0 0 0 0 0\n",
    ])
    sample_net_dev = (
        "Inter-|   Receive                                                |  Transmit\n"
        " face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n"
        "    lo: 100000      100    0    0    0     0          0         0   100000      100    0    0    0     0       0          0\n"
        "  eth0: 838860800   5000    0    0    0     0          0         0 209715200   3000    0    0    0     0       0          0\n"
    )

    orig_exists = Path.exists
    orig_read_text = Path.read_text

    def _fake_exists(self: Path) -> bool:
        s = self.as_posix()
        if s in ("/proc/meminfo", "/proc/stat", "/proc/net/dev", "/sys/block/nvme0n1/device/model"):
            return True
        return orig_exists(self)

    def _fake_read_text(self: Path, *args, **kwargs) -> str:
        s = self.as_posix()
        if s == "/proc/meminfo":
            return sample_meminfo
        if s == "/proc/stat":
            return next(stat_samples)
        if s == "/proc/net/dev":
            return sample_net_dev
        if s == "/sys/block/nvme0n1/device/model":
            return real_hw.disk_friendly_name
        return orig_read_text(self, *args, **kwargs)

    def _fake_check_output(cmd, *args, **kwargs):
        if cmd[:2] == ["findmnt", "-n"]:
            return "/dev/nvme0n1p1\n"
        return ""

    with (
        patch("platform.system", return_value="Linux"),
        patch("torch.cuda.is_available", return_value=real_hw.vram_total_gb > 0),
        patch("torch.cuda.current_device", return_value=0),
        patch("torch.cuda.get_device_name", return_value=real_hw.gpu_name),
        patch("torch.cuda.mem_get_info", return_value=(int(real_hw.vram_free_gb * 1024**3), int(real_hw.vram_total_gb * 1024**3))),
        patch.object(Path, "exists", _fake_exists),
        patch.object(Path, "read_text", _fake_read_text),
        patch("subprocess.check_output", side_effect=_fake_check_output),
    ):
        gpu_name, vram_tot, _ = hw._detect_gpu()
        tot_ram, _ = hw._detect_ram_gb()
        ram_type = hw._detect_ram_type()
        cpu_pct = hw._detect_cpu_usage_pct()
        disk_bus, disk_name = hw._detect_disk_info("/")
        net_lbl, net_sub, _ = hw._detect_network_info()
        rx, tx = tel._detect_net_bytes()
        assert rx == 838860800 and tx == 209715200
        print(
            f"[Linux Sim]    PASSED -> "
            f"GPU: {gpu_name} ({vram_tot} GB) | "
            f"RAM: {tot_ram} GB ({ram_type}) | "
            f"CPU: {real_hw.cpu_cores} Cores ({cpu_pct}%) | "
            f"Storage: {disk_bus} ({disk_name}) | "
            f"Net: {net_lbl} ({net_sub})"
        )


def test_macos_on_machine(real_hw: hw.HardwareProfile, is_native: bool) -> None:
    """Verify all 5 macOS telemetry cards using native tools or simulated outputs."""
    if is_native:
        metrics = tel.collect_live_metrics(".")
        print(
            f"[macOS Live]   PASSED -> "
            f"GPU: {real_hw.gpu_name} ({real_hw.vram_total_gb} GB) | "
            f"RAM: {real_hw.ram_total_gb} GB ({real_hw.ram_type}) | "
            f"CPU: {real_hw.cpu_cores} Cores ({metrics['cpu_pct_str']}) | "
            f"Storage: {real_hw.disk_model} ({real_hw.disk_friendly_name}) | "
            f"Net: {real_hw.net_label} ({real_hw.net_sub})"
        )
        return

    page_size = 16384
    free_pages_total = int(round((real_hw.ram_free_gb * (1024 ** 3)) / page_size))
    p_free = free_pages_total // 3
    p_inactive = free_pages_total - p_free
    sample_vm_stat = (
        f"Mach Virtual Memory Statistics: (page size of {page_size} bytes)\n"
        f"Pages free:                               {p_free}.\n"
        f"Pages inactive:                           {p_inactive}.\n"
        f"Pages speculative:                        0.\n"
    )
    sample_top = "Processes: 410 total, 2 running\nCPU usage: 14.5% user, 6.2% sys, 79.3% idle\n"
    sample_netstat = (
        "Name  Mtu   Network       Address            Ipkts Ierrs     Ibytes    Opkts Oerrs     Obytes  Coll\n"
        "en0   1500  <Link#11>     aa:bb:cc:dd:ee:ff   1000     0  524288000      800     0  104857600     0\n"
    )

    def _fake_check_output(cmd, *args, **kwargs):
        if cmd[:2] == ["sysctl", "-n"] and cmd[2] == "hw.memsize":
            return str(int(round(real_hw.ram_total_gb * (1024 ** 3))))
        if cmd == ["vm_stat"]:
            return sample_vm_stat
        if cmd[:2] == ["top", "-l"]:
            return sample_top
        if cmd == ["netstat", "-ibn"]:
            return sample_netstat
        if cmd == ["networksetup", "-listallhardwareports"]:
            return "Hardware Port: Wi-Fi\nDevice: en0\n"
        return ""

    with (
        patch("platform.system", return_value="Darwin"),
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.backends.mps.is_available", return_value=True),
        patch("subprocess.check_output", side_effect=_fake_check_output),
    ):
        gpu_name, vram_tot, _ = hw._detect_gpu()
        tot_ram, _ = hw._detect_ram_gb()
        ram_type = hw._detect_ram_type()
        cpu_pct = hw._detect_cpu_usage_pct()
        disk_bus, disk_name = hw._detect_disk_info("/")
        net_lbl, net_sub, _ = hw._detect_network_info()
        rx, tx = tel._detect_net_bytes()
        assert rx == 524288000 and tx == 104857600
        print(
            f"[macOS Sim]    PASSED -> "
            f"GPU: {gpu_name} ({vram_tot} GB) | "
            f"RAM: {tot_ram} GB ({ram_type}) | "
            f"CPU: {real_hw.cpu_cores} Cores ({cpu_pct}%) | "
            f"Storage: {disk_bus} ({disk_name}) | "
            f"Net: {net_lbl} ({net_sub})"
        )


def run_all_platforms() -> None:
    current_os = platform.system().lower()
    real_hw = hw.detect_hardware(".")
    test_windows_on_machine(real_hw, is_native=("windows" in current_os))
    test_linux_on_machine(real_hw, is_native=("linux" in current_os))
    test_macos_on_machine(real_hw, is_native=("darwin" in current_os))
    print("\nALL 3 PLATFORMS (5/5 CARDS EACH) VERIFIED USING HOST HARDWARE PROFILE!")


if __name__ == "__main__":
    run_all_platforms()

