"""Read-only telemetry. This file also runs as ordinary Python 3 source over SSH."""

import csv
import json
import os
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor


_IV_DOCKER = ["docker", "--host", "unix:///var/run/docker.sock"]
_IV_UUID = re.compile(r"GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}$")
_IV_CONTAINER = re.compile(r"[a-f0-9]{64}$")


def _iv_output(args, timeout=9):
    env = dict(os.environ, LC_ALL="C")
    # The physical host and its local Docker engine are the authority.
    for key in ("DOCKER_CONTEXT", "DOCKER_HOST", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH",
                "DOCKER_API_VERSION", "NVML_MPS_DEVICE_ENUMERATION"):
        env.pop(key, None)
    try:
        result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=env, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError("{} 无法读取（{}）".format(args[0], type(error).__name__))
    if result.returncode:
        # Never return container configuration, credentials, or other users' paths.
        detail = result.stderr.lower()
        if args[0] == "docker":
            if b"permission denied" in detail and (b"docker.sock" in detail or b"daemon socket" in detail):
                raise RuntimeError("当前账号无权访问 Docker 套接字")
            if b"cannot connect to the docker daemon" in detail:
                raise RuntimeError("Docker 服务未连接")
        raise RuntimeError("{} 查询失败（退出码 {}）".format(args[0], result.returncode))
    return result.stdout.decode("utf-8", errors="strict")


def _iv_num(value, unit):
    match = re.fullmatch(r"(\d+)\s*" + re.escape(unit), (value or "").strip())
    return int(match.group(1)) if match else None


def _iv_gpu_rows(xml_text, indices):
    index_map = {}
    for fields in csv.reader(indices.splitlines(), skipinitialspace=True):
        if len(fields) != 2:
            raise ValueError("GPU 编号映射不完整")
        index, uuid = fields[0].strip(), fields[1].strip()
        if not index.isdigit() or not _IV_UUID.fullmatch(uuid) or uuid in index_map:
            raise ValueError("GPU 编号映射无效")
        index_map[uuid] = int(index)
    if len(set(index_map.values())) != len(index_map):
        raise ValueError("GPU 编号重复")
    root = ET.fromstring(xml_text)
    gpus = []
    for node in root.findall("gpu"):
        uuid = node.findtext("uuid", "").strip()
        if uuid not in index_map:
            raise ValueError("GPU 编号与 UUID 无法对应")
        used = _iv_num(node.findtext("fb_memory_usage/used"), "MiB")
        total = _iv_num(node.findtext("fb_memory_usage/total"), "MiB")
        util = _iv_num(node.findtext("utilization/gpu_util"), "%")
        vram_util = _iv_num(node.findtext("utilization/memory_util"), "%")
        procs = node.find("processes")
        mode = node.findtext("compute_mode", "").strip()
        minor = _iv_num(node.findtext("minor_number"), "")
        display = node.findtext("display_active", "").strip()
        known_processes = procs is not None and not (procs.text or "").strip()
        entries = list(procs) if known_processes else []
        proc_count = len(entries) if known_processes else None
        types = [p.findtext("type", "").strip().upper() for p in entries]
        compute_count = sum("C" in kind or kind == "M" for kind in types) if known_processes else None
        graphics_count = sum("G" in kind for kind in types) if known_processes else None
        xorg_only = bool(entries) and all(
            kind == "G" and os.path.basename(p.findtext("process_name", "").strip()) == "Xorg"
            for p, kind in zip(entries, types))
        display_attached = node.findtext("display_attached", node.findtext("display_mode", "")).strip()
        xorg_memory = [_iv_num(p.findtext("used_memory"), "MiB") for p in entries] if xorg_only else []
        busy, unknown = [], []
        hw_state = "clear"
        hw_reason = "未见 GPU 进程"
        if not known_processes:
            hw_state, hw_reason = "unknown", "驱动未返回进程清单"
            unknown.append("驱动未返回进程清单")
        elif proc_count:
            if xorg_only:
                hw_state, hw_reason = "display", "仅 Xorg 显示进程，未见计算进程"
            elif compute_count:
                hw_state, hw_reason = "compute", "有 {} 个计算进程".format(compute_count)
                if graphics_count:
                    hw_reason += "，有 {} 个图形进程".format(graphics_count)
            elif graphics_count == proc_count:
                hw_state, hw_reason = "graphics", "有 {} 个图形进程，未见计算进程".format(graphics_count)
            else:
                hw_state, hw_reason = "other", "有 {} 个 GPU 进程".format(proc_count)
            busy.append(hw_reason)
        if used is None or not total or util is None or vram_util is None:
            unknown.append("显存或利用率无法核实")
        if used is not None and used > 4:
            busy.append("已用显存 {} MiB".format(used))
        if (util or 0) or (vram_util or 0):
            busy.append("GPU 或显存有活动")
        if display == "Enabled":
            busy.append("显示输出已启用")
        if mode.lower().replace(" ", "_") not in ("default", "exclusive_process", "exclusive_thread"):
            unknown.append("计算模式不可用")
        if minor is None:
            unknown.append("无法核实设备号")
        # A process merely named Xorg by a user is not a known desktop baseline.
        system_xorg = {"/usr/bin/Xorg", "/usr/lib/Xorg", "/usr/lib/xorg/Xorg", "/usr/libexec/Xorg"}
        xorg_baseline = bool(xorg_memory) and all(m is not None and m <= 8 for m in xorg_memory)
        xorg_baseline = (xorg_baseline and all(p.findtext("process_name") in system_xorg for p in entries)
                         and not unknown and used is not None and used <= 32 and util == 0
                         and vram_util == 0)
        if xorg_baseline:
            busy.clear()
            hw_reason = "仅系统 Xorg，显存 {} MiB，GPU 与显存利用率均为零".format(used)
        if hw_state == "clear" and (busy or unknown):
            hw_state, hw_reason = ("activity", busy[0]) if busy else ("unknown", unknown[0])
        gpus.append(dict(index=index_map[uuid], uuid=uuid, name=node.findtext("product_name", "GPU"),
                         minor=minor, compute_mode=mode, memory_used=used, memory_total=total,
                         utilization=util, memory_utilization=vram_util, processes=proc_count,
                         hardware_state=hw_state, hardware_reason=hw_reason, hardware_idle=not (busy or unknown),
                         compute_processes=compute_count, graphics_processes=graphics_count,
                         xorg_only=xorg_only, display_active=display, display_attached=display_attached,
                         _busy=busy, _unknown=unknown, _docker_notes=[]))
    if (not gpus or len(gpus) != len(index_map) or
            len(set(row["uuid"] for row in gpus)) != len(gpus) or
            len(gpus) != _iv_num(root.findtext("attached_gpus"), "")):
        raise ValueError("GPU 列表不完整")
    return sorted(gpus, key=lambda row: row["index"])


def _iv_mark(gpus, note, unknown=False):
    # A Docker device mapping confers visibility; it is not an exclusive GPU reservation.
    key = "_unknown" if unknown else "_docker_notes"
    for card in gpus:
        if note not in card[key]:
            card[key].append(note)


def _iv_device_ids(gpus, values):
    """Map exact NVML indices, full/unambiguous short UUIDs, and NVIDIA CDI names."""
    for value in values:
        value = str(value).strip()
        if value.startswith("nvidia.com/gpu="):
            value = value.split("=", 1)[1]
        if value == "all":
            _iv_mark(gpus, "已有容器可见全部 GPU")
        elif value in ("none", "void", ""):
            continue
        else:
            matches = [g for g in gpus if str(g["index"]) == value or
                       (value.startswith("GPU-") and len(value) >= 8 and g["uuid"].startswith(value))]
            if len(matches) == 1:
                _iv_mark(matches, "已有容器可见此卡")
            else:
                _iv_mark(gpus, "容器的 GPU 编号无法对应物理卡", True)


def _iv_device_path(gpus, path):
    if path.startswith("nvidia.com/gpu="):
        _iv_device_ids(gpus, [path])
        return
    if path.startswith("/dev/"):
        path = os.path.realpath(path)
    if path in ("/", "/dev", "/dev/dri") or path.startswith("/dev/dri/"):
        _iv_mark(gpus, "已有容器映射宿主机或图形设备")
    elif path.startswith("/dev/nvidia"):
        match = re.fullmatch(r"/dev/nvidia(\d+)", path)
        if match:
            matches = [g for g in gpus if g["minor"] == int(match.group(1))]
            if len(matches) == 1:
                _iv_mark(matches, "GPU 设备已映射到容器")
            else:
                _iv_mark(gpus, "容器设备号无法对应物理卡", True)
        elif path not in ("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools",
                          "/dev/nvidia-modeset"):
            _iv_mark(gpus, "容器包含其他 NVIDIA 设备映射", True)


def _iv_apply_container(gpus, config, default_runtime):
    if config["privileged"]:
        _iv_mark(gpus, "特权容器可访问宿主机 GPU")
    requests = config["requests"] or []
    has_request = False
    for req in requests:
        driver = (req.get("Driver") or "").lower()
        capabilities = {cap.lower() for group in req.get("Capabilities") or [] for cap in group}
        ids = req.get("DeviceIDs") or []
        if driver == "cdi":
            for value in ids:
                if value.startswith("nvidia.com/"):
                    _iv_device_ids(gpus, [value])
            continue
        if driver == "nvidia" or capabilities & {"gpu", "compute", "nvidia"}:
            has_request = True
            if ids:
                _iv_device_ids(gpus, ids)
            elif req.get("Count") == -1:
                _iv_device_ids(gpus, ["all"])
            else:
                _iv_mark(gpus, "容器按数量申请 GPU，无法确认卡号", True)
        elif driver and driver not in ("runc",):
            _iv_mark(gpus, "容器使用未识别的设备驱动", True)
    runtime = config["runtime"] or default_runtime
    visible = config["visible"].partition("=")[2]
    if runtime == "nvidia":
        # With both legacy runtime and --gpus set, treat both declarations conservatively.
        if not config["visible"] and config.get("legacy_cuda") and not has_request:
            _iv_mark(gpus, "旧版 CUDA 镜像可能默认映射全部 GPU", True)
        _iv_device_ids(gpus, visible.split(","))
    elif runtime not in ("runc", "io.containerd.runc.v2", "io.containerd.runtime.v1.linux"):
        _iv_mark(gpus, "容器使用未识别的运行时", True)
    elif not has_request and visible and visible not in ("none", "void"):
        # Legacy OCI hooks may see image environment even on a differently named runtime.
        _iv_device_ids(gpus, visible.split(","))
    for device in config["devices"] or []:
        _iv_device_path(gpus, device["PathOnHost"])
    for mount in config["mounts"] or []:
        if mount.get("Type") == "bind":
            _iv_device_path(gpus, mount["Source"])
            if mount["Source"] == "/dev/null" and mount.get("Destination", "").startswith(
                    "/var/run/nvidia-container-devices/"):
                _iv_mark(gpus, "容器通过挂载请求 NVIDIA 设备", True)
    for key, value in (config.get("annotations") or {}).items():
        if "nvidia" in key.lower() or "cdi" in key.lower() or "nvidia.com/" in value:
            _iv_device_ids(gpus, value.split(","))
    for rule in config["rules"] or []:
        fields = rule.split()
        if len(fields) < 2:
            _iv_mark(gpus, "容器设备权限无法核实", True)
        elif fields[0] in ("a", "c") and fields[1].split(":")[0] in ("*", "195", "226"):
            _iv_mark(gpus, "容器设备权限允许访问 GPU")


def _iv_active_ids():
    # Include created and paused containers in the device visibility notes.
    rows = _iv_output(_IV_DOCKER + ["ps", "-a", "--no-trunc", "--format", "{{.ID}}\t{{.State}}"])
    active = []
    for row in rows.splitlines():
        cid, state = row.split("\t")
        if not _IV_CONTAINER.fullmatch(cid):
            raise ValueError("Docker 状态清单不完整")
        if state not in ("exited", "dead"):
            active.append(cid)
    return set(active)


def _iv_containers(gpus, ignore_container_id):
    if ignore_container_id is not None and not _IV_CONTAINER.fullmatch(ignore_container_id):
        raise ValueError("容器 ID 无效")
    socket = "/var/run/docker.sock"
    if not os.access(socket, os.W_OK):
        if os.path.exists(socket):
            raise RuntimeError("当前账号无权访问 Docker 套接字")
        raise RuntimeError("本机 Docker 套接字不可用")
    info = _iv_output(_IV_DOCKER + ["info", "--format", "{{.DefaultRuntime}}\t{{json .SecurityOptions}}"])
    fields = info.strip().split("\t")
    if len(fields) != 2 or not fields[0] or fields[0] in ("<no value>", "<nil>"):
        raise RuntimeError("Docker 服务未返回运行时信息")
    default_runtime, security = fields
    if any("rootless" in item for item in json.loads(security) or []):
        raise ValueError("当前 Docker 服务只能看到本用户容器")
    all_ids = _iv_active_ids()
    ids = sorted(all_ids - {ignore_container_id})
    if not ids:
        if _iv_active_ids() != all_ids:
            raise ValueError("检查期间 Docker 容器列表发生变化")
        return
    # Only request GPU-relevant fields. Never return container names, commands or environment lists.
    api_version = _iv_output(_IV_DOCKER + ["version", "--format", "{{.Server.APIVersion}}"]).strip()
    if not re.fullmatch(r"[0-9]+\.[0-9]+", api_version):
        raise ValueError("Docker API 版本无法核实")
    annotations = '{{json (index .HostConfig "Annotations")}}' if tuple(map(int, api_version.split("."))) >= (1, 43) else "null"
    fmt = "\t".join(["{{.Id}}", '{{with (index .HostConfig "Runtime")}}{{.}}{{end}}',
                    '{{json (index .HostConfig "Privileged")}}', '{{json (index .HostConfig "DeviceRequests")}}',
                    '{{json (index .HostConfig "Devices")}}', '{{json (index .HostConfig "DeviceCgroupRules")}}',
                    '{{json (index . "Mounts")}}', annotations,
                    '{{range (index .Config "Env")}}{{if eq (index (split . "=") 0) "NVIDIA_VISIBLE_DEVICES"}}{{json .}}{{end}}{{end}}',
                    '{{range (index .Config "Env")}}{{if eq (index (split . "=") 0) "CUDA_VERSION"}}C{{end}}{{if eq (index (split . "=") 0) "NVIDIA_REQUIRE_CUDA"}}R{{end}}{{end}}'])
    rows = _iv_output(_IV_DOCKER + ["inspect", "--type", "container", "--format", fmt] + ids)
    seen = set()
    for row in rows.splitlines():
        cid, runtime, privileged, req, dev, rules, mounts, ann, visible, cuda_flags = row.split("\t")
        seen.add(cid)
        _iv_apply_container(gpus, dict(runtime=runtime, privileged=json.loads(privileged),
                                       requests=json.loads(req), devices=json.loads(dev),
                                       rules=json.loads(rules), mounts=json.loads(mounts),
                                       annotations=json.loads(ann), legacy_cuda=cuda_flags == "C",
                                       visible=json.loads(visible) if visible else ""), default_runtime)
    if seen != set(ids) or _iv_active_ids() != all_ids:
        raise ValueError("检查期间 Docker 容器列表发生变化")


def _iv_mounts():
    mounts = []
    with open("/proc/self/mountinfo", encoding="utf-8") as source:
        for line in source:
            left, right = line.rstrip("\n").split(" - ", 1)
            fields = left.split()
            fs = right.split()[0]
            if fields[3] != "/" or fs not in ("xfs", "ext4", "ext3", "btrfs", "zfs"):
                continue
            path = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[4])
            if path == "/" or path.startswith(("/var/lib/", "/run/", "/proc/", "/sys/", "/dev/")):
                continue
            if "rw" not in fields[5].split(","):
                continue
            mounts.append(path)
    return sorted(set(mounts))


def _iv_probe(args):
    """Read-only service checks have a short bound and can legitimately exit nonzero."""
    try:
        result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=dict(os.environ, LC_ALL="C"), timeout=2)
        return result.returncode, result.stdout.decode("utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return None, ""


def _iv_slurm_status(commands):
    probes = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        if "scontrol" in commands:
            probes["controller"] = pool.submit(_iv_probe, ["scontrol", "ping"])
        if shutil.which("systemctl"):
            probes["unit"] = pool.submit(_iv_probe, ["systemctl", "show", "slurmd.service",
                                                     "--property=LoadState", "--property=ActiveState"])
        if shutil.which("pgrep"):
            probes["process"] = pool.submit(_iv_probe, ["pgrep", "-x", "(slurmd|slurmctld|slurmstepd)(:.*)?"])
    output = {key: future.result() for key, future in probes.items()}
    ping = output.get("controller", (None, ""))[1]
    responses = re.findall(r"^\s*Slurmctld\b[^\n]*?\bis\s+(UP|DOWN)\b", ping, re.I | re.M)
    responses = [s.lower() for s in responses]
    controller = "up" if "up" in responses else "down" if responses else "unknown"
    daemon = "unknown"
    lines = output.get("unit", (None, ""))[1].splitlines()
    unit = dict(line.split("=", 1) for line in lines if "=" in line)
    process_rc = output.get("process", (None, ""))[0]
    if process_rc == 0 or unit.get("ActiveState") in ("active", "activating", "reloading", "deactivating"):
        daemon = "active"
    elif process_rc == 1 and unit.get("ActiveState") in ("inactive", "failed"):
        daemon = "absent" if unit.get("LoadState") == "not-found" else "inactive"
    if controller == "up" or daemon == "active":
        state, reason = "active", "检测到在线 Slurm 控制器或运行中的 Slurm 服务"
    elif controller == "down" and daemon in ("inactive", "absent"):
        state, reason = "inactive", "Slurm 控制器报告 DOWN，未见本机 Slurm 活动作业或服务"
    else:
        state, reason = "unknown", "发现 Slurm 痕迹，无法完整核实调度服务状态"
    return dict(status=state, reason=reason, controller=controller, node_daemon=daemon)


def _iv_scheduler():
    commands = [cmd for cmd in ("scontrol", "srun", "slurmd", "pbs_mom", "bsub", "kubelet")
                if shutil.which(cmd)]
    markers = [path for path in ("/run/slurm/slurmd.pid", "/run/slurmd.pid", "/var/spool/slurmd",
                                 "/etc/slurm/slurm.conf", "/etc/slurm-llnl/slurm.conf",
                                 "/var/lib/kubelet/config.yaml", "/var/spool/pbs/mom_priv")
               if os.path.exists(path)]
    slurm = (any(c in commands for c in ("scontrol", "srun", "slurmd"))
             or any("slurm" in path for path in markers))
    result = _iv_slurm_status(commands) if slurm else dict(
        status="absent", reason="未检测到作业调度服务", controller="absent", node_daemon="absent")
    other = any(c in commands for c in ("pbs_mom", "bsub", "kubelet")) or any(
        "pbs" in path or "kubelet" in path for path in markers)
    if not slurm and not other and shutil.which("pgrep"):
        # A daemon installed under a custom prefix may not appear on this user's PATH.
        process_rc, _ = _iv_probe(["pgrep", "-x", "(slurmd|slurmctld|slurmstepd|pbs_mom|sbatchd|kubelet)(:.*)?"])
        if process_rc == 0:
            result.update(status="active", reason="本机存在运行中的作业调度服务")
        elif process_rc != 1:
            result.update(status="unknown", reason="无法核实本机是否有作业调度服务")
    if other and result["status"] != "active":
        result.update(status="unknown", reason="发现其他调度系统痕迹，分配状态待核实")
    result.update(commands=commands, markers=markers, slurm=slurm)
    return result


def inventory_snapshot(ignore_container_id=None, details=True):
    """Get an observation. An idle observation alone never reserves a device."""
    started = time.time()
    warnings = []
    gpus = []
    try:
        xml_text = _iv_output(["nvidia-smi", "-q", "-x"])
        indices = _iv_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"])
        gpus = _iv_gpu_rows(xml_text, indices)
    except (RuntimeError, ValueError, ET.ParseError, OSError) as error:
        warnings.append("GPU 清单不可用：" + str(error))
    if gpus:
        try:
            _iv_containers(gpus, ignore_container_id)
        except (RuntimeError, ValueError, KeyError, TypeError, OSError) as error:
            warnings.append("Docker 分配情况无法核实：" + str(error))
            _iv_mark(gpus, "Docker 分配情况无法核实", True)
    mounts, images = [], []
    docker_access = "unknown"
    if details:
        try:
            mounts = _iv_mounts()
        except (ValueError, OSError) as error:
            warnings.append("数据盘信息无法读取：" + type(error).__name__)
        try:
            tags = _iv_output(_IV_DOCKER + ["image", "ls", "--format", "{{.Repository}}:{{.Tag}}"])
            images = sorted({tag for tag in tags.splitlines() if "<none>" not in tag})
            docker_access = "available"
        except (RuntimeError, ValueError, OSError) as error:
            if str(error) == "当前账号无权访问 Docker 套接字":
                docker_access = "denied"
            elif str(error) == "Docker 服务未连接":
                docker_access = "unavailable"
            warnings.append("镜像清单无法读取：" + str(error))
    for gpu in gpus:
        busy, unknown = gpu.pop("_busy"), gpu.pop("_unknown")
        notes = gpu.pop("_docker_notes")
        gpu["state"] = "busy" if busy else "unknown" if unknown else "idle"
        gpu["idle"] = gpu["state"] == "idle"
        gpu["slot_candidate"] = gpu["idle"]
        evidence = busy if busy else [gpu["hardware_reason"]]
        gpu["reason"] = "；".join(evidence + unknown + notes)
    return dict(time=started, gpus=gpus, mounts=mounts, images=images, docker_access=docker_access,
                allocation=_iv_scheduler(), warnings=warnings)
