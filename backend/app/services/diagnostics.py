"""Static compatibility diagnostics. Never imports or executes uploaded files."""
from __future__ import annotations
import ast
import re
from pathlib import Path
from typing import Iterable

SCANNABLE_SUFFIXES = {
    ".py", ".cpp", ".cc", ".c", ".cu", ".cuh", ".h", ".hpp", ".yaml", ".yml",
    ".toml", ".txt", ".cmake", ".sh", ".bash", ".cfg", ".ini", ".json"
}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache"}

PATTERNS = [
    ("CUDA_DEVICE_API", "medium", "CUDA-specific device/runtime API", r"torch\.cuda\.(?:is_available|device_count|current_device|set_device|synchronize|Stream|Event|stream|current_stream|default_stream|empty_cache|mem_get_info)\b", "把设备选择、Stream/Event、同步和显存管理统一到框架设备抽象；逐项验证目标后端行为。"),
    ("CUDA_EXTENSION", "high", "CUDA extension or custom CUDA build", r"torch\.utils\.cpp_extension|CUDAExtension|CUDA_HOME|load_inline|load\s*\(|nvcc|\.cu\b|CMAKE_CUDA_COMPILER", "定位 C++/CUDA 扩展入口，评估厂商原生 Kernel、可移植 DSL 或目标后端扩展实现。"),
    ("NVIDIA_LIBRARY", "high", "NVIDIA-specific library dependency", r"\b(?:cudnn|cublas|cufft|cusparse|cutlass|cublaslt|cudart|cusolver|nvrtc)\b", "确认调用的数学语义、布局和精度，再选择目标厂商等价库或重写算子。"),
    ("CUDA_KERNEL_LAUNCH", "high", "CUDA kernel/runtime launch API", r"<<<\s*[^>]+>>>|cudaLaunchKernel|cudaMemcpy(?:Async)?|cudaMalloc\b|cudaFree\b|cudaStream(?:Create|Synchronize|Destroy)", "分别迁移 Kernel Launch、内存生命周期、数据复制和同步语义，不能只做 API 字符串替换。"),
    ("CUDA_DEVICE_LITERAL", "medium", "Hard-coded CUDA device selection", r"(?:device\s*=\s*[\"']cuda(?::\d+)?[\"']|\.to\(\s*[\"']cuda(?::\d+)?[\"']|\.is_cuda\b|map_location\s*=\s*[\"']cuda[\"'])", "避免硬编码 CUDA 设备字符串，改用显式 device 参数和目标框架后端。"),
    ("TRITON_KERNEL", "medium", "Triton kernel dependency", r"\btriton\.jit\b|\bimport\s+triton\b|\bfrom\s+triton\b", "核验 Triton 版本、后端和所用语言特性；目标硬件不覆盖时评估 TileLang 或原生 Kernel。"),
    ("NCCL_DEPENDENCY", "high", "NCCL or distributed collective dependency", r"\bnccl\b|ProcessGroupNCCL|torch\.distributed\.(?:all_reduce|all_gather|all_to_all|reduce_scatter)", "映射到目标通信后端，并验证多卡进程组、集合通信语义、拓扑和错误恢复。"),
    ("CUDA_DTYPE_ASSUMPTION", "low", "Potential NVIDIA-specific dtype assumption", r"torch\.(?:float8_e4m3fn|float8_e5m2|float8_e4m3fnuz|float8_e5m2fnuz)\b", "确认目标硬件和 SDK 对格式编码、缩放、累加精度、舍入及转换算子的支持情况。"),
    ("CUDA_BACKEND_BRANCH", "medium", "CUDA-specific backend conditional", r"torch\.backends\.cuda|torch\.version\.cuda|backend\s*==\s*[\"']nccl[\"']", "将后端分支改为可发现的设备能力判断，避免目标设备被错误分派到 CUDA 路径。"),
    ("CUPY_DEPENDENCY", "medium", "CuPy dependency", r"\b(?:import\s+cupy|from\s+cupy|cupy\.cuda)\b", "验证 CuPy 或数组互操作接口在目标设备的可用性；必要时替换为目标框架原生张量接口。"),
    ("CUDA_BUILD_CONFIG", "high", "CUDA-specific build configuration", r"(?:CUDA_ARCHITECTURES|TORCH_CUDA_ARCH_LIST|CMAKE_CUDA_ARCHITECTURES|find_package\s*\(\s*CUDA)", "检查构建系统是否锁定 NVIDIA 架构和编译器，拆分为按厂商 SDK 选择的构建配置。"),
]

SPECIAL_IMPORTS = ("flash_attn", "xformers", "vllm._custom_ops", "sgl_kernel", "apex", "bitsandbytes", "deepspeed")


class ImportVisitor(ast.NodeVisitor):
    def __init__(self):
        self.imports: list[tuple[str, int]] = []
    def visit_Import(self, node):
        self.imports.extend((alias.name, node.lineno) for alias in node.names)
        self.generic_visit(node)
    def visit_ImportFrom(self, node):
        if node.module:
            self.imports.append((node.module, node.lineno))
        self.generic_visit(node)


def scan_files(files: Iterable[tuple[str, str]], target_vendor: str = "Unknown") -> list[dict]:
    findings: list[dict] = []
    seen: set[tuple[str, str, int | None]] = set()
    for filename, content in files:
        suffix = Path(filename).suffix.lower()
        if suffix not in SCANNABLE_SUFFIXES and Path(filename).name.lower() not in {"dockerfile", "makefile"}:
            continue
        visitor = ImportVisitor()
        if suffix == ".py":
            try:
                visitor.visit(ast.parse(content, filename=filename))
            except SyntaxError as exc:
                findings.append({
                    "code": "PYTHON_SYNTAX", "severity": "medium", "category": "source",
                    "title": "Python syntax could not be parsed", "detail": str(exc), "file_path": filename,
                    "line_number": exc.lineno, "recommendation": "先修复源码语法错误，再进行设备迁移和运行验证。",
                    "evidence": {"scanner": "python-ast", "offset": exc.offset}
                })

        lines = content.splitlines()
        for code, severity, title, pattern, recommendation in PATTERNS:
            regex = re.compile(pattern, re.IGNORECASE)
            for line_no, line in enumerate(lines, 1):
                match = regex.search(line)
                if not match:
                    continue
                key = (filename, code, line_no)
                if key in seen:
                    continue
                seen.add(key)
                findings.append({
                    "code": code, "severity": severity,
                    "category": "build" if code == "CUDA_BUILD_CONFIG" else "dependency" if code in {"NVIDIA_LIBRARY", "NCCL_DEPENDENCY", "CUPY_DEPENDENCY"} else "kernel_or_runtime",
                    "title": title,
                    "detail": f"源码中检测到可能影响 {target_vendor} 迁移的依赖或设备假设。该结论是静态风险提示，并非运行时不兼容证据。",
                    "file_path": filename, "line_number": line_no,
                    "recommendation": recommendation,
                    "evidence": {"matched_text": match.group(0)[:160], "matched_line": line.strip()[:500], "scanner": "static-rules-v2", "confidence": "medium"}
                })

        for imported, line_no in visitor.imports:
            for prefix in SPECIAL_IMPORTS:
                if imported == prefix or imported.startswith(prefix + "."):
                    code = "CUSTOM_OP_DEPENDENCY"
                    key = (filename, code + ":" + imported, line_no)
                    if key in seen:
                        break
                    seen.add(key)
                    findings.append({
                        "code": code, "severity": "medium", "category": "dependency",
                        "title": f"Specialized operator package: {imported}",
                        "detail": "该依赖可能包含特定 CUDA/设备后端的编译扩展，需核验当前目标设备构建和算子覆盖情况。",
                        "file_path": filename, "line_number": line_no,
                        "recommendation": "核验包版本、设备后端 wheel、动态库依赖和关键算子；没有目标实现时替换或迁移。",
                        "evidence": {"import": imported, "scanner": "python-ast", "confidence": "medium"}
                    })
                    break
    return findings


def extract_python_files(root: Path) -> list[tuple[str, str]]:
    out = []
    if not root.exists():
        return out
    for path in root.rglob("*"):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if path.suffix.lower() not in SCANNABLE_SUFFIXES and path.name.lower() not in {"dockerfile", "makefile"}:
            continue
        try:
            # Bound each individual file read; caller's upload limits bound total package size.
            with path.open("r", encoding="utf-8", errors="replace") as stream:
                text = stream.read(2_000_001)
            out.append((path.relative_to(root).as_posix(), text[:2_000_000]))
        except OSError:
            continue
    return out
