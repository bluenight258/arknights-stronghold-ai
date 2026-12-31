"""Local GPU preferences and opt-in DirectML sessions. No global Python changes."""
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

from .runtime import debug_dir

ROOT = Path(__file__).resolve().parents[1]
GPU = ROOT / 'gpu'
FILE = Path(os.environ.get('STRONGHOLD_TEST_RUNTIME') or ROOT) / 'config' / 'gpu_settings.json'
DEFAULT = dict(enabled=False, device=-1, ocr=True, vision=False, policy=True, native=True)
LABELS = dict(native='原生经济', ocr='Maa OCR', vision='视觉识别', policy='ONNX 策略',
              uabq_econ='啊噗噜派经济', uabq_place='啊噗噜派摆位', uabq_head='啊噗噜派落点打分')
_LOCK = threading.RLock()
# The bundled DirectML provider shares a command recorder across sessions.
# Serialize only one GPU dispatch, never a placement search or packet action.
DML_RUN_LOCK = threading.Lock()
_TEST = threading.Lock()
_active = None


def devices():
    """Enumerate DXGI adapters in DirectML device_id order."""
    class Desc(C.Structure):
        _fields_ = [('name', C.c_wchar * 128), ('ids', C.c_uint * 4),
                    ('vram', C.c_size_t), ('system', C.c_size_t), ('shared', C.c_size_t),
                    ('luid', C.c_ulonglong), ('flags', C.c_uint)]
    def call(obj, slot, *types):
        addr = C.cast(obj, C.POINTER(C.POINTER(C.c_void_p)))[0][slot]
        return C.WINFUNCTYPE(C.c_long, C.c_void_p, *types)(addr)
    result = []
    try:
        iid = C.create_string_buffer(uuid.UUID('770aae78-f26f-4dba-a829-253c83d1b387').bytes_le)
        iid12 = C.create_string_buffer(uuid.UUID('189819f1-1db6-4b57-be54-1821339b85f7').bytes_le)
        d3d = C.WinDLL('d3d12')
        factory = C.c_void_p()
        if C.WinDLL('dxgi').CreateDXGIFactory1(iid, C.byref(factory)) != 0:
            return []
        try:
            for i in range(32):
                adapter = C.c_void_p()
                if call(factory, 12, C.c_uint, C.POINTER(C.c_void_p))(factory, i, C.byref(adapter)):
                    break
                try:
                    desc = Desc()
                    if not call(adapter, 10, C.POINTER(Desc))(adapter, C.byref(desc)) and not desc.flags & 2:
                        if d3d.D3D12CreateDevice(adapter, 0xb000, iid12, None) < 0:
                            continue
                        result.append(dict(id=i, name=desc.name, mib=desc.vram >> 20))
                finally:
                    call(adapter, 2)(adapter)
        finally:
            call(factory, 2)(factory)
    except (OSError, AttributeError, ValueError):
        return []
    return result


def validated(obj):
    if not isinstance(obj, dict) or obj.keys() != DEFAULT.keys() or any(
            type(obj[k]) is not type(v) for k, v in DEFAULT.items()) or not -1 <= obj['device'] < 32:
        raise ValueError('GPU 设置格式不正确')
    return obj.copy()


def read():
    try:
        return validated(json.loads(FILE.read_text('utf-8')))
    except (ValueError, OSError):
        return DEFAULT.copy()


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def config():
    global _active
    with _LOCK:
        if _active is None:
            _active = read()
        return _active


def enabled(key):
    return config()['enabled'] and config()[key]


def device():
    items = devices()
    idx = config()['device']
    if idx == -1 and items:
        return max(items, key=lambda x:x['mib'])['id']
    if idx not in [item['id'] for item in items]:
        raise RuntimeError('未找到所选显卡')
    return idx


def report(key, text):
    # Offline tools and model bridges reserve stdout for JSON receipts.
    if sys.stderr is not None:
        print(f"[推理] {LABELS[key]} · {text}", file=sys.stderr, flush=True)
    if os.environ.get('SH_GPU_PROBE') == '1':
        return
    try:
        write(debug_dir()/('gpu_'+key+'.json'), dict(pid=os.getpid(), state=text, time=time.time()))
    except OSError:
        pass


def snapshot(ctrl):
    states = {}
    proc = getattr(ctrl, '_proc', None)
    if proc and proc.poll() is None:
        for k in LABELS:
            try:
                info = json.loads((debug_dir()/('gpu_'+k+'.json')).read_text('utf8'))
                if info['pid'] == proc.pid:
                    states[k] = info['state']
            except (OSError, ValueError, KeyError, TypeError):
                pass
    return dict(settings=read(), devices=devices(), states=states)


def runtime():
    """Choose the verified provider once, before any ONNX sessions are built."""
    with _LOCK:
        if ("onnxruntime" not in sys.modules and config()["enabled"]
                and sys.platform == "win32" and sys.version_info[:2] == (3, 14)
                and (GPU / "runtime" / "manifest.json").is_file()):
            from .gpu_assets import runtime_files
            try:
                runtime_files(GPU)
                # Restrict the alternative search path to this import. Do not
                # install packages into the CPU environment or the user's Python.
                previous = sys.dont_write_bytecode
                sys.dont_write_bytecode = True
                path = str(GPU / "runtime")
                sys.path.insert(0, path)
                try:
                    import onnxruntime as ort
                    return ort
                finally:
                    sys.path.remove(path)
                    sys.dont_write_bytecode = previous
            except (ValueError, RuntimeError, ImportError, OSError):
                for name, mod in list(sys.modules.items()):
                    if name == "onnxruntime" or name.startswith("onnxruntime."):
                        if Path(getattr(mod, "__file__", "") or "").is_relative_to(GPU / "runtime"):
                            sys.modules.pop(name, None)
        import onnxruntime as ort
        return ort


def dml_session(data, opts=None):
    ort = runtime()
    if 'DmlExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('DirectML 不可用')
    opts = opts or ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = 1
    idx = device()
    s = ort.InferenceSession(data, sess_options=opts, providers=[
        ('DmlExecutionProvider', {'device_id': idx}), 'CPUExecutionProvider'])
    if s.get_providers()[0] != 'DmlExecutionProvider':
        raise RuntimeError('DirectML 初始化失败')
    s.disable_fallback()
    return s


class Guarded:
    def __init__(self, key, session, cpu):
        self.key, self.session, self.cpu = key, session, cpu
        self.lock = threading.Lock()

    def __getattr__(self, name):
        return getattr(self.session, name)

    def run(self, *args, **kwargs):
        with self.lock:
            try:
                if self.cpu is None:
                    return self.session.run(*args, **kwargs)
                with DML_RUN_LOCK:
                    return self.session.run(*args, **kwargs)
            except Exception as e:
                if self.cpu is None:
                    raise
                self.session = self.cpu()
                self.cpu = None
                report(self.key, 'CPU 回退 · ' + type(e).__name__)
                return self.session.run(*args, **kwargs)


def session(key, data, sess_options=None):
    ort = runtime()
    def cpu():
        # Keep each CPU adapter's original call shape, including Solo20's options.
        if sess_options is None:
            return ort.InferenceSession(data, providers=['CPUExecutionProvider'])
        return ort.InferenceSession(data, sess_options, providers=['CPUExecutionProvider'])
    if enabled(key):
        try:
            s = dml_session(data, sess_options)
            report(key, f'DirectML · GPU {device()} 已加载')
            return Guarded(key, s, cpu)
        except Exception as e:
            report(key, 'CPU 回退 · ' + type(e).__name__)
    else:
        report(key, 'CPU')
    return cpu()


def action(body):
    if not isinstance(body, dict):
        raise ValueError('请求无效')
    cfg = validated(body.get('settings'))
    if body.get('action') == 'save':
        if cfg['enabled'] and cfg['device'] != -1 and not any(d['id']==cfg['device'] for d in devices()):
            raise ValueError('显卡已断开，请重新选择')
        write(FILE, cfg)
        return {'message':'已保存，下次启动对局时生效'}
    if body.get('action') != 'test':
        raise ValueError('未知请求')
    if not _TEST.acquire(False):
        raise ValueError('测试正在运行')
    try:
        result = subprocess.run([sys.executable,'-B','-X','utf8','-m','agent.gpu_test',json.dumps(cfg)],
            cwd=ROOT, env=dict(os.environ, SH_GPU_PROBE='1'), capture_output=True,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0), timeout=90)
        for line in reversed(result.stdout.decode('utf8','replace').splitlines()):
            if line.startswith('GPU_RESULT '):
                return json.loads(line[11:])
        raise ValueError('测试未完成，请检查显卡驱动和运行库')
    except subprocess.TimeoutExpired:
        raise ValueError('测试超时，原设置未改变')
    finally:
        _TEST.release()
