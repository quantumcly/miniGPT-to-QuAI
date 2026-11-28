"""Local/LAN zero-update QuAI inference. No cloud inference dependencies."""
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
import sys
sys.dont_write_bytecode = True
import argparse, gc, hashlib, json, threading, time, traceback, uuid
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from generation_guard import VERSION, inspect_text, safe_stream_prefix, apply_loop_penalty
from lan_access import Access

HERE = Path(__file__).resolve().parent
ACCESS = Access(HERE / 'lan-access.json')
PROJECT = HERE.parent
RUN = PROJECT / 'models/science-sft-164'
MODEL_PATH = RUN / 'model.pth'
REPO = PROJECT / 'src'
EXPECTED_SHA = '0b9b98abc718465054c1709995361a21731f7fe0f773f1a0777161efddecde7b'
APP = 'quai-local-chat-v1'
STATE = {'app': APP, 'status': 'loading', 'detail': '正在校验本地权重', 'model': 'QuAI · Science SFT', 'step': 164, 'parameters': 642038080, 'model_sha256': EXPECTED_SHA, 'backend': 'auto', 'precision': 'FP32 权重 / BF16 计算', 'context_limit': 2048, 'generation_guard': VERSION}
INFERENCE_LOCK = threading.Lock()
JOBS_LOCK = threading.Lock()
JOBS = {}
MODEL = TOKENIZER = TORCH = None


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def build_prompt(messages, mode, context):
    if not isinstance(messages, list) or not 1 <= len(messages) <= 80:
        raise ValueError('请发送 1–80 条消息。')
    for m in messages:
        if not isinstance(m, dict) or m.get('role') not in ('user', 'assistant') or not isinstance(m.get('content'), str):
            raise ValueError('消息格式无效。')
        if len(m['content']) > 12000:
            raise ValueError('单条消息过长，请缩短后重试。')
    if messages[-1]['role'] != 'user' or not messages[-1]['content'].strip():
        raise ValueError('请输入问题。')
    if mode not in ('qa', 'solve', 'raw'):
        raise ValueError('不支持的提示格式。')
    latest = messages[-1]['content'].strip()
    pairs = []
    if context and mode != 'raw':
        for i in range(len(messages) - 2):
            if messages[i]['role'] == 'user' and messages[i+1]['role'] == 'assistant':
                pairs.append((messages[i]['content'], messages[i+1]['content']))
    def render(history):
        if mode == 'raw':
            return latest
        if mode == 'solve':
            return '\n\n'.join([f'{q}\n解：{a}' for q, a in history] + [f'{latest}\n解：'])
        return '\n'.join([f'问：{q}\n答：{a}' for q, a in history] + [f'问：{latest}\n答：'])
    return pairs, render


def encode_request(data):
    mode = data.get('format', 'qa')
    pairs, render = build_prompt(data.get('messages'), mode, bool(data.get('context', True)))
    try:
        maximum = int(data.get('max_tokens', 256))
        temp = float(data.get('temperature', .7))
    except (ValueError, TypeError):
        raise ValueError('生成参数无效。')
    if not 16 <= maximum <= 512 or not .1 <= temp <= 1.5:
        raise ValueError('生成长度须为 16–512；温度须为 0.1–1.5。')
    decoding = data.get('decoding', 'greedy')
    if decoding not in ('greedy', 'sample'):
        raise ValueError('解码模式无效。')
    dropped = 0
    while True:
        prompt = render(pairs)
        raw_ids = TOKENIZER(prompt, add_special_tokens=False)['input_ids']
        # Preserve one BOS only, as in the frozen raw-prefix evaluations.
        ids = raw_ids if raw_ids and raw_ids[0] == TOKENIZER.bos_token_id else [TOKENIZER.bos_token_id] + raw_ids
        if len(ids) + maximum <= STATE['context_limit']:
            break
        if not pairs:
            raise ValueError('问题太长，超过当前上下文上限；请缩短问题或减少回答长度。')
        pairs.pop(0)
        dropped += 1
    return ids, prompt, maximum, temp, decoding, dropped


def load_model():
    global MODEL, TOKENIZER, TORCH
    try:
        started = time.monotonic()
        if sha(MODEL_PATH) != EXPECTED_SHA:
            raise RuntimeError('权重 SHA256 校验失败；拒绝加载。')
        STATE['detail'] = '正在加载模型到本地显卡'
        sys.path.insert(0, str(REPO))
        import torch
        from transformers import AutoTokenizer
        from model.model_quai import QuAIConfig, QuAIForCausalLM
        if not torch.cuda.is_available():
            raise RuntimeError('未检测到本地 CUDA 显卡。')
        torch.set_num_threads(4)
        torch.set_num_interop_threads(2)
        tok = AutoTokenizer.from_pretrained(REPO / 'model', local_files_only=True)
        meta = json.loads(MODEL_PATH.with_suffix('.json').read_text('utf-8'))
        fingerprint = hashlib.sha256(json.dumps({'vocab': tok.get_vocab(), 'template': tok.chat_template}, sort_keys=True).encode()).hexdigest()
        if fingerprint != meta['tokenizer_sha256']:
            raise RuntimeError('分词器与权重不匹配。')
        weights = torch.load(MODEL_PATH, map_location='cpu', weights_only=True, mmap=True)
        model = QuAIForCausalLM(QuAIConfig(**{**meta['config'], 'attention_backend': STATE['backend']}))
        model.load_state_dict(weights, strict=True)
        del weights
        gc.collect()
        assert sum(p.numel() for p in model.parameters()) == 642038080
        assert all(p.dtype == torch.float32 for p in model.parameters())
        model.requires_grad_(False).eval().to('cuda')
        # Observation tensors are unnecessary for inference; routing bias is unchanged.
        model.config.router_diagnostics = False
        STATE['detail'] = '正在预热推理引擎'
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            probe = torch.tensor([[tok.bos_token_id] + tok('问：你好\n答：', add_special_tokens=False)['input_ids']], device='cuda')
            output = model(probe, use_cache=True, logits_to_keep=1)
            model(output.logits[:, -1].argmax(-1).reshape(1, 1), past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
            del output, probe
        torch.cuda.synchronize()
        MODEL, TOKENIZER, TORCH = model, tok, torch
        STATE.update(status='ready', detail='模型已就绪', device=torch.cuda.get_device_name(0), load_seconds=round(time.monotonic()-started, 2), model_path=str(MODEL_PATH), training_updates=0, gpu_allocated_mb=round(torch.cuda.memory_allocated()/1024**2))
        (HERE / 'runtime.json').write_text(json.dumps({**STATE, 'pid': os.getpid(), 'started_at': time.time()}, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Model ready:', STATE['device'], flush=True)
    except Exception as exc:
        STATE.update(status='error', detail=str(exc))
        traceback.print_exc()


def generate(ids, maximum, temperature, decoding, cancel, anti_repeat=True, mode='qa'):
    torch = TORCH
    tokens, past, previous = [], None, ''
    reason = 'length'
    started = time.monotonic()
    first = None
    visible_end = None
    stop_detail = None
    penalty_steps = 0
    biases = {n: b.clone() for n, b in MODEL.named_buffers() if n.endswith('router_bias')}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        current = torch.tensor([ids], device='cuda')
        for i in range(maximum):
            if cancel.is_set():
                reason = 'cancelled'
                break
            if time.monotonic() - started > 180:
                reason = 'timeout'
                break
            output = MODEL(current, past_key_values=past, use_cache=True, logits_to_keep=1)
            logits = output.logits[0, -1].float()
            if anti_repeat and apply_loop_penalty(logits, tokens, TOKENIZER):
                penalty_steps += 1
            if decoding == 'greedy':
                next_token = int(logits.argmax())
            else:
                values, indices = torch.sort(logits / temperature, descending=True)
                probabilities = values.softmax(-1)
                remove = probabilities.cumsum(-1) - probabilities > .9
                values[remove] = -float('inf')
                next_token = int(indices[torch.multinomial(values.softmax(-1), 1)[0]])
            tokens.append(next_token)
            if first is None:
                first = time.monotonic() - started
            if next_token == TOKENIZER.eos_token_id:
                reason = 'eos'
                break
            text = TOKENIZER.decode(tokens, skip_special_tokens=False)
            if anti_repeat:
                decision = inspect_text(text, mode)
                if decision is not None:
                    visible_end, reason, stop_detail = decision
                    break
                visible = safe_stream_prefix(text, mode)
            else:
                visible = text
            # Delay unfinished UTF-8 fragments without altering the eventual text.
            if not visible.endswith('\ufffd') and visible != previous:
                previous = visible
                yield {'type': 'token', 'text': visible}
            past = output.past_key_values
            current = torch.tensor([[next_token]], device='cuda')
        final_ids = tokens[:-1] if tokens and tokens[-1] == TOKENIZER.eos_token_id else tokens
        text = TOKENIZER.decode(final_ids, skip_special_tokens=False)
        if visible_end is not None:
            text = text[:visible_end].rstrip()
        for n, b in MODEL.named_buffers():
            if n in biases and not torch.equal(b, biases[n]):
                raise RuntimeError('推理期间路由偏置发生变化。')
        elapsed = time.monotonic() - started
        yield {'type': 'done', 'text': text, 'reason': reason, 'stop_detail': stop_detail, 'tokens': len(tokens), 'seconds': round(elapsed, 2), 'tokens_per_second': round(len(tokens)/max(elapsed, .001), 1), 'first_token_seconds': round(first or 0, 3), 'anti_repeat': anti_repeat, 'guard_version': VERSION, 'adaptive_penalty_steps': penalty_steps}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def trusted(self, post=False):
        if not ACCESS.trusted(self.client_address[0], self.headers.get('Host'), self.headers.get('Origin'), self.server.server_port):
            return False
        if post and self.headers.get('X-QuAI-Client') != 'local':
            return False
        return True

    def headers_for(self, code, content_type, length=None, cookie=None):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        if cookie:
            for item in ([cookie] if isinstance(cookie, str) else cookie):
                self.send_header('Set-Cookie', item)
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        if length is not None:
            self.send_header('Content-Length', str(length))
        self.end_headers()

    def json_response(self, data, status=200, cookie=None):
        payload = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.headers_for(status, 'application/json; charset=utf-8', len(payload), cookie=cookie)
        self.wfile.write(payload)

    def do_GET(self):
        if not self.trusted():
            return self.json_response({'error': '仅限已配置的本机或局域网地址。'}, 403)
        path = self.path.split('?', 1)[0]
        authenticated = ACCESS.authenticated(self.client_address[0], self.headers.get('Cookie'))
        public_assets = {'/style.css', '/icon.svg', '/login.js'}
        if not authenticated and path != '/' and path not in public_assets:
            return self.json_response({'error': '请先输入访问口令。'}, 401)
        if path == '/api/health':
            state = {**STATE, 'busy': INFERENCE_LOCK.locked(), 'lan_enabled': ACCESS.enabled, 'can_shutdown': ACCESS.loopback(self.client_address[0])}
            if not state['can_shutdown']:
                state.pop('model_path', None)
            return self.json_response(state)
        files = {'/': ('index.html' if authenticated else 'login.html', 'text/html'), '/app.js': ('app.js', 'application/javascript'), '/style.css': ('style.css', 'text/css'), '/icon.svg': ('icon.svg', 'image/svg+xml'), '/login.js': ('login.js', 'application/javascript')}
        if path not in files:
            return self.json_response({'error': 'Not found'}, 404)
        name, mime = files[path]
        content = (HERE/'static'/name).read_bytes()
        migrated = ACCESS.migration_cookies(self.client_address[0], self.headers.get('Cookie')) if path == '/' and authenticated else None
        self.headers_for(200, mime+'; charset=utf-8', len(content), cookie=migrated)
        self.wfile.write(content)

    def do_POST(self):
        if not self.trusted(post=True):
            return self.json_response({'error': '仅接受本机页面请求。'}, 403)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 100000:
                raise ValueError('请求大小无效。')
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError('请求必须为对象。')
        except (ValueError, UnicodeDecodeError) as exc:
            return self.json_response({'error': str(exc)}, 400)
        if self.path == '/api/login' and ACCESS.enabled:
            cookie, status = ACCESS.login(self.client_address[0], data.get('code'))
            if status == 429:
                return self.json_response({'error': '尝试次数过多，请一分钟后重试。'}, 429)
            if not cookie:
                return self.json_response({'error': '访问口令不正确。'}, 401)
            return self.json_response({'signed_in': True}, cookie=cookie)
        if not ACCESS.authenticated(self.client_address[0], self.headers.get('Cookie')):
            return self.json_response({'error': '请先输入访问口令。'}, 401)
        if self.path == '/api/cancel':
            with JOBS_LOCK:
                event = JOBS.get(str(data.get('id')))
                if event:
                    event.set()
            return self.json_response({'cancelled': event is not None})
        if self.path == '/api/shutdown':
            if not ACCESS.loopback(self.client_address[0]):
                return self.json_response({'error': '关闭服务请在运行模型的电脑上操作。'}, 403)
            with JOBS_LOCK:
                for e in JOBS.values():
                    e.set()
            self.json_response({'stopped': True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if self.path != '/api/chat':
            return self.json_response({'error': 'Not found'}, 404)
        if STATE['status'] != 'ready':
            return self.json_response({'error': STATE['detail']}, 503)
        if not INFERENCE_LOCK.acquire(blocking=False):
            return self.json_response({'error': '显卡正在回答另一条消息，请稍后重试。'}, 409)
        job_id = str(data.get('id') or uuid.uuid4())[:100]
        cancel = threading.Event()
        streaming = False
        iterator = None
        try:
            ids, prompt, maximum, temp, decoding, dropped = encode_request(data)
            anti_repeat = data.get('anti_repeat', True)
            if not isinstance(anti_repeat, bool):
                raise ValueError('防复读选项必须为 true 或 false。')
            with JOBS_LOCK:
                JOBS[job_id] = cancel
            self.headers_for(200, 'application/x-ndjson; charset=utf-8')
            streaming = True
            def send(row):
                self.wfile.write((json.dumps(row, ensure_ascii=False)+'\n').encode('utf-8'))
                self.wfile.flush()
            send({'type': 'start', 'id': job_id, 'prompt': prompt, 'prompt_tokens': len(ids), 'history_dropped': dropped, 'format': data.get('format', 'qa'), 'decoding': decoding, 'anti_repeat': anti_repeat, 'guard_version': VERSION})
            iterator = generate(ids, maximum, temp, decoding, cancel, anti_repeat, data.get('format', 'qa'))
            for event in iterator:
                send(event)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            cancel.set()
        except Exception as exc:
            if not isinstance(exc, ValueError):
                traceback.print_exc()
            if not streaming:
                self.json_response({'error': str(exc)}, 400)
            else:
                try:
                    send({'type': 'error', 'error': str(exc)})
                except OSError:
                    pass
        finally:
            if iterator:
                iterator.close()
            with JOBS_LOCK:
                JOBS.pop(job_id, None)
            INFERENCE_LOCK.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--attention-backend', choices=('auto', 'fa4', 'math'), default='auto')
    args = parser.parse_args()
    STATE['backend'] = args.attention_backend
    server = ThreadingHTTPServer((ACCESS.host, args.port), Handler)
    server.daemon_threads = True
    print(f'Local chat: http://127.0.0.1:{args.port}', flush=True)
    if ACCESS.enabled:
        print(f'LAN chat: http://{ACCESS.address}:{args.port} (sign-in required)', flush=True)
    threading.Thread(target=load_model, daemon=True).start()
    try:
        server.serve_forever(poll_interval=.2)
    finally:
        with JOBS_LOCK:
            for e in JOBS.values():
                e.set()
        # Allow the active inference to release its context before process exit.
        INFERENCE_LOCK.acquire(timeout=10)
        server.server_close()


if __name__ == '__main__':
    main()
