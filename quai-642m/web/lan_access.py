"""LAN allowlist and short-code sign-in. Loopback remains usable without sign-in."""
import hashlib, hmac, ipaddress, json, time
from http.cookies import SimpleCookie


class Access:
    def __init__(self, path):
        self.config = json.loads(path.read_text('utf-8')) if path.exists() else {}
        self.enabled = self.config.get('enabled', False)
        self.host = self.config.get('bind', '127.0.0.1') if self.enabled else '127.0.0.1'
        self.address = self.config.get('address', '')
        self.hosts = {'127.0.0.1', 'localhost'}
        self.networks = []
        if self.enabled:
            ipaddress.IPv4Address(self.address)
            self.hosts.add(self.address)
            self.networks = [ipaddress.IPv4Network(s) for s in self.config['allowed_subnets']]
            self.secret = bytes.fromhex(self.config['session_secret'])
            self.code = self.config['access_code']
            assert len(self.secret) >= 32 and 6 <= len(self.code) <= 32
        self.attempts = {}

    @staticmethod
    def loopback(peer):
        try:
            return ipaddress.ip_address(peer).is_loopback
        except ValueError:
            return False

    def peer_allowed(self, peer):
        if self.loopback(peer):
            return True
        try:
            address = ipaddress.IPv4Address(peer)
            return self.enabled and any(address in subnet for subnet in self.networks)
        except ValueError:
            return False

    def trusted(self, peer, host, origin, port):
        hosts = {f'{name}:{port}' for name in self.hosts}
        return self.peer_allowed(peer) and host in hosts and (not origin or origin == f'http://{host}')

    def signature(self, expires, peer):
        return hmac.new(self.secret, f'{expires}|{peer}'.encode(), hashlib.sha256).hexdigest()

    def valid_session(self, peer, value):
        try:
            expires, signature = value.split('.', 1)
            if int(expires) < int(time.time()) or int(expires) > int(time.time()) + 12*3600+60:
                return False
            return hmac.compare_digest(signature, self.signature(expires, peer))
        except (ValueError, TypeError):
            return False

    def signed_sessions(self, peer, cookie):
        if not self.enabled:
            return []
        try:
            cookies = SimpleCookie()
            cookies.load(cookie or '')
            return [(name, morsel.value) for name, morsel in cookies.items()
                    if name.endswith('_session') and self.valid_session(peer, morsel.value)]
        except (ValueError, TypeError):
            return []

    def authenticated(self, peer, cookie):
        return self.loopback(peer) or bool(self.signed_sessions(peer, cookie))

    def migration_cookies(self, peer, cookie):
        sessions = self.signed_sessions(peer, cookie)
        if not sessions or any(name == 'quai_session' for name, _ in sessions):
            return []
        old_name, value = sessions[0]
        expires = int(value.split('.', 1)[0])
        return [f'{old_name}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0',
                f'quai_session={value}; Path=/; HttpOnly; SameSite=Strict; Max-Age={max(0, expires-int(time.time()))}']

    def login(self, peer, code):
        now = time.time()
        # LAN /24 bounds peers; reject repeated guesses for a minute.
        failures = [stamp for stamp in self.attempts.get(peer, []) if now-stamp < 60]
        if len(failures) >= 5:
            self.attempts[peer] = failures
            return None, 429
        if not isinstance(code, str) or not code.isascii() or not hmac.compare_digest(code, self.code):
            self.attempts[peer] = failures + [now]
            return None, 401
        self.attempts.pop(peer, None)
        expires = str(int(now) + 12*3600)
        value = f'{expires}.{self.signature(expires, peer)}'
        return f'quai_session={value}; Path=/; HttpOnly; SameSite=Strict; Max-Age=43200', 200
