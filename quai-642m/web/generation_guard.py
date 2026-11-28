"""Conservative inference-only controls; do not change weights or force EOS."""
import re

VERSION = 'repetition-guard-v1'
ROLE = re.compile(r'(?:^|\n)[ \t]*(?:问|答|解|用户|助手|User|Assistant|Human)[ \t]*[:：]', re.I)
STRIP_ROLE = re.compile(r'^(?:问|答|用户|助手|User|Assistant|Human)[ \t]*[:：][ \t]*', re.I)
MARKERS = ('\n问：', '\n问:', '\n答：', '\n答:', '\n解：', '\n解:', '\n用户：', '\n助手：', '\nUser:', '\nAssistant:', '\nHuman:')
ENUM = re.compile(r'^(?:\d{1,2}[.、)）][ \t]+|[-*•][ \t]+)')


def language_span(text):
    # Repeated digits/operators are legitimate in arithmetic and are exempt.
    return sum(c.isalpha() for c in text) >= 4


def inspect_text(text, mode='qa'):
    """Return (visible end, reason, detail), or None. Preserve one copy of a loop."""
    if mode != 'raw':
        for match in ROLE.finditer(text):
            if match.start() > 0 and text[:match.start()].strip():
                return match.start(), 'turn_boundary', '模型开始生成新的问答角色标签'
    lines = list(re.finditer(r'[^\n]+', text))
    if len(lines) >= 2:
        last = lines[-2:]
        clean = [ENUM.sub('', STRIP_ROLE.sub('', x.group().strip())) for x in last]
        if clean[0] == clean[1] and sum(c.isalpha() for c in clean[0]) >= 8:
            return last[1].start(), 'repetition', '连续输出相同的完整文本行'
    if len(lines) >= 3:
        tail = lines[-3:]
        clean = [STRIP_ROLE.sub('', x.group().strip()) for x in tail]
        if clean[0] == clean[1] == clean[2] and len(clean[0]) >= 4 and language_span(clean[0]):
            return tail[1].start(), 'repetition', '连续三次输出相同文本行'
    # Check only the suffix: earlier intentional quotations do not end later prose.
    for width in range(4, min(96, len(text)//3)+1):
        unit = text[-width:]
        if language_span(unit) and text.endswith(unit*3):
            return len(text)-2*width, 'repetition', '相同文本片段连续循环三次'
    single = re.search(r'(.)\1{23,}$', text, re.S)
    if single and not single.group(1).isdigit():
        return len(text)-23, 'repetition', '单字符连续重复24次'
    return None


def safe_stream_prefix(text, mode='qa'):
    """Hold partial role labels and a possible duplicate line until disambiguated."""
    if mode != 'raw':
        lower = text.lower()
        for marker in MARKERS:
            for n in range(1, len(marker)):
                if lower.endswith(marker[:n].lower()):
                    return text[:-n]
    lines = list(re.finditer(r'[^\n]+', text))
    if len(lines) >= 2:
        previous = ENUM.sub('', STRIP_ROLE.sub('', lines[-2].group().strip()))
        partial = ENUM.sub('', STRIP_ROLE.sub('', lines[-1].group().strip()))
        if language_span(previous) and partial and previous.startswith(partial):
            return text[:lines[-1].start()].rstrip()
    return text


def repeated_token_ids(tokens, size=4):
    """Adaptive intervention only after a generated four-token phrase recurs."""
    if len(tokens) < 2*size:
        return set()
    tail = tuple(tokens[-size:])
    if any(tuple(tokens[i:i+size]) == tail for i in range(len(tokens)-2*size+1)):
        return set(tail)
    return set()


def apply_loop_penalty(logits, tokens, tokenizer, penalty=1.1):
    ids = repeated_token_ids(tokens)
    ids.discard(tokenizer.eos_token_id)
    ids.discard(tokenizer.bos_token_id)
    # Never penalize numeric tokens, punctuation, or the input prompt.
    ids = [i for i in ids if (lambda s: not any(c.isdigit() for c in s) and any(c.isalpha() for c in s))(tokenizer.decode([i], skip_special_tokens=False))]
    for i in ids:
        value = logits[i]
        logits[i] = value * penalty if float(value) < 0 else value / penalty
    return bool(ids)
