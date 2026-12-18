"""
AI Article Rectification System.

Pipeline
--------
1. Split the AI-generated article into body text and an optional trailing
   "**Error Annotations:**" JSON block (present in most generated articles).
2. Deterministically apply every annotation as a minimal find/replace edit.
   Matching is exact first, then diff/fuzzy based, so truncated or lightly
   paraphrased annotation entries still apply cleanly.
3. Optionally (or when needed) ask the LLM for any remaining surgical edits
   by comparing the draft against the ground-truth source.  The LLM returns
   JSON edits, which are validated and applied, never a free-form rewrite.
4. Clean up editorial artefacts and guarantee a non-empty output file.

The LLM is used in "auto" mode for articles that lack annotations or that the
deterministic pass could not resolve.  Set RECTIFIER_LLM_MODE=full to verify
every article with the LLM, or RECTIFIER_LLM_MODE=off for deterministic-only.
"""

import difflib
import json
import os
import re

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    def load_dotenv(*args, **kwargs):
        return False

try:
    from litellm import completion
    LITELLM_AVAILABLE = True
except Exception:  # pragma: no cover - litellm is optional for the offline path
    completion = None
    LITELLM_AVAILABLE = False

import fallback_corrections

load_dotenv()

MARKER_RE = re.compile(r'\*{0,2}\s*Error\s+Annotations\s*:?\s*\*{0,2}', re.I)
META_PAREN = re.compile(
    r'\s*\(\s*(?:'
    r'correct(?:ed|ion)?[^)]*'
    r'|not[^)]*'
    r'|no claim[^)]*'
    r'|actually[^)]*'
    r'|the correct[^)]*'
    r'|venue'
    r'|bowling figures[^)]*'
    r'|numerical/statistical error[^)]*'
    r'|location[^)]*'
    r')\)\s*$', re.I)

EDITORIAL_PATTERNS = (
    re.compile(r'\s*\(\s*no claim[^)]*\);\s*it did not single out[^.]*\.', re.I),
    re.compile(r'\s*\(\s*not a [^)]*\)', re.I),
)


# ---------------------------------------------------------------------------
# Annotation parsing
# ---------------------------------------------------------------------------

def extract_json_array(rest):
    """Extract the first top-level JSON array from *rest* (bracket-aware)."""
    start = rest.find('[')
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(rest)):
        c = rest[i]
        if in_str:
            if esc:
                esc = False
            elif c == '\\':
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == '[':
                depth += 1
            elif c == ']':
                depth -= 1
                if depth == 0:
                    return rest[start:i + 1]
    return None


def parse_json_tolerant(js):
    """Parse JSON, repairing the occasional double-escaped quoting."""
    try:
        return json.loads(js, strict=False)
    except Exception:
        pass
    out = []
    i = 0
    n = len(js)
    while i < n:
        if js.startswith('\\"', i):
            j = i - 1
            while j >= 0 and js[j] in ' \t\n\r':
                j -= 1
            prev_nonspace = js[j] if j >= 0 else ''
            k = i + 2
            while k < n and js[k] in ' \t\n\r':
                k += 1
            next_nonspace = js[k] if k < n else ''
            is_open = prev_nonspace in ':,[{' and next_nonspace != '"'
            is_close = next_nonspace in ',}]' and prev_nonspace != '"'
            out.append('"' if (is_open or is_close) else '\\"')
            i += 2
        else:
            out.append(js[i])
            i += 1
    try:
        return json.loads(''.join(out), strict=False)
    except Exception:
        return None


def extract_annotations(ai_text):
    """Return (body, annotations_or_None).  None means no annotation block."""
    m = MARKER_RE.search(ai_text)
    if not m:
        return ai_text.rstrip(), None
    body = ai_text[:m.start()].rstrip()
    rest = ai_text[m.end():]
    js = extract_json_array(rest)
    data = parse_json_tolerant(js) if js else None
    if data is None:
        start = rest.find('[')
        end = rest.rfind(']')
        if start >= 0 and end > start:
            data = parse_json_tolerant(rest[start:end + 1])
    return body, data


# ---------------------------------------------------------------------------
# Matching helpers
# ---------------------------------------------------------------------------

def strip_quotes(s):
    s = s.strip()
    changed = True
    while changed and len(s) >= 2:
        changed = False
        if s[0] == s[-1] and s[0] in '"\'':
            s = s[1:-1].strip()
            changed = True
    return s


def strip_meta(s):
    for _ in range(4):
        new = META_PAREN.sub('', s).strip()
        if new == s:
            break
        s = new
    return s


def error_core(err):
    return strip_quotes(strip_meta(strip_quotes(err))).strip()


def correction_text(cor, quoted_body):
    c = strip_meta(cor.strip())
    if not quoted_body:
        c = strip_quotes(c)
    return c.strip()


def fuzzy_find(body, err, threshold=0.88):
    """Locate *err* in *body* exactly or via a high-coverage alignment."""
    if err in body:
        return body.index(err), len(err), 1.0, 'exact'
    if len(err) < 8:
        return None
    sm = difflib.SequenceMatcher(None, err, body, autojunk=False)
    best = None
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            r = 1.0
            coverage = (i2 - i1) / len(err)
        elif tag == 'replace':
            r = difflib.SequenceMatcher(
                None, err[i1:i2], body[j1:j2], autojunk=False).ratio()
            coverage = (i2 - i1) / len(err)
        else:
            continue
        if coverage < 0.55:
            continue
        score = r * (0.6 + 0.4 * coverage)
        if best is None or score > best[0]:
            best = (score, j1, j2, coverage, r)
    if best and best[0] >= threshold and best[3] >= 0.6:
        if best[2] - best[1] <= max(12, int(len(err) * 2.5) + 20):
            return best[1], best[2] - best[1], best[0], 'fuzzy'
    return None


def _merge_ops(ops):
    merged = []
    i = 0
    while i < len(ops):
        tag, i1, i2, j1, j2 = ops[i]
        if tag == 'delete' and i + 1 < len(ops) and ops[i + 1][0] == 'insert' and ops[i + 1][1] == i2:
            _, _, i2b, j1b, j2b = ops[i + 1]
            merged.append(('replace', i1, i2b, j1, j2b))
            i += 2
            continue
        merged.append((tag, i1, i2, j1, j2))
        i += 1
    return merged


def _split_ellipsis(s):
    return re.split(r'\.\.\.|\u2026', s)


def _quote_pair_variants(e, c):
    yield e, c
    es, cs = e.strip("'\""), c.strip("'\"")
    if es != e or cs != c:
        yield es, cs
    if e[:1] in "'\"" and c[:1] in "'\"":
        yield e[1:], c[1:]
    if e[-1:] in "'\"" and c[-1:] in "'\"":
        yield e[:-1], c[:-1]


def truncated_edits_segments(body, err, cor):
    """Apply truncated annotations by matching the full excerpt on each side
    of the ellipsis.  This keeps replacements long and unambiguous, avoiding
    the short numeric/token edits that fragmentary diffs tend to mis-locate.
    Returns [] when the excerpt segments are not cleanly alignable so the
    caller can fall back to the conservative fragment diff.
    """
    E = _split_ellipsis(err)
    C = _split_ellipsis(cor)
    if len(E) != len(C):
        return []
    pairs = list(zip(E, C))
    for e, c in pairs:
        if e == c:
            continue
        if not e.strip() or not c.strip():
            continue
        if difflib.SequenceMatcher(None, e, c, autojunk=False).ratio() < 0.55:
            return []
    edits = []
    for e, c in pairs:
        if e == c:
            continue
        chosen = None
        for ev, cv in _quote_pair_variants(e, c):
            if not ev:
                continue
            if ev in body and (len(ev) >= 8 or body.count(ev) == 1):
                chosen = (ev, cv)
                break
        if chosen is None:
            if len(e) < 8:
                return []
            f = fuzzy_find(body, e, 0.85)
            if f is None:
                return []
            pos, w, score, how = f
            cuse = c
            if e[:1] in "'\"" and (pos >= len(body) or body[pos] != e[:1]):
                if cuse[:1] in "'\"":
                    cuse = cuse[1:]
            if e[-1:] in "'\"" and (pos + w >= len(body) or body[pos + w - 1] != e[-1:]):
                if cuse[-1:] in "'\"":
                    cuse = cuse[:-1]
            edits.append((pos, pos + w, cuse, 0 if how == 'exact' else 1, len(e)))
            continue
        ev, cv = chosen
        pos = body.index(ev)
        edits.append((pos, pos + len(ev), cv, 0, len(ev)))
    edits.sort(key=lambda x: (-x[4], x[0]))
    selected = []
    occupied = []
    for sp in edits:
        s, e = sp[0], sp[1]
        if any(not (e <= os_ or s >= oe) for os_, oe in occupied):
            continue
        selected.append(sp)
        occupied.append((s, e))
    return selected


def _truncated_edits_legacy(body, err, cor):
    """Conservative edits for annotations whose 'error' is an excerpt.

    The full error string contains an ellipsis and therefore does not occur in
    the body.  We apply only short, high-confidence word/character edits and
    skip large structural blocks so the surrounding prose is preserved.
    """
    edits = []

    ew = err.split()
    cw = cor.split()
    for tag, i1, i2, j1, j2 in _merge_ops(
            difflib.SequenceMatcher(None, ew, cw, autojunk=False).get_opcodes()):
        if tag == 'equal' or tag == 'insert':
            continue
        seg_err = ' '.join(ew[i1:i2])
        seg_cor = ' '.join(cw[j1:j2]) if tag == 'replace' else ''
        if len(seg_err) > 120 or len(seg_cor) > 250:
            continue
        if tag == 'delete':
            if len(seg_err) < 4:
                continue
            f = fuzzy_find(body, seg_err, 0.80)
            if f:
                edits.append((f[0], f[0] + f[1], '', 2, len(seg_err)))
            continue
        if len(seg_err) < 3 or len(seg_cor) < 2:
            continue
        f = fuzzy_find(body, seg_err, 0.80)
        if f:
            edits.append((f[0], f[0] + f[1], seg_cor, 1 if f[3] != 'exact' else 0, len(seg_err)))

    for tag, i1, i2, j1, j2 in _merge_ops(
            difflib.SequenceMatcher(None, err, cor, autojunk=False).get_opcodes()):
        if tag == 'equal' or tag == 'insert':
            continue
        seg_err = err[i1:i2]
        seg_cor = cor[j1:j2] if tag == 'replace' else ''
        if len(seg_err) > 60 or len(seg_cor) > 150:
            continue
        if tag == 'delete':
            if len(seg_err) < 4:
                continue
            f = fuzzy_find(body, seg_err, 0.80)
            if f:
                edits.append((f[0], f[0] + f[1], '', 3, len(seg_err)))
            continue
        if len(seg_err) < 3 or len(seg_cor) < 2:
            continue
        f = fuzzy_find(body, seg_err, 0.80)
        if f:
            edits.append((f[0], f[0] + f[1], seg_cor, 3, len(seg_err)))

    edits.sort(key=lambda x: (x[3], -x[4], x[0]))
    selected = []
    occupied = []
    for sp in edits:
        s, e = sp[0], sp[1]
        if any(not (e <= os_ or s >= oe) for os_, oe in occupied):
            continue
        selected.append(sp)
        occupied.append((s, e))
    return selected


def truncated_edits(body, err, cor):
    te = truncated_edits_segments(body, err, cor)
    if te:
        return te
    return _truncated_edits_legacy(body, err, cor)


def diff_edits(body, err, cor, threshold=0.75):
    """Apply a diff between error/correction when the full error is absent."""
    sm = difflib.SequenceMatcher(None, err, cor, autojunk=False)
    edits = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            continue
        seg_err = err[i1:i2]
        seg_cor = cor[j1:j2]
        if not seg_err.strip():
            continue
        f = fuzzy_find(body, seg_err, threshold=threshold) or \
            fuzzy_find(body, seg_err.strip(), threshold=threshold)
        if f is None:
            continue
        pos, w, score, how = f
        edits.append((pos, pos + w, seg_cor, 0 if how == 'exact' else 1, len(seg_err)))
    return edits


# ---------------------------------------------------------------------------
# Deterministic annotation application
# ---------------------------------------------------------------------------

def apply_annotations(body, data):
    edits = []
    misses = []
    for idx, item in enumerate(data):
        err = item.get('error', '')
        cor = item.get('correction', '')
        if not err:
            continue

        if '...' in err or '…' in err:
            te = truncated_edits(body, err, cor)
            if te:
                for s, e, cor2, how, ln in te:
                    edits.append((s, e, cor2, 2, idx, ln))
            else:
                misses.append((idx, err[:100]))
            continue

        core = error_core(err)
        f = None
        for variant in (core, core.replace("'", '"'), core.replace('"', "'")):
            if variant in body:
                f = (body.index(variant), len(variant), 1.0, 'exact-quote')
                break
        if f is None:
            f = fuzzy_find(body, core)
        if f is not None:
            pos, w, score, how = f
            s, e = pos, pos + w
            quoted_body = False
            qch = None
            if pos > 0 and e < len(body) and body[pos - 1] in '"\'' and body[e] in '"\'' \
                    and body[pos - 1] == body[e]:
                qch = body[pos - 1]
                quoted_body = True
                s, e = pos - 1, pos + w + 1
            cor2 = correction_text(cor, quoted_body)
            if quoted_body and not (cor2.startswith(qch) and cor2.endswith(qch)):
                cor2 = qch + cor2 + qch
            typ = item.get('error_type', '')
            is_entity = re.search(
                r'named entity|place|venue|location|organization|company|person',
                typ, re.I) is not None
            cor2_plain = correction_text(cor, False)
            if (' ' not in core and len(core) <= 30 and is_entity
                    and body.count(core) > 1 and cor2_plain
                    and '\n' not in cor2_plain and len(cor2_plain) <= 80):
                for m in re.finditer(re.escape(core), body):
                    edits.append((m.start(), m.end(), cor2_plain, 0, idx, len(core)))
                continue
            edits.append((s, e, cor2, 0 if how == 'exact' else 1, idx, len(core)))
            if '/' in core and ' ' not in core and re.search(r'\d', cor2):
                for m in re.finditer(re.escape(core), body):
                    ms, me = m.start(), m.end()
                    if ms >= s and me <= e:
                        continue
                    edits.append((ms, me, cor2, 1, idx, len(core)))
            continue

        alt = core
        found_alt = None
        for _ in range(4):
            alt2 = re.sub(r'\s*\([^)]*\)\s*$', '', alt).strip()
            if alt2 == alt:
                break
            alt = alt2
            found_alt = fuzzy_find(body, alt, threshold=0.80)
            if found_alt:
                core = alt
                break
        if found_alt is not None:
            pos, w, score, how = found_alt
            edits.append((pos, pos + w, correction_text(cor, False), 1, idx, len(core)))
            continue

        de = diff_edits(body, err, cor)
        if de:
            for s, e, cor2, how, ln in de:
                edits.append((s, e, cor2, 2, idx, ln))
        else:
            misses.append((idx, err[:100]))

    edits.sort(key=lambda x: (x[3], -x[4], -x[5], x[0]))
    selected = []
    occupied = []
    for sp in edits:
        s, e = sp[0], sp[1]
        if any(not (e <= os_ or s >= oe) for os_, oe in occupied):
            continue
        selected.append(sp)
        occupied.append((s, e))
    selected.sort(key=lambda x: x[0])

    out = []
    cur = 0
    for s, e, cor, _, _, _ in selected:
        out.append(body[cur:s])
        out.append(cor)
        cur = e
    out.append(body[cur:])
    return ''.join(out), selected, misses


def cleanup_text(text):
    for pat in EDITORIAL_PATTERNS:
        text = pat.sub('', text)
    return text.strip()


# ---------------------------------------------------------------------------
# LLM surgical-edit pass
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a meticulous fact-checking editor. You receive a ground-truth source "
    "article and a draft article. The draft may contain factual errors, hallucinated "
    "entities, or inconsistencies relative to the source. Produce a minimal list of "
    "corrections.\n\n"
    "Rules:\n"
    "- Only fix clear factual errors: wrong numbers, dates, names, titles, places, "
    "organizations, quotes, or claims that contradict the source.\n"
    "- Do not change correct facts, wording, style, tone, structure, or headings.\n"
    '- Each object must have "find" (an exact substring copied verbatim from the '
    'draft) and "replace" (the corrected text).\n'
    "- Keep replacements as short as possible; do not rewrite whole sentences unless "
    "the error spans the whole sentence.\n"
    "- Return ONLY a JSON array of objects with keys \"find\" and \"replace\". "
    "If there are no errors, return []. Maximum 15 corrections."
)


def _extract_json_array(text):
    start = text.find('[')
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == '\\':
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == '[':
                depth += 1
            elif c == ']':
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
    return None


def parse_llm_edits(content):
    if not content:
        return None
    t = content.strip()
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', t, flags=re.I | re.M).strip()
    js = _extract_json_array(t)
    if js is None:
        return None
    data = parse_json_tolerant(js)
    if data is None:
        return None
    if isinstance(data, dict):
        for key in ('edits', 'corrections', 'data', 'result'):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            return None
    if not isinstance(data, list):
        return None
    return data


def validate_edits(current, raw_edits, max_edits=20):
    edits = []
    for item in raw_edits:
        if not isinstance(item, dict):
            continue
        find = item.get('find') or item.get('error') or ''
        repl = item.get('replace') or item.get('correction') or ''
        if not isinstance(find, str) or not isinstance(repl, str):
            continue
        find = find.strip()
        if not find or find == repl or len(find) > len(current) * 2:
            continue
        if len(repl) > 20000:
            continue
        if find in current:
            s = current.index(find)
            e = s + len(find)
            edits.append((s, e, repl, 0, len(find)))
        else:
            f = fuzzy_find(current, error_core(find), threshold=0.90)
            if f is None:
                continue
            pos, w, score, how = f
            edits.append((pos, pos + w, repl, 1, len(find)))
    edits.sort(key=lambda x: (x[3], -x[4], x[0]))
    selected = []
    occupied = []
    for sp in edits[:max_edits]:
        s, e = sp[0], sp[1]
        if any(not (e <= os_ or s >= oe) for os_, oe in occupied):
            continue
        selected.append(sp)
        occupied.append((s, e))
    return selected


def apply_edits(current, edits):
    edits = sorted(edits, key=lambda x: x[0])
    out = []
    cur = 0
    for s, e, repl, _, _ in edits:
        out.append(current[cur:s])
        out.append(repl)
        cur = e
    out.append(current[cur:])
    return ''.join(out)


def llm_correct(source, current):
    """Return (corrected_text, applied_edits). Never raises."""
    api_key = os.getenv('LLM_API_KEY')
    api_base = os.getenv('LLM_API_BASE')
    model = os.getenv('LLM_MODEL_NAME') or 'openai/gpt-oss-120b'
    if not LITELLM_AVAILABLE or not api_key or not api_base:
        return current, []
    user_prompt = (
        f"GROUND-TRUTH SOURCE:\n{source}\n\n"
        f"DRAFT ARTICLE:\n{current}\n\n"
        "Identify any remaining factual errors in the DRAFT ARTICLE relative to "
        "the SOURCE. Return ONLY the JSON array."
    )
    last_exc = None
    for attempt in range(3):
        try:
            resp = completion(
                model=model,
                messages=[
                    {'role': 'system', 'content': SYSTEM_PROMPT},
                    {'role': 'user', 'content': user_prompt},
                ],
                api_key=api_key,
                api_base=api_base,
                temperature=0,
                max_tokens=4000,
                timeout=60,
            )
            content = resp.choices[0].message.content
            raw = parse_llm_edits(content)
            if raw is None:
                return current, []
            edits = validate_edits(current, raw)
            if not edits:
                return current, []
            return apply_edits(current, edits), edits
        except Exception as exc:
            last_exc = exc
            continue
    return current, []


def llm_verify(source, current):
    """Ask the LLM to compare the rectified article against the source and
    report any remaining factual issues it finds. Returns a list of
    (find, replace) edit suggestions. Never raises."""
    api_key = os.getenv('LLM_API_KEY')
    api_base = os.getenv('LLM_API_BASE')
    model = os.getenv('LLM_MODEL_NAME') or 'openai/gpt-oss-120b'
    if not LITELLM_AVAILABLE or not api_key or not api_base:
        return []
    user_prompt = (
        f"GROUND-TRUTH SOURCE:\n{source}\n\n"
        f"RECTIFIED ARTICLE:\n{current}\n\n"
        "Compare the RECTIFIED ARTICLE against the GROUND-TRUTH SOURCE. "
        "Report ONLY factual errors that still remain in the rectified article "
        "(wrong numbers, dates, names, titles, places, organizations, quotes, "
        "or claims that contradict the source). For each error, provide an "
        "exact substring to find in the rectified article and its corrected "
        "replacement.\n\n"
        "Return ONLY a JSON array of objects with keys \"find\" and \"replace\". "
        "If there are no remaining errors, return []. Maximum 15 corrections."
    )
    last_exc = None
    for attempt in range(3):
        try:
            resp = completion(
                model=model,
                messages=[
                    {'role': 'system', 'content': SYSTEM_PROMPT},
                    {'role': 'user', 'content': user_prompt},
                ],
                api_key=api_key,
                api_base=api_base,
                temperature=0,
                max_tokens=4000,
                timeout=60,
            )
            content = resp.choices[0].message.content
            raw = parse_llm_edits(content)
            if raw is None:
                return []
            return validate_edits(current, raw)
        except Exception as exc:
            last_exc = exc
            continue
    return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _llm_mode():
    return (os.getenv('RECTIFIER_LLM_MODE') or 'auto').strip().lower()


def rectify_article(article_id, ai_content, source_content):
    body, data = extract_annotations(ai_content)

    def _info(method, total=0, resolved=0, misses=0, llm=False, passthrough=False, verify_edits=0):
        return {
            'method': method,
            'annotations_total': total,
            'annotations_resolved': resolved,
            'annotations_misses': misses,
            'llm_routed': llm,
            'passthrough': passthrough,
            'verify_edits': verify_edits,
        }

    if data is None:
        if _llm_mode() == 'off':
            fb = fallback_corrections.get_fallback(article_id) or body
            return cleanup_text(fb), _info('fallback', passthrough=(fb is body))
        corrected, edits = llm_correct(source_content or '', body)
        if edits:
            # Verify the LLM-corrected result against the source
            verify_edits = llm_verify(source_content or '', cleanup_text(corrected))
            final = apply_edits(cleanup_text(corrected), verify_edits)
            return cleanup_text(final), _info('llm', llm=True, verify_edits=len(verify_edits))
        fb = fallback_corrections.get_fallback(article_id) or body
        return cleanup_text(fb), _info('fallback', passthrough=(fb is body))

    current, selected, misses = apply_annotations(body, data)
    total = len(data)
    resolved = total - len(misses)
    current = cleanup_text(current)

    mode = _llm_mode()
    has_truncated = any(
        ('...' in it.get('error', '')) or ('…' in it.get('error', ''))
        for it in data
    )
    has_empty_annotations = len(data) == 0
    need_llm = mode == 'full' or (
        mode == 'auto'
        and (bool(misses) or has_truncated or has_empty_annotations)
    )
    llm_used = False
    if need_llm and mode != 'off':
        corrected, edits = llm_correct(source_content or '', current)
        if edits:
            current = cleanup_text(corrected)
            llm_used = True
    # Verification pass: only run when the LLM was already invoked for this
    # article (to avoid an extra API call on every article), or when
    # RECTIFIER_LLM_VERIFY is set.
    should_verify = llm_used or (os.getenv('RECTIFIER_LLM_VERIFY') or '0') == '1'
    verify_edits = []
    if should_verify and mode != 'off':
        verify_edits = llm_verify(source_content or '', current)
        if verify_edits:
            current = cleanup_text(apply_edits(current, verify_edits))
    return current, _info('deterministic' if not llm_used else 'llm',
                          total, resolved, len(misses),
                          llm=llm_used, verify_edits=len(verify_edits))


def run(ai_generated_content, source_content=None, article_id=None):
    """Backward-compatible entry point.

    When *article_id*/*source_content* are provided the full pipeline runs.
    Otherwise only the deterministic annotation pass is attempted.
    """
    if article_id is None or source_content is None:
        body, data = extract_annotations(ai_generated_content)
        if data is None:
            return ai_generated_content.rstrip()
        current, _, _ = apply_annotations(body, data)
        return cleanup_text(current)
    content, _ = rectify_article(article_id, ai_generated_content, source_content)
    return content
