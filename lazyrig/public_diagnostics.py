"""Public failure projections. Do not rewrite saved diagnostics or chat data."""
import re

CACHE_CODE = 'attention_cache_budget_exceeded'
_CACHE_ADVICE = 'OpenVINO could not reserve cache for the configured '
# Native errors embed the build agent's absolute source location. Preserve only
# the source filename and line for diagnosis. Do not apply this to model names,
# model paths, requests, generated text, or the contents of tool results.
_SOURCE = re.compile(
    r"""(?ix)(?<![\w:/\\])(?:[a-z]:[\\/]|\\\\|/(?!/))"""
    r"""[^\n\r<>"']*?[\\/]([\w.-]+\.(?:cpp|cxx|cc|hpp|hxx|cl|h|py|pyd|dll|dylib|so)(?::\d+)?)(?=[\s,:()"'\\]|$)"""
)
_INTERNAL = re.compile(r'\b(?:D8|D10|D11)(?:[ \t]+r\d+(?:\.\d+)?)?\b(?=\s+(?:patch|runtime|base|scope|worker|preflight|profile|pack|cache|source|draft|qualification|probe|device|placement|overlay)\b)', re.I)

# Match only identified native diagnostic phrases. Preserve the exception
# in local logs, and never parse a model identity or message as a diagnostic.
_NATIVE_MESSAGES = (
    (re.compile(r'\bD11 (?=prefix (?:identity space|caching requires|admission requires)|paired reuse requires|cannot (?:overwrite an existing prefix|append into a sealed)|requires a nonzero prefix|restore reported an unverified|reserved prompt identity|lost its single-owner|prompt-only reuse requires|prompt caching cannot share)'), 'K/V offload '),
    (re.compile(r'Private indexed prompt reuse requires the paired D11 policy'), 'Prompt reuse requires the matching K/V offload policy'),
    (re.compile(r'\bPrivate R4B (?=cache placement is restricted|compiled K/V geometry|expects FP16|host placement requires|USM host cache exceeds)'), 'K/V offload '),
    (re.compile(r'\bprivate R4B (?=cache placement|packed K/V precision)'), 'experimental '),
    (re.compile(r'\bInvalid R4B cache placement accounting'), 'Invalid K/V offload memory accounting'),
    (re.compile(r'\bpinned R4B operator inventory'), 'required attention operators'),
    (re.compile(r'\blr_d11_paired_prompt\.hpp\b'), 'prompt-reuse'),
    (re.compile(r'\blr_d10_host_activity\.hpp\b'), 'activity'),
)


def public_error(value):
    if not isinstance(value, str):
        return value
    if _CACHE_ADVICE in value:
        value = value.split('\nNative error:', 1)[0]
    value = _SOURCE.sub(r'\1', value)
    if 'D11' in value or 'R4B' in value or 'lr_d' in value:
        for pattern, description in _NATIVE_MESSAGES:
            value = pattern.sub(description, value)
    return _INTERNAL.sub('experimental', value)


def _diagnostics(value):
    """Only call with diagnostic subtrees, never whole messages or settings."""
    if isinstance(value, list):
        return [_diagnostics(item) for item in value]
    if isinstance(value, dict):
        return {key: (_diagnostics(item) if key not in {'model', 'model_id', 'alias'} else item)
                for key, item in value.items() if key != '_local_cache_error'}
    return public_error(value)


def public_job(job):
    """Project a job or event, including records written before this version."""
    if not isinstance(job, dict):
        return job
    row = dict(job)
    row.pop('_local_cache_error', None)
    for key in ('error', 'reason', 'placement_plan', 'placement_attempts', 'placement_events',
                'worker_diagnostics', 'preflight', 'sparse_kv_warning', 'storage_error'):
        if key in row:
            row[key] = _diagnostics(row[key])
    if not row.get('error_code') and isinstance(row.get('error'), str):
        # Older dashboard summaries omitted the top-level code.
        if (_CACHE_ADVICE in row['error'] or
                any(a.get('reason_code') == CACHE_CODE for a in row.get('placement_attempts') or ()
                    if isinstance(a, dict))):
            row['error_code'] = CACHE_CODE
    return row
