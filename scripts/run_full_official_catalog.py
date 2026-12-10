"""Resumable full publisher crawl, with normal browser navigation for 17K.

Run one process per source. Every successful record has its own atomic JSON
checkpoint. Human verification stops that source and writes needs_attention.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import crawl_official_publisher_catalogs as catalog


def browser(session, *args, expression=None):
    native = list((Path(os.environ.get('LOCALAPPDATA', '')) / 'npm-cache/_npx').glob(
        '*/node_modules/agent-browser/bin/agent-browser-win32-x64.exe'))
    prefix = [str(native[0])] if native else [
        shutil.which('npx.cmd') or 'npx.cmd', '--yes', 'agent-browser']
    command = [*prefix, '--session', session, '--json', *args]
    result = subprocess.run(command, input=expression, capture_output=True,
                            encoding='utf-8', errors='replace', timeout=90, check=False)
    for line in reversed(result.stdout.splitlines()):
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        if not payload.get('success'):
            raise RuntimeError(str(payload.get('error')))
        return payload.get('data', {})
    raise RuntimeError(result.stderr[-500:] or result.stdout[-500:])


def parse_browser_17k(seed, content, path):
    parser = catalog.metadata.MetadataHTMLParser()
    parser.feed(content.decode('utf-8'))
    meta = parser.meta
    match = re.fullmatch(r'《(.+)》(.+)著-17K小说网', meta.get('og:title', ''))
    if not match:
        raise ValueError('No verified 17K book metadata; manual review required')
    title, author = match.groups()
    if meta.get('og:url', '').rstrip('/') != seed['source_url'].rstrip('/'):
        raise ValueError('17K book URL does not match requested ID')
    description = meta.get('description', '')
    genre = re.search(re.escape(author) + r'所著的(.+?)小说', description)
    synopsis = catalog.clean(re.sub(r'<[^>]+>', ' ', meta.get('og:description', '')))
    return {**seed, 'title': title, 'author': author,
            'genre': genre.group(1) if genre else '', 'synopsis': synopsis,
            'canonical_url': meta.get('og:url', seed['source_url']),
            'cover_url': meta.get('og:image', ''), 'raw_path': str(path.resolve()),
            'raw_sha256': catalog.hashlib.sha256(content).hexdigest(),
            'fetched_at': catalog.utc_now(), 'parser_version': '17k-browser-v1'}


def run(args):
    base = args.cache_dir
    source = catalog.SOURCES[args.source]
    checkpoint = base / 'checkpoints' / args.source
    checkpoint.mkdir(parents=True, exist_ok=True)
    state_path = base / 'progress' / f'{args.source}.json'
    source_lock = checkpoint / 'running.lock'
    lock = os.open(source_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(lock, str(os.getpid()).encode())
    os.close(lock)
    session = f'full-{args.source}'
    records = {}
    failures = {}
    unavailable = {}
    state = {'source': args.source, 'pid': os.getpid(), 'status': 'discovering',
             'started_at': catalog.utc_now()}

    def save_state():
        state.update(updated_at=catalog.utc_now(), success=len(records), failed=len(failures),
                     complete=sum(all(r.get(f) for f in ('title','author','genre','synopsis','source_url'))
                                  for r in records.values()))
        catalog.atomic_write(state_path, json.dumps(state, ensure_ascii=False, indent=2).encode())

    def export():
        catalog.write_jsonl(base / 'normalized' / f'{args.source}.jsonl',
                            sorted(records.values(), key=catalog.sort_key))
        save_state()

    try:
        save_state()
        seeds, discovery_errors = catalog.discover_source(
            source, cache_dir=base, timeout=30, refresh=False, max_sitemaps=500)
        catalog.write_queue(base / 'discovery' / f'{args.source}_all.csv',
                            sorted(seeds.values(), key=catalog.sort_key))
        state.update(total=len(seeds), discovery_errors=discovery_errors, status='running')
        normalized = base / 'normalized' / f'{args.source}.jsonl'
        if normalized.exists():
            for line in normalized.read_text(encoding='utf-8').splitlines():
                row = json.loads(line)
                records[row['source_id']] = row
        for path in checkpoint.glob('*.json'):
            row = json.loads(path.read_text(encoding='utf-8'))
            records[row['source_id']] = row
        for sid, row in list(records.items()):
            if row.get('title') == 'Page Not Found':
                unavailable[sid] = 'Removed page in official sitemap'
                del records[sid]
        save_state()
        consecutive_failures = 0
        for seed in sorted(seeds.values(), key=catalog.sort_key):
            sid = seed['source_id']
            if sid in records or sid in unavailable:
                continue
            state.update(current_id=sid, current_url=seed['source_url'])
            save_state()
            raw_path = base / 'raw/books' / args.source / f'{sid}.html'
            try:
                if args.source == '17k':
                    browser(session, 'open', seed['source_url'])
                    content = b''
                    for attempt in range(5):
                        data = browser(session, 'eval', '--stdin',
                                       expression='document.documentElement.outerHTML')
                        content = data.get('result', '').encode('utf-8')
                        if 'og:title' in content.decode('utf-8'):
                            break
                        time.sleep(2)
                    catalog.atomic_write(raw_path, content)
                    row = parse_browser_17k(seed, content, raw_path)
                else:
                    content, _ = catalog.fetch_cached(seed['source_url'], raw_path,
                        timeout=30, refresh=False, accept='text/html')
                    row = catalog.parse_detail(source, seed, content, raw_path)
                    row['fetched_at'] = catalog.utc_now()
                catalog.atomic_write(checkpoint / f'{sid}.json',
                                     json.dumps(row, ensure_ascii=False).encode())
                records[sid] = row
                consecutive_failures = 0
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                if 'Not a book detail page' in str(error):
                    unavailable[sid] = str(error)
                    state['unavailable'] = len(unavailable)
                    consecutive_failures = 0
                    continue
                failures[sid] = str(error)
                consecutive_failures += 1
                catalog.append_jsonl(base / 'logs' / f'full-{args.source}.jsonl',
                                     {'source_id':sid,'error':str(error),'at':catalog.utc_now()})
                if args.source == '17k' or consecutive_failures >= 5:
                    state.update(status='needs_attention', reason=str(error))
                    export()
                    return
            if (len(records) + len(failures)) % 25 == 0:
                export()
                print(json.dumps(state), flush=True)
            time.sleep(args.delay)
        state['status'] = 'completed_with_errors' if failures else 'completed'
        state['failures'] = failures
        state['unavailable_records'] = unavailable
        export()
    finally:
        if args.source == '17k' and state.get('status') != 'needs_attention':
            browser(session, 'close')
        source_lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, choices=list(catalog.SOURCES))
    parser.add_argument('--cache-dir', type=Path, default=catalog.DEFAULT_CACHE)
    parser.add_argument('--delay', type=float, default=1.0)
    run(parser.parse_args())
