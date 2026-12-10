"""Follow this finite crawl run, export complete records and rerun matching."""
import json
import subprocess
import sys
import time

import crawl_official_publisher_catalogs as catalog


def update():
    base = catalog.DEFAULT_CACHE
    progress = {}
    for path in (base / 'progress').glob('*.json'):
        progress[path.stem] = json.loads(path.read_text(encoding='utf-8'))
    counts = {}
    for path in (base / 'normalized').glob('*.jsonl'):
        records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
                   if line.strip()]
        records = [r for r in records if r.get('title') != 'Page Not Found']
        fields = ('title', 'author', 'genre', 'synopsis', 'source_url')
        complete = [r for r in records if all(r.get(key) for key in fields)]
        catalog.write_jsonl(base / 'complete' / path.name, complete)
        counts[path.stem] = {'records': len(records), 'complete': len(complete),
                            'missing': {key: sum(not r.get(key) for r in records)
                                        for key in fields}}
    result = subprocess.run([sys.executable, str(catalog.ROOT / 'scripts/match_publisher_catalog_by_reference.py')],
                            capture_output=True, encoding='utf-8', errors='replace', check=False)
    report = {'updated_at': catalog.utc_now(), 'sources': counts, 'progress': progress,
              'matcher_exit_code': result.returncode,
              'matcher_result': result.stdout[-4000:], 'matcher_error': result.stderr[-2000:]}
    catalog.atomic_write(base / 'full_run_report.json',
                         json.dumps(report, ensure_ascii=False, indent=2).encode('utf-8'))
    return progress


if __name__ == '__main__':
    while True:
        states = update()
        if len(states) >= 3 and all(s.get('status') not in ('running', 'discovering')
                                    for s in states.values()):
            break
        time.sleep(60)
