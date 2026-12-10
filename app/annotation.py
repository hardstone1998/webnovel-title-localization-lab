"""Local-only manual annotation workbench, independent of model API configuration."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'data/processed/reward/deepseek_flash_preannotation_500_20261104'
DB = ROOT / 'data/private/manual_annotation_100/annotations.sqlite'
RUBRIC = ROOT / 'docs/manual_annotation_scoring_rubric_v1_draft.md'
STATIC = Path(__file__).parent / 'annotation_static'
DIMS = ('semantic_fidelity', 'natural_english', 'genre_tone_fit', 'target_market_fit',
        'reader_appeal', 'memorability_distinctiveness', 'clarity_concision', 'integrity_safety')
NAMES = ('语义忠实度', '英文自然度', '类型与基调适配', '目标市场适配',
         '读者吸引力', '记忆性与辨识度', '清晰简洁度', '诚信与风险控制')
QUESTIONS = ('标题已表达的主张是否与作品的核心锚点准确对应？', '语法、搭配和语域是否自然？',
             '是否形成正确的题材、受众和情绪预期？', '是否适合声明的市场与平台参照？',
             '是否提供真实、清楚的阅读承诺？', '是否形成易记、可识别的作品标识？',
             '是否一读易懂、重点突出、信息安排有效？', '是否避免有证据的误导、夸大和剧透？')


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def reviewer_id(value: str) -> str:
    value = value.strip()
    if not value or len(value) > 80 or any(ord(c) < 32 for c in value):
        raise HTTPException(422, '请填写 1–80 字符的标注员名称。')
    return value


class Dimension(BaseModel):
    model_config = ConfigDict(extra='forbid')
    score: StrictInt | None = Field(default=None, ge=1, le=10)
    status: Literal['pending', 'scored', 'unjudgeable'] = 'pending'
    rationale: str = Field(default='', max_length=5000)
    evidence: str = Field(default='', max_length=5000)
    confidence: Literal['high', 'medium', 'low'] | None = None

    @model_validator(mode='after')
    def coherent_score(self):
        if (self.status == 'scored') != (self.score is not None):
            raise ValueError('有分数时须为 scored；待评与无法判断时分数须为空。')
        return self


class Review(BaseModel):
    model_config = ConfigDict(extra='forbid')
    reviewer: str = Field(min_length=1, max_length=80)
    revision: StrictInt = Field(default=0, ge=0)
    status: Literal['draft', 'submitted'] = 'draft'
    prefill_version: Literal['deepseek-flash-v1'] | None = None
    validity: Literal['valid', 'invalid', 'uncertain'] | None = None
    validity_evidence: str = Field(default='', max_length=5000)
    notes: str = Field(default='', max_length=10000)
    dimensions: dict[str, Dimension] = Field(default_factory=dict)

    @model_validator(mode='after')
    def complete_submission(self):
        if set(self.dimensions) - set(DIMS):
            raise ValueError('包含未知评分维度。')
        if self.status == 'submitted':
            if self.validity is None or not self.validity_evidence.strip():
                raise ValueError('提交前请完成有效性判断及其依据。')
            for code, name in zip(DIMS, NAMES):
                dim = self.dimensions.get(code)
                if dim is None or dim.status == 'pending':
                    raise ValueError(f'请完成「{name}」或注明无法判断。')
                if not dim.rationale.strip() or not dim.evidence.strip() or dim.confidence is None:
                    raise ValueError(f'请填写「{name}」的理由、证据和置信度。')
        return self


class Reveal(BaseModel):
    model_config = ConfigDict(extra='forbid')
    reviewer: str = Field(min_length=1, max_length=80)


class Store:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=20)
        conn.row_factory = sqlite3.Row
        try:
            conn.executescript('''
            CREATE TABLE IF NOT EXISTS reviews (
              batch TEXT, reviewer TEXT, annotation_id TEXT, revision INTEGER,
              body TEXT, updated_at TEXT, PRIMARY KEY(batch,reviewer,annotation_id));
            CREATE TABLE IF NOT EXISTS history (
              batch TEXT, reviewer TEXT, annotation_id TEXT, revision INTEGER, body TEXT, updated_at TEXT);
            CREATE TABLE IF NOT EXISTS exposures (
              batch TEXT, reviewer TEXT, annotation_id TEXT, first_seen TEXT,
              PRIMARY KEY(batch,reviewer,annotation_id));
            CREATE TABLE IF NOT EXISTS prefill_modes (
              batch TEXT, reviewer TEXT, enabled_at TEXT, PRIMARY KEY(batch,reviewer));
            ''')
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def create_annotation_app(batch_dir: Path = BATCH, db_path: Path = DB) -> FastAPI:
    manifest = json.loads((batch_dir / 'manifest.json').read_text(encoding='utf-8'))
    batch = manifest.get('annotation_batch_id', manifest['run_fingerprint'])
    rubric_text = RUBRIC.read_text(encoding='utf-8')
    if hashlib.sha256(rubric_text.encode()).hexdigest() != manifest['rubric_sha256']:
        raise RuntimeError('Rubric changed since preannotation; freeze a matching rubric before annotation.')
    tasks = json.loads((batch_dir / 'selection.private.json').read_text(encoding='utf-8'))
    model = {r['annotation_id']: r for r in read_jsonl(batch_dir / 'annotations.model.jsonl')}
    lookup = {(r['work_id'], r['candidate_id']): r for r in model.values()}
    works, candidates = [], {}
    for task in tasks:
        public = task['input']
        work = {'work_id': task['work_id'], 'context': public['context'],
                'target_platform': public['target_platform'], 'candidates': []}
        for candidate in public['candidates']:
            row = lookup[(task['work_id'], candidate['candidate_id'])]
            item = {'annotation_id': row['annotation_id'], 'title': candidate['title'],
                    'candidate_id': candidate['candidate_id'], 'work_id': task['work_id']}
            work['candidates'].append(item)
            candidates[item['annotation_id']] = {**item, 'context': public['context']}
        works.append(work)
    if len(works) != manifest['works'] or len(candidates) != manifest['unique_candidate_titles']:
        raise RuntimeError('Batch coverage mismatch')
    rubric = []
    sections = re.findall(r'### 3\.\d .*?(?=\n### 3\.|\n## 4\.)', rubric_text, re.DOTALL)
    if len(sections) != 8:
        raise RuntimeError('Rubric must contain eight dimensions')
    for code, name, question, section in zip(DIMS, NAMES, QUESTIONS, sections):
        anchors = re.findall(r'\*\*(\d+)\*\*[：:]\s*([^|\n]+)', section)
        if [int(n) for n, _ in anchors] != list(range(1, 11)):
            raise RuntimeError('Rubric score anchors incomplete')
        boundary = section.split('边界：', 1)[1].strip() if '边界：' in section else ''
        rubric.append({'code': code, 'name': name, 'question': question,
                       'anchors': {n: text.strip() for n, text in anchors}, 'boundary': boundary})
    store = Store(db_path)
    app = FastAPI(title='小说名人工评估', docs_url=None, redoc_url=None)
    app.state.store = store

    def known(annotation_id):
        if annotation_id not in candidates:
            raise HTTPException(404, '候选不存在。')

    def all_reviews(conn, reviewer):
        rows = conn.execute('SELECT * FROM reviews WHERE batch=? AND reviewer=?', (batch, reviewer)).fetchall()
        exposed = {r[0] for r in conn.execute('SELECT annotation_id FROM exposures WHERE batch=? AND reviewer=?', (batch, reviewer))}
        return {r['annotation_id']: {**json.loads(r['body']), 'revision': r['revision'],
                                   'updated_at': r['updated_at'], 'model_exposed': r['annotation_id'] in exposed}
                for r in rows}, exposed

    def effective_review(aid, saved):
        row = model[aid]
        base = {'revision': 0, 'status': 'preannotated', 'prefill_version': 'deepseek-flash-v1',
                'validity': row['validity'], 'validity_evidence': row['validity_evidence'],
                'notes': '', 'model_exposed': True, 'dimensions': {
                    d: {k: row['dimensions'][d].get(k, '' if k in ('rationale', 'evidence') else None)
                        for k in ('score', 'status', 'rationale', 'evidence', 'confidence')}
                    for d in DIMS}}
        if not saved:
            return base
        # New manual drafts are authoritative, including intentionally cleared fields.
        if saved.get('prefill_version') or saved.get('status') == 'submitted':
            return saved
        # Migrate older blind-mode drafts: preserve edits and fill only untouched fields.
        result = {**base, **saved, 'prefill_version': 'deepseek-flash-v1'}
        result['dimensions'] = {}
        for code in DIMS:
            dim = saved.get('dimensions', {}).get(code, {})
            untouched = (dim.get('status', 'pending') == 'pending' and dim.get('score') is None
                         and not dim.get('rationale') and not dim.get('evidence') and not dim.get('confidence'))
            result['dimensions'][code] = base['dimensions'][code] if untouched else dim
        if saved.get('validity') is None:
            result['validity'] = base['validity']
            if not saved.get('validity_evidence'):
                result['validity_evidence'] = base['validity_evidence']
        return result

    @app.post('/api/prefill')
    def prefill(payload: Reveal):
        reviewer = reviewer_id(payload.reviewer)
        with store.connect() as conn:
            conn.execute('INSERT OR IGNORE INTO prefill_modes VALUES (?,?,?)', (batch, reviewer, now()))
            conn.executemany('INSERT OR IGNORE INTO exposures VALUES (?,?,?,?)',
                             [(batch, reviewer, aid, now()) for aid in candidates])
            saved, exposed = all_reviews(conn, reviewer)
        return {'defaults': {aid: effective_review(aid, saved.get(aid)) for aid in candidates},
                'exposed_ids': sorted(exposed), 'prefill_version': 'deepseek-flash-v1'}

    @app.get('/')
    def index():
        return FileResponse(STATIC / 'index.html')

    @app.get('/api/dataset')
    def dataset():
        return {'batch_id': batch, 'rubric_version': 'manual-title-rubric-v1-draft',
                'works': works, 'dimensions': rubric, 'total_works': len(works),
                'total_titles': len(candidates), 'total_dimensions': len(candidates) * 8}

    @app.get('/api/rubric')
    def full_rubric():
        return Response(rubric_text, media_type='text/plain; charset=utf-8')

    @app.get('/api/reviews')
    def reviews(reviewer: str = Query(..., min_length=1, max_length=80)):
        reviewer = reviewer_id(reviewer)
        with store.connect() as conn:
            rows, exposed = all_reviews(conn, reviewer)
        return {'reviews': rows, 'exposed_ids': sorted(exposed)}

    @app.post('/api/reviews/{annotation_id}')
    def save_review(annotation_id: str, review: Review):
        known(annotation_id)
        reviewer = reviewer_id(review.reviewer)
        body = review.model_dump(exclude={'reviewer', 'revision'})
        body['dimensions'] = {d: review.dimensions.get(d, Dimension()).model_dump() for d in DIMS}
        stamp = now()
        with store.connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            current = conn.execute('SELECT revision FROM reviews WHERE batch=? AND reviewer=? AND annotation_id=?',
                                   (batch, reviewer, annotation_id)).fetchone()
            revision = current['revision'] if current else 0
            if revision != review.revision:
                raise HTTPException(409, '此记录已在其他窗口更新。请保留当前输入并刷新，避免覆盖其他评分。')
            revision += 1
            encoded = json.dumps(body, ensure_ascii=False)
            conn.execute('INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?,?)',
                         (batch, reviewer, annotation_id, revision, encoded, stamp))
            conn.execute('INSERT INTO history VALUES (?,?,?,?,?,?)',
                         (batch, reviewer, annotation_id, revision, encoded, stamp))
            exposed = conn.execute('SELECT 1 FROM exposures WHERE batch=? AND reviewer=? AND annotation_id=?',
                                   (batch, reviewer, annotation_id)).fetchone() is not None
        return {**body, 'revision': revision, 'updated_at': stamp, 'model_exposed': exposed}

    @app.post('/api/model/{annotation_id}')
    def reveal_model(annotation_id: str, payload: Reveal):
        known(annotation_id)
        reviewer = reviewer_id(payload.reviewer)
        with store.connect() as conn:
            conn.execute('INSERT OR IGNORE INTO exposures VALUES (?,?,?,?)', (batch, reviewer, annotation_id, now()))
        row = model[annotation_id]
        return {'model': row['model'], 'validity': row['validity'],
                'validity_evidence': row['validity_evidence'], 'dimensions': row['dimensions']}

    @app.get('/api/export')
    def export(reviewer: str = Query(..., min_length=1, max_length=80), format: Literal['csv', 'jsonl'] = 'csv'):
        reviewer = reviewer_id(reviewer)
        with store.connect() as conn:
            saved, exposed = all_reviews(conn, reviewer)
            use_prefill = conn.execute('SELECT 1 FROM prefill_modes WHERE batch=? AND reviewer=?',
                                      (batch, reviewer)).fetchone() is not None
        records = []
        for aid, candidate in candidates.items():
            human = effective_review(aid, saved.get(aid)) if use_prefill else saved.get(aid, {})
            confirmed = human.get('status') == 'submitted'
            assisted = human.get('prefill_version') is not None or (use_prefill and aid not in saved)
            origins = {}
            for d in DIMS:
                value = human.get('dimensions', {}).get(d, {})
                baseline = model[aid]['dimensions'][d]
                unchanged = all(value.get(k) == baseline.get(k) for k in ('score', 'status', 'rationale', 'evidence', 'confidence'))
                origins[d] = (('model_accepted' if confirmed else 'model_preannotation') if assisted and unchanged
                              else 'pending' if aid not in saved and not assisted else 'human_edited')
            records.append({'annotation_id': aid, 'work_id': candidate['work_id'],
                            'candidate_id': candidate['candidate_id'], 'title': candidate['title'],
                            'source_title': candidate['context']['source_title'], 'context': candidate['context'],
                            'reviewer': reviewer, 'batch_id': batch, 'rubric_version': 'manual-title-rubric-v1-draft',
                            'status': human.get('status', 'pending'), 'validity': human.get('validity'),
                            'validity_evidence': human.get('validity_evidence', ''),
                            'dimensions': human.get('dimensions', {d: Dimension().model_dump() for d in DIMS}),
                            'notes': human.get('notes', ''), 'model_exposed': aid in exposed,
                            'revision': human.get('revision', 0), 'updated_at': human.get('updated_at'),
                            'prefill_version': human.get('prefill_version'), 'dimension_origins': origins,
                            'label_source': ('human_reviewed_model' if confirmed else 'model_preannotation' if aid not in saved else 'human_revision_draft')
                                            if assisted else 'human_local_annotation',
                            'human_reviewed': confirmed,
                            'human_adjudicated': False, 'training_ready': False})
        if format == 'jsonl':
            content = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records)
            media = 'application/x-ndjson'
        else:
            buffer = io.StringIO(newline='')
            fields = ['annotation_id', 'work_id', 'source_title', 'title', 'reviewer', 'status', 'validity',
                      'validity_evidence', 'dimension', 'human_score', 'human_status', 'human_rationale',
                      'human_evidence', 'human_confidence', 'notes', 'model_exposed', 'revision',
                      'effective_score', 'effective_rationale', 'effective_evidence', 'effective_confidence',
                      'dimension_source', 'rubric_version', 'label_source',
                      'human_reviewed', 'human_adjudicated', 'training_ready']
            writer = csv.DictWriter(buffer, fieldnames=fields)
            writer.writeheader()
            for row in records:
                for dim in DIMS:
                    item = row['dimensions'][dim]
                    flat = {k: row[k] for k in fields if k in row}
                    flat.update({'dimension': dim,
                                 'human_score': item['score'] if row['status'] != 'preannotated' else None,
                                 'effective_score': item['score'], 'dimension_source': row['dimension_origins'][dim],
                                 'effective_rationale': item['rationale'], 'effective_evidence': item['evidence'],
                                 'effective_confidence': item['confidence'],
                                 'human_status': item['status'] if row['status'] != 'preannotated' else 'pending',
                                 'human_rationale': item['rationale'] if row['status'] != 'preannotated' else '',
                                 'human_evidence': item['evidence'] if row['status'] != 'preannotated' else '',
                                 'human_confidence': item['confidence'] if row['status'] != 'preannotated' else ''})
                    # Spreadsheet applications must treat all human/source text as data.
                    writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(('=', '+', '-', '@')) else v
                                     for k, v in flat.items()})
            content, media = '\ufeff' + buffer.getvalue(), 'text/csv; charset=utf-8'
        return Response(content, media_type=media, headers={'Content-Disposition': f'attachment; filename="human-annotations.{format}"'})

    app.mount('/static', StaticFiles(directory=STATIC), name='static')
    return app


# Factory mode keeps imports and automated tests independent of local private data.
