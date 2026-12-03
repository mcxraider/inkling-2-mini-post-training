"""Bounded, deficit-driven generation using the same candidate backends."""

from collections import Counter, defaultdict
from copy import deepcopy
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import yaml

from singlish.data.authentic import apply_source_jobs
from singlish.data.generate import digest, run_generation, source_screen
from singlish.data.grid import allocate, build_jobs
from singlish.data.kimi import ChatClient
from singlish.data.prompt_builder import PromptBuilder
from singlish.data.shards import candidate_files, read_candidates
from singlish.utils.io import read_jsonl
from singlish.utils.run import PROJECT_ROOT


def job_quota(job):
    if job['mix'] == 'singlish':
        return f"singlish/{job['task']}/{job['subtype']}"
    if job['mix'] == 'neighbour':
        return f"neighbour/{job['language']}"
    return f"{job['mix']}/{job['subtype']}"


def plan_kimi_refill(coverage, request, seed=42):
    """Select compatible seeded jobs; never force a feature into a foreign context."""
    limit = request.get('max_candidates', 0)
    if type(limit) is not int or limit < 0:
        raise ValueError('Refill max_candidates must be a nonnegative integer.')
    if not limit:
        return []
    deficits = {key: value for key, value in request.get('quota_deficits', {}).items()
                if key.startswith(('singlish/', 'formal_en/', 'neighbour/')) and value > 0}
    features = Counter({key: value for key, value in request.get('feature_deficits', {}).items() if value > 0})
    if not deficits and not features:
        return []
    # Template planning makes no requests. Only the selected jobs are sent to Kimi.
    pool = build_jobs(coverage, 'main', seed + request.get('round', 1) * 1009)
    by_quota, by_feature = defaultdict(list), defaultdict(list)
    for job in pool:
        by_quota[job_quota(job)].append(job)
        if job["mix"] == "neighbour":
            by_quota[f"neighbour/{job['language']}/{job['subtype']}"].append(job)
        for feature in job.get('features', []):
            by_feature[f"{feature['group']}:{feature['item']}"].append(job)
    unknown = set(deficits) - by_quota.keys()
    if unknown:
        raise ValueError('No Kimi refill template for quota(s): ' + ', '.join(sorted(unknown)))
    known_features = set(by_feature)
    if set(features) - known_features:
        raise ValueError('No compatible refill template for feature(s): ' + ', '.join(sorted(set(features) - known_features)))
    selected, used = [], set()

    def choose(candidates):
        available = [job for job in candidates if job['id'] not in used]
        if not available:
            # More jobs than seeded templates: reuse the context with a new request ID;
            # downstream semantic deduplication still decides whether content is novel.
            available = candidates
        if not available:
            return None
        job = max(available, key=lambda j: sum(features[f"{f['group']}:{f['item']}"] for f in j.get('features', [])))
        used.add(job['id'])
        for feature in job.get('features', []):
            key = f"{feature['group']}:{feature['item']}"
            features[key] = max(0, features[key] - 1)
        return deepcopy(job)

    # Modest oversampling for losses; exact counts remain the selector's concern.
    targets = {key: ceil(count * 1.4) for key, count in deficits.items()}
    if sum(targets.values()) > limit:
        targets = allocate(limit, targets)
    for key, count in targets.items():
        for _ in range(count):
            selected.append(choose(by_quota[key]))
    while len(selected) < limit and any(features.values()):
        feature = max(features, key=features.get)
        job = choose(by_feature[feature])
        if job is None:
            features[feature] = 0
            continue
        selected.append(job)
    for index, job in enumerate(selected, 1):
        job['id'] = f"refill-{request.get('round', 1)}-{index:05d}"
        job['refill_round'] = request.get('round', 1)
    return selected


class RefillGenerator:
    """Callable adapter; the assembler owns round/count caps and rechecks all returns."""

    def __init__(self, config, root=PROJECT_ROOT, run_id='sft'):
        self.config = config
        self.root = Path(root)
        self.run_id = run_id
        self.last_report = {}

    def round_id(self, round_index, backend):
        suffix = f'-refill-{round_index}-{backend}'
        prefix = self.run_id
        if len(prefix) + len(suffix) > 80:
            prefix = prefix[:40] + '-' + digest(prefix)[:12]
        return prefix + suffix

    def __call__(self, request):
        policy = self.config.get('refill', {})
        limit = request['max_candidates']
        round_index = request['round']
        if type(round_index) is not int or not 1 <= round_index <= 2:
            raise ValueError('Refill supports rounds one and two only.')
        if type(limit) is not int or limit < 0:
            raise ValueError('Invalid refill candidate budget.')
        deficits = request.get('quota_deficits', {})
        kimi_weight = sum(v for k, v in deficits.items() if k.startswith(('singlish/', 'formal_en/', 'neighbour/')))
        replay_weight = sum(v for k, v in deficits.items() if k.startswith(('replay/', 'safety/')))
        weights = {'kimi': kimi_weight, 'replay': replay_weight}
        if not sum(weights.values()):
            weights['kimi'] = sum(request.get('feature_deficits', {}).values())
        if not limit or not sum(weights.values()):
            self.last_report = {'planned': 0, 'exported': 0}
            return []
        budgets = allocate(limit, weights)
        records, planned, attempted_sources = [], 0, set()
        candidate_paths = []
        source_shortfalls = []
        kimi_config_path = self.root / policy.get('generation_config', 'configs/data/gen_sft.yaml')
        if budgets['kimi']:
            config = yaml.safe_load(kimi_config_path.read_text())
            config['output_root'] = str(self.root / config['output_root'])
            coverage = yaml.safe_load((self.root / config['coverage']).read_text())
            jobs = plan_kimi_refill(coverage, dict(request, max_candidates=budgets['kimi']), config['seed'])
            if jobs:
                # Supplied sources are optional; never reuse a previously attempted excerpt.
                for key in ('authentic_inputs', 'wikipedia_inputs'):
                    if config.get(key):
                        config[key] = str(self.root / config[key])
                config['excluded_source_ids'] = request.get('excluded_source_ids', [])
                if config.get('wikipedia_inputs'):
                    excluded = set(config['excluded_source_ids'])
                    available = sum(row.get('id', f"wikipedia:{row.get('article_id')}") not in excluded
                                    for row in read_jsonl(Path(config['wikipedia_inputs'])))
                    retained, wanted = [], 0
                    for job in jobs:
                        uses_wikipedia = job['mix'] == 'neighbour' and job['language'] != 'Manglish' and job['task'] == 'translate'
                        if uses_wikipedia:
                            wanted += 1
                            if wanted > available:
                                continue
                        retained.append(job)
                    if wanted > available:
                        source_shortfalls.append({'source': 'wikipedia', 'requested': wanted, 'available': available})
                    jobs = retained
                screen = source_screen(config) if config.get('authentic_inputs') or config.get('wikipedia_inputs') else None
                jobs = apply_source_jobs(jobs, config, screen)
                attempted_sources.update(job['source_id'] for job in jobs if job.get('source_id'))
                style = (self.root / config['style_guide']).read_text()
                builder = PromptBuilder(self.root / config['prompt_pools'], style, config['seed'])
                run_id = self.round_id(round_index, 'kimi')
                client = ChatClient(config, 'distill')
                author = ChatClient(config, 'author', stop=client.stop)
                try:
                    run_generation(SimpleNamespace(run_id=run_id), config, coverage, 'refill', jobs, client, builder, author)
                finally:
                    client.close()
                    author.close()
                planned += len(jobs)
                kimi_dir = Path(config['output_root']) / run_id / 'kimi'
                candidate_paths.extend(str(path) for path in candidate_files(kimi_dir))
                records.extend(read_candidates(kimi_dir))
        if budgets['replay']:
            from singlish.data.replay import generate_replay_refill
            config = yaml.safe_load((self.root / policy.get('replay_config', 'configs/data/gen_replay.yaml')).read_text())
            fresh = generate_replay_refill(dict(request, max_candidates=budgets['replay']), config, self.root,
                                           self.round_id(round_index, 'base'))
            records.extend(fresh)
            replay_dir = self.root / config['output_root'] / self.round_id(round_index, 'base') / 'inkling_base'
            if replay_dir.joinpath('candidates.jsonl').is_file():
                candidate_paths.append(str(replay_dir / 'candidates.jsonl'))
            if replay_dir.joinpath('report.json').is_file():
                import json
                replay_report = json.loads(replay_dir.joinpath('report.json').read_text())
                planned += replay_report['planned']
                replay_manifest = json.loads(replay_dir.joinpath('manifest.json').read_text())
                attempted_sources.update(job['source_id'] for job in replay_manifest.get('jobs', []) if job.get('source_id'))
            else:
                source_shortfalls.append({'source': 'replay', 'requested': budgets['replay'], 'available': 0})
        self.last_report = {'round': round_index, 'budget': limit, 'planned': planned, 'exported': len(records),
                            'candidate_paths': candidate_paths,
                            'backend_budgets': budgets, 'attempted_source_ids': sorted(attempted_sources), 'source_shortfalls': source_shortfalls}
        return records
