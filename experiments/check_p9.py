"""Read-only cross-checks of the archived evidence used in the revised report."""
import csv
import gzip
import json
import random
from collections import Counter, defaultdict
from statistics import mean

import networkx as nx


def rows(path):
    with (gzip.open if path.endswith('.gz') else open)(path, 'rt', encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def read(path):
    with (gzip.open if path.endswith('.gz') else open)('outputs/' + path) as f:
        return json.load(f)


def pairs(edges):
    return {tuple(sorted(e)) for e in edges}


def predictions(path):
    data = read(path + '.json')
    if isinstance(data, dict):
        data = data['predictions']
    result = {(x['a'], x['b']): x['result'] for x in data}
    assert len(result) == len(data)
    return result


def arcs(pred, strict=False):
    return {p if r['relation'] == 'A_TO_B' else p[::-1] for p, r in pred.items()
            if r['relation'] in ('A_TO_B', 'B_TO_A') and (not strict or r['strength'] == 'required')}


def score(label, known, pos, pred, expected):
    counts = len(pred & pos), len((pred & known) - pos), len(pos - pred), len(known - pos - pred)
    tp, fp, fn, tn = counts
    f1 = 2 * tp / (2 * tp + fp + fn)
    assert counts == tuple(expected[k] for k in ('tp', 'fp', 'fn', 'tn'))
    assert abs(expected['f1'] - f1) < 1e-10
    print(label, counts, f1)


def edges(file):
    return set(nx.read_gexf('outputs/' + file + '.gexf').edges())


def coverage():
    def labels(path):
        return {tuple(sorted([r['card_a'], r['card_b']])): r['label'] for r in rows(path)}
    all_labels = labels('data/reference/semantic_relations.csv')
    test = labels('data/processed/mico/splits/semantic_eval.csv')
    assert len(test) == 30 and len(all_labels) == 51 and test.items() <= all_labels.items()
    result = []
    for r in rows('outputs/metrics/p3_mico_eval_results.csv'):
        e = pairs(edges('graphs/mico/mico_' + r['method'] + '_' + r['builder']))
        n, a, b = len(e), len(e & test.keys()), len(e & all_labels.keys())
        assert (n, a, n-b) == (int(r['total_edges']), int(r['eval_tp']) + int(r['eval_fp']),
                               int(r['unlabeled_predicted']))
        tp = sum(test.get(x) == 'positive' for x in e)
        assert tp == int(r['eval_tp']) and round(2*tp/(22+a), 4) == float(r['eval_f1'])
        result.append([r['method'], r['builder'], n, a, b, n-b])
    assert len(result) == 12
    from sklearn.metrics import adjusted_rand_score
    g = nx.read_gexf('outputs/graphs/mico/mico_qwen3_embedding_threshold.gexf')
    topics = {r['card_id']: r['topic'] for r in rows('data/raw/cards.csv')}
    ari = adjusted_rand_score([topics[v] for v in g], [g.nodes[v]['louvain_community'] for v in g])
    assert round(ari, 4) == 0.9325
    return result


def check_graphs():
    ids = {x['concept_key']: x['concept_id'] for x in rows('data/processed/al_cpl/concepts.csv')
           if x['domain'] == 'data_mining'}

    def raw(ext):
        with open('data/external/al-cpl/data/data_mining.' + ext) as f:
            return {(ids[b], ids[a]) for a, b in csv.reader(f)}

    known, pos = raw('pairs'), raw('preqs')
    g = nx.DiGraph()
    g.add_nodes_from(ids.values())
    g.add_edges_from(pos)
    direct = set(nx.transitive_reduction(g).edges())
    assert direct == edges('graphs/alcpl_dm/alcpl_dm_reference_dag_tr')
    assert (len(g), len(known), len(pos), len(direct)) == (120, 826, 292, 112)
    print('Global', len(g), len(known), len(pos), len(direct))

    def split(part):
        data = list(rows('data/processed/al_cpl/splits/data_mining_' + part + '_fast.csv'))
        d = {(x['source_concept_id'], x['target_concept_id']): x['label'] for x in data}
        assert len(d) == len(data) and d.keys() <= known
        assert all((k in pos) == (v == 'positive') for k, v in d.items())
        return set(d)

    test, dev = split('eval'), split('dev')
    assert not pairs(test) & pairs(dev)
    print('Eval', len(pairs(test)), len(test), len(test & pos), len(test & direct))
    rng = random.Random(42)
    rand = {p if rng.randrange(2) == 0 else p[::-1] for p in sorted(pairs(test))}
    metrics = read('p5/eval_metrics.json')
    score('Random', test, test & pos, rand, metrics['baselines']['random_direction'])
    matrix = {r['']: r for r in rows('outputs/metrics/similarity/alcpl_dm_qwen3_embedding_similarity.csv')}
    sim = {e: float(matrix[min(e)][max(e)]) for e in known}
    def rank(t):
        accepted = {e for e in dev if sim[e] >= t}
        return 2 * len(accepted & pos) / (len(accepted) + len(dev & pos)), t

    threshold = max((sim[e] for e in dev), key=rank)
    assert abs(threshold - metrics['baselines']['semantic_threshold']) < 1e-7
    score('Qwen3', test, test & pos, {e for e in test if sim[e] >= threshold}, metrics['baselines']['semantic'])
    graphs = read('p6_1b/graphs.json')
    vertices = set(next(rows('outputs/p6/design/qwen3.csv'))) - {''}
    local = {e for e in known if set(e) <= vertices}
    red = set(nx.transitive_reduction(g.subgraph(vertices)).edges())
    assert red == edges('graphs/p5/alcpl_reference_dag')
    assert (len(local), len(local & pos), len(local & direct), len(red)) == (193, 82, 39, 41)
    assert (len(local & test), len(local & test & pos), len(local & dev), len(local & dev & pos)) == (61, 24, 27, 13)
    print('Local', len(vertices), len(local), len(local & pos), len(local & direct), len(red), red-direct)
    for name, part in [('eval', test), ('dev', dev)]:
        print(name, 'shared pairs / labels / positives / negatives', len(pairs(local & part)),
              len(local & part), len(local & part & pos), len((local & part)-pos))

    for model, folder, path, gexf in [
        ('gpt', 'p5/', 'p5/graph_predictions', 'graphs/p5/alcpl_predicted_dag'),
        ('giga', 'p6_1a/', 'p6_1b/predictions', 'p6_1b/gigachat_full'),
    ]:
        ev, dv, graph = [predictions(p) for p in (folder+'eval_predictions', folder+'dev_predictions', path)]
        assert set(ev) == pairs(test) and set(dv) == pairs(dev)
        assert len(graph) == 435 and pairs(graph) == set(graph) and set().union(*graph) == vertices
        for pool, expected in ((ev, 37), (dv, 14)):
            shared = graph.keys() & pool.keys()
            assert len(shared) == expected
            assert all(graph[k] == pool[k] for k in shared)
            print(model, 'identical', len(shared))
        a, b = arcs(ev), arcs(graph)
        assert b == edges(gexf)
        if model == 'gpt':
            assert len(a & b & local & test & pos) == 17
            directions = {(r['source'], r['target']): r['predicted'] == 'True'
                          for r in rows('outputs/p5/eval_directions.csv')}
            assert directions == {e: e in a for e in test}
        score(model+' eval', test, test & pos, a, metrics['overall'] if model == 'gpt'
              else read('p6_1a/eval_metrics.json')['giga']['overall'])
        print('direct / indirect / shared TP', len(a & direct & test), len(a & test & (pos-direct)),
              len(a & b & local & test & pos))
        for mode, pred in [('full', b), ('strict', arcs(graph, True))]:
            dag = nx.DiGraph(pred)
            for tag, net in [('', dag), ('_closure', nx.transitive_closure_dag(dag))]:
                score(model+' '+mode+tag, local, local & pos, set(net.edges()),
                      graphs[model][mode+tag]['metrics'])
    return nx.DiGraph(arcs(predictions('p5/graph_predictions'), True))


def check_responses():
    """Match predictions to the actual answer text and ordered input, including reused pairs."""
    names = {x['concept_id']: x['concept_name'] for x in rows('data/processed/al_cpl/concepts.csv')
             if x['domain'] == 'data_mining'}
    names.update({x['card_id']: '\n'.join(x[k] for k in ('concept','question','answer'))
                  for x in rows('data/raw/cards.csv')})
    for model, files, inputs, limit in [
        ('gpt', ['p5/api_cache'], ['p5/dev_predictions','p5/eval_predictions',
                                    'p5/graph_predictions','p5/mico_predictions'], 512),
        ('giga', ['p6_1a/responses','p6_1b/responses'],
         ['p6_1a/dev_predictions','p6_1a/eval_predictions','p6_1b/predictions'], 2048)
    ]:
        saved = {}
        for file in files:
            records = read(file+'.json.gz')
            for item in records.get('records', records).values():
                payload = item['payload']
                if item['prompt_version'] != 'alcpl-p5-v2' or payload['max_completion_tokens'] != limit:
                    continue
                names_in = json.loads(payload['messages'][-1]['content'])
                key = names_in['A'], names_in['B']
                assert key not in saved
                last = item['attempts'][-1]['response']['choices'][0]
                saved[key] = json.loads(last['message']['content'])
                assert saved[key] == item['result']
        used = Counter()
        for file in inputs:
            for (a,b), result in predictions(file).items():
                key = names[a], names[b]
                assert saved[key] == result
                used[key] += 1
        assert Counter(used.values())[2] == 51
        print(model, 'matches by input and raw response', Counter(used.values()))
    py = predictions('p5/mico_predictions')
    assert len(py) == 105 and len(arcs(py, True)) == 10 and len(arcs(py)) == 12
    assert arcs(py) == edges('graphs/p5/mico_predicted_dag')


def check_limits():
    for path in ('p5/api_cache','p6_1a/responses','p6_1b/responses'):
        records = read(path+'.json.gz')
        counts = Counter()
        for item in records.get('records', records).values():
            if item['prompt_version'] != 'alcpl-p5-v2':
                continue
            p = item['payload']
            for attempt in item['attempts']:
                reason = attempt['response']['choices'][0]['finish_reason'] if 'response' in attempt else 'no response'
                counts[p['model'], p['temperature'], p['reasoning_effort'], p['response_format']['type'],
                       p['max_completion_tokens'], reason] += 1
        if path == 'p6_1a/responses':
            assert {k[-1]: v for k, v in counts.items() if k[-2] == 512} == {'stop': 7, 'length': 4}
        print(path, counts)


def check_routes(strict):
    ancestors = {v: nx.ancestors(strict, v) for v in strict}
    roots = {r['scenario_id']: set(r['roots'].split('|')) for r in rows('outputs/p6/design/scenarios.csv')
             if r['kind'] != 'control'}
    ref = {(r['strategy'], int(r['budget'])): r for r in rows('outputs/p6_1c/summary.csv')
           if (r['scope'], r['mode'], r['subset']) == ('gaps', 'A', 'all')}
    metrics = 'root_hit root_recall all_found first_capped strict_precision strict_recall strict_f1 strict_false'.split()
    grouped = defaultdict(lambda: defaultdict(list))
    for folder in ('p6/results', 'p6_1c'):
        for r in rows('outputs/' + folder + '/routes.csv.gz'):
            sid = r['scenario_id']
            if r['mode'] != 'A' or sid not in roots:
                continue
            truth = roots[sid]
            for budget in (5, 8, 10, 12):
                errors = {q:i for i, (q, ok) in enumerate(zip(r['questions'].split('|'), r['correct_bits']), 1)
                          if i <= budget and ok == '0'}
                found = errors.keys() & truth
                h = {q for q in errors if not ancestors.get(q, set()).intersection(errors)}
                n = len(h & truth)
                grouped[r['strategy'], budget][sid].append((
                    int(bool(found)), len(found)/len(truth), int(found == truth),
                    min((errors[q] for q in found), default=budget),
                    n/(len(h) or 1), n/len(truth), 2*n/(len(h)+len(truth)), len(h-truth)))
    assert grouped.keys() == ref.keys() and len(grouped) == 28
    for key, scenarios in grouped.items():
        assert len(scenarios) == 396 and all(len(r) == 20 for r in scenarios.values())
        values = [mean(mean(x[i] for x in reps) for reps in scenarios.values()) for i in range(len(metrics))]
        assert all(abs(float(ref[key][m])-v) < 1e-8 for m, v in zip(metrics, values)), (key, values)
        if key[1] == 8:
            p, r = values[4:6]
            print(key, *[round(v, 7) for v in values], 'H', round(2*p*r/(p+r), 7))


if __name__ == '__main__':
    for line in coverage():
        print(*line)
    check_limits()
    check_responses()
    check_routes(check_graphs())
