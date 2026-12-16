"""Six frozen-schema tables, paired seed statistics, and traceable change lists."""
import argparse
import statistics
from pathlib import Path

from common import ASSETS, read, write, sha, csv_write
from evaluate import read_predictions, route_metrics, changes

METRICS = ['n', 'positive', 'negative', 'TP', 'TN', 'FP', 'FN', 'Precision', 'Recall', 'F1', 'image_AP']
COUNTS = METRICS[:7]
RATES = METRICS[7:]
STATUS = {'M0': '加入模块前', 'M1': '模块单路', 'R1': '加入模块后（OR组合）'}
PROPOSAL_SHA = 'de66ef667ae76289690333d2d1b33e961b655928c286615d21a761a70768415e'


def stats(values):
    if any(v is None for v in values):
        assert all(v is None for v in values)
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def normalized(metric):
    return {key: metric[key.lower() if key in ('TP', 'TN', 'FP', 'FN', 'Precision', 'Recall', 'F1') else key] for key in METRICS}


def build(delivery, seeds=(0, 1, 2)):
    import sklearn
    delivery = delivery.resolve()
    contract = read(ASSETS / 'OUTPUT_CONTRACT.json')
    tables = [[] for _ in range(6)]
    lookup, pairs, event_rows, sources = {}, {}, [], []
    for seed in seeds:
        for split, group in contract['groups']:
            path = delivery / f'seed{seed}/evaluation/{split}/predictions.csv'
            data = read_predictions(path)
            assert all(r['seed'] == seed and r['split'] == split for r in data)
            selected = data if group == 'overall' else [r for r in data if r['scene'] == group]
            assert selected
            origin = selected[0]
            source = path.relative_to(delivery).as_posix()
            source_sha = sha(path)
            common = {'模型': 'YOLO11s', 'seed': seed, '数据集': split, '分组': group}
            metrics = {}
            for route in ('M0', 'M1', 'R1'):
                metric, _ = route_metrics(selected, route)
                metric = normalized(metric)
                metrics[route] = metric
                lookup[seed, split, group, route] = metric
                tables[0].append({**common, '路线': route, '前后状态': STATUS[route], **metric,
                    'M0阈值': origin['m0_threshold'], 'M1阈值': origin['m1_threshold'], '所选模块epoch': origin['module_epoch'],
                    'AP状态': 'undefined_binary_or' if route == 'R1' else 'defined_noninterpolated',
                    '来源文件': source, '来源SHA256': source_sha})
                if route != 'R1':
                    tables[4].append({'model': 'YOLO11s', 'seed': seed, 'detector_sha256': origin['detector_sha256'],
                        'module_sha256': origin['module_sha256'], 'selected_epoch': origin['module_epoch'],
                        'proposal_sha256': PROPOSAL_SHA, 'geometry_policy': 'native_boxes_nominal_gain_actual_integer_padding_v1',
                        'geometry_amendment_sha256': PROPOSAL_SHA, 'route': route, 'dataset': origin['dataset'],
                        'split': split, 'group': group, **metric,
                        'threshold': origin['m0_threshold'] if route == 'M0' else origin['m1_threshold'], 'sklearn_version': sklearn.__version__})
            event = {'seed': seed, 'split': split, 'group': group, 'source': source, 'source_sha256': source_sha, **changes(selected)}
            event_rows.append(event)
            pair = dict(common)
            for key in METRICS:
                before, after = metrics['M0'][key], metrics['R1'][key]
                delta = None if after is None else (after - before) * (100 if key in RATES else 1)
                pair.update({key + '_M0': before, key + '_R1': after,
                             key + ('_变化' if key in COUNTS else '_提升(pp)'): delta})
            pair.update({'补回正样本': event['recovered_positive'], '新增误报': event['added_false_positive'],
                         'M0阈值': origin['m0_threshold'], 'M1阈值': origin['m1_threshold']})
            tables[1].append(pair)
            pairs[seed, split, group] = pair
            sources.append({'模型': 'YOLO11s', '用途': f'seed{seed}/{split}/{group}', '来源文件': source,
                            '交付文件': source, 'SHA256': source_sha, '字节': path.stat().st_size})
    changes_path = delivery / 'summary/changes.json'
    write(changes_path, event_rows)
    event_summary = []
    for split, group in contract['groups']:
        common = {'模型': 'YOLO11s', '数据集': split, '分组': group}
        for route in ('M0', 'M1', 'R1'):
            result = {**common, '路线': route, '状态': STATUS[route], 'seed数': len(seeds),
                      'AP状态': 'undefined_binary_or' if route == 'R1' else 'defined_noninterpolated'}
            for key in METRICS:
                mean, sd = stats([lookup[s, split, group, route][key] for s in seeds])
                result.update({key + '_均值': mean, key + '_样本SD': sd})
            tables[2].append(result)
        for key in METRICS:
            before = [lookup[s, split, group, 'M0'][key] for s in seeds]
            after = [lookup[s, split, group, 'R1'][key] for s in seeds]
            deltas = [pairs[s, split, group][key + ('_变化' if key in COUNTS else '_提升(pp)')] for s in seeds]
            m0, sd0 = stats(before)
            r1, sd1 = stats(after)
            delta, sdd = stats(deltas)
            tables[3].append({**common, '指标': key,
                '单位': 'count' if key in COUNTS else 'ratio_0_1 levels; percentage_points paired differences',
                'seed数': len(seeds), 'M0均值': m0, 'M0样本SD': sd0, 'R1均值': r1, 'R1样本SD': sd1,
                '配对提升均值': delta, '配对提升样本SD': sdd,
                '备注': 'undefined_binary_or: R1 AP and AP difference are undefined' if key == 'image_AP' else 'sample SD ddof=1'})
        for scope in (None, *seeds):
            selected_seeds = seeds if scope is None else [scope]
            focus = {**common, '统计/seed': '三seed均值' if scope is None else f'seed{scope}', 'seed数': len(selected_seeds)}
            for key, prefix, delta_suffix in (('F1', '图像级F1', '(pp)'), ('FN', 'FN', '(个)'), ('FP', 'FP', '(个)')):
                before = [lookup[s, split, group, 'M0'][key] for s in selected_seeds]
                after = [lookup[s, split, group, 'R1'][key] for s in selected_seeds]
                delta = [(a-b) * (100 if key == 'F1' else 1) for a,b in zip(after,before)]
                mean0, sd0 = stats(before)
                mean1, sd1 = stats(after)
                meand, sdd = stats(delta)
                focus.update({prefix+'_加入前': mean0, prefix+'_前样本SD': sd0,
                              prefix+'_加入后': mean1, prefix+'_后样本SD': sd1,
                              prefix+'_变化'+delta_suffix: meand, prefix+'_变化样本SD': sdd})
            tables[5].append(focus)
        matching = [r for r in event_rows if r['split'] == split and r['group'] == group]
        event_group = {'split': split, 'group': group, 'source_changes': 'summary/changes.json', 'source_sha256': sha(changes_path)}
        for name in ('recovered_positive', 'added_false_positive', 'lost_baseline_positive'):
            counts = {f"seed{r['seed']}": r[name] for r in matching}
            mean, sd = stats(list(counts.values()))
            event_group[name] = {'counts': counts, 'mean': mean, 'sample_sd_ddof1': sd,
                'sources': [{'seed': r['seed'], 'prediction_path': r['source'], 'prediction_sha256': r['source_sha256'],
                             'changes_path': 'summary/changes.json', 'changes_sha256': sha(changes_path)} for r in matching]}
        event_summary.append(event_group)
    for definition, rows in zip(contract['tables'], tables):
        if list(seeds) == [0, 1, 2]:
            assert len(rows) == definition['expected_rows'], definition['file']
        fields = [c['name'] for c in definition['columns']]
        assert all(set(r) == set(fields) for r in rows), definition['file']
        assert len({tuple(r[k] for k in definition['primary_key']) for r in rows}) == len(rows)
        csv_write(delivery / 'summary' / definition['file'], rows, fields)
    write(delivery / 'summary/changes_summary.json', event_summary)
    csv_write(delivery / 'summary/来源清单.csv', sources)
    write(delivery / 'summary/schema.json', contract)
    return tables


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--delivery', type=Path, required=True)
    a = p.parse_args()
    build(a.delivery)
