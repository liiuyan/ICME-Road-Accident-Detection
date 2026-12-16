"""Independent prediction-level acceptance, without importing report calculations."""
import argparse
import ast
import csv
import json
import math
import statistics
from pathlib import Path

from common import ASSETS, read, write, sha, now

METRICS = ['n', 'positive', 'negative', 'TP', 'TN', 'FP', 'FN', 'Precision', 'Recall', 'F1', 'image_AP']
COUNTS = METRICS[:7]
RATES = METRICS[7:]


def same(actual, expected):
    if isinstance(expected, float):
        assert actual is not None and math.isfinite(actual) and abs(actual-expected) <= 1e-12, (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def table_read(path, schema):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == [c['name'] for c in schema['columns']], path
        result = []
        for raw in reader:
            item = {}
            for col in schema['columns']:
                key, value = col['name'], raw[col['name']]
                assert value is not None
                if value == '':
                    assert col['nullable'], (path, key)
                    item[key] = None
                elif col['type'] == 'bool01':
                    assert value in ('0', '1')
                    item[key] = int(value)
                elif col['type'] == 'int64':
                    item[key] = int(value)
                    assert str(item[key]) == value
                elif col['type'].startswith('float') or col['type'] in ('number', 'float64_or_int64'):
                    item[key] = float(value)
                    assert math.isfinite(item[key])
                else:
                    item[key] = value
            result.append(item)
    keys = schema.get('primary_key')
    if keys:
        assert len(set(tuple(r[k] for k in keys) for r in result)) == len(result)
    return result


def reference(items, route):
    from sklearn.metrics import average_precision_score
    y = [r['label'] for r in items]
    tp = sum(r['label'] == 1 and r[route] == 1 for r in items)
    tn = sum(r['label'] == 0 and r[route] == 0 for r in items)
    fp = sum(r['label'] == 0 and r[route] == 1 for r in items)
    fn = sum(r['label'] == 1 and r[route] == 0 for r in items)
    ap = None if route == 'R1' else float(average_precision_score(y, [r['native_m0_score' if route == 'M0' else 'm1_score'] for r in items]))
    return dict(n=len(items), positive=sum(y), negative=len(y)-sum(y), TP=tp, TN=tn, FP=fp, FN=fn,
                Precision=tp/(tp+fp) if tp+fp else 0.0, Recall=tp/(tp+fn) if tp+fn else 0.0,
                F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0, image_AP=ap)


def prediction_read(path, fixture=False):
    schema = read(ASSETS/'OUTPUT_CONTRACT.json')['per_image']
    items = table_read(path, schema)
    manifest = {r['id']:r for r in read(ASSETS/'DATA_MANIFEST.json')['rows']}
    for row in items:
        if not fixture:
            source = manifest[row['image_id']]
            for key in ('relative_path', 'dataset', 'split', 'scene', 'event_id', 'group_id', 'label'):
                assert row[key] == source[key], (row['image_id'], key)
            assert row['image_sha256'] == source['sha256']
        else:
            assert row['image_id'].startswith('SYNTHETIC_FIXTURE_ONLY/')
        for key, value in (('native_m0_score', 'native_m0_score_hex'), ('m1_score', 'm1_score_hex'),
                           ('m0_threshold', 'm0_threshold_hex'), ('m1_threshold', 'm1_threshold_hex')):
            assert float(row[key]).hex() == row[value]
        assert 0 <= row['native_m0_score'] <= 1 and 0 <= row['m1_score'] <= 1
        assert row['has_native_candidate'] == row['has_context_candidate']
        assert row['m1_base_score'] == row['native_m0_score']
        assert row['M0'] == int(row['has_native_candidate'] == 1 and row['native_m0_score'] >= row['m0_threshold'])
        assert row['M1'] == int(row['has_context_candidate'] == 1 and row['m1_score'] >= row['m1_threshold'])
        assert row['R1'] == max(row['M0'], row['M1'])
    return items


def verify_evaluation(evaluation, seed, fixture=False):
    from sklearn.metrics import precision_recall_curve
    contract = read(ASSETS/'OUTPUT_CONTRACT.json')
    total, groups, ap_count = 0, 0, 0
    for split in ('val', 'test', 'final_test'):
        path = evaluation/split/'predictions.csv'
        items = prediction_read(path, fixture)
        assert all(r['seed'] == seed and r['split'] == split for r in items)
        if not fixture:
            assert len(items) == (1567 if split == 'final_test' else 636)
            native = [json.loads(line) for line in (path.parent/'native_boxes.jsonl').read_text(encoding='utf-8').splitlines()]
            assert [r['image_id'] for r in native] == [r['image_id'] for r in items]
            for record, row in zip(native, items):
                assert record['checkpoint_sha256'] == row['detector_sha256'] and record['image_sha256'] == row['image_sha256']
                assert [[float(v).hex() for v in b] for b in record['native']] == record['native_hex']
                assert all(len(b) == 6 and b[5] == 0 for b in record['native'])
                assert bool(record['native']) == bool(row['has_native_candidate'])
                assert max([b[4] for b in record['native']], default=0.0) == row['native_m0_score']
                assert len(record['top12_indices']) == min(len(record['native']), 12)
        total += len(items)
        for _, group in [g for g in contract['groups'] if g[0] == split]:
            selected = items if group == 'overall' else [r for r in items if r['scene'] == group]
            folder = path.parent/group
            saved = {r['route']:r for r in read(folder/'metrics.json')}
            assert set(saved) == {'M0', 'M1', 'R1'}
            for route in saved:
                ref = reference(selected, route)
                for key, value in ref.items():
                    same(saved[route][key.lower() if key in ('TP','TN','FP','FN','Precision','Recall','F1') else key], value)
                assert saved[route]['prediction_sha256'] == sha(path)
                if route == 'R1':
                    assert saved[route]['AP_status'] == 'undefined_binary_or' and not (folder/'R1_pr.csv').exists()
                    continue
                with (folder/(route+'_pr.csv')).open(encoding='utf-8', newline='') as stream:
                    pr = list(csv.DictReader(stream))
                p,r,t = precision_recall_curve([v['label'] for v in selected],
                    [v['native_m0_score' if route == 'M0' else 'm1_score'] for v in selected], drop_intermediate=False)
                assert len(pr) == len(p)
                for i, point in enumerate(pr):
                    same(float(point['precision']), float(p[i]))
                    same(float(point['recall']), float(r[i]))
                    assert (point['threshold'] == '') if i == len(t) else (float(point['threshold']) == t[i])
                ap_count += 1
            expected_changes = {'recovered_positive_ids':[r['image_id'] for r in selected if r['label'] == 1 and r['M0'] == 0 and r['R1'] == 1],
                'added_false_positive_ids':[r['image_id'] for r in selected if r['label'] == 0 and r['M0'] == 0 and r['R1'] == 1],
                'lost_baseline_positive_ids':[r['image_id'] for r in selected if r['M0'] == 1 and r['R1'] == 0]}
            events = read(folder/'changes.json')
            for key, values in expected_changes.items():
                assert events[key] == values and events[key.removesuffix('_ids')] == len(values)
            groups += 1
    assert groups == 7 and ap_count == 14
    if not fixture:
        assert total == 2839
    return {'status':'PASS', 'seed':seed, 'images':total, 'groups':groups, 'routes':groups*3, 'AP_PR':ap_count, 'fixture':fixture}


def stat(values):
    if values[0] is None:
        assert all(v is None for v in values)
        return (None, None)
    mean = sum(values)/len(values)
    sd = math.sqrt(sum((x-mean)**2 for x in values)/(len(values)-1)) if len(values) > 1 else None
    return mean, sd


def verify_summary(delivery, fixture=False):
    import sklearn
    contract = read(ASSETS/'OUTPUT_CONTRACT.json')
    tables = []
    for schema in contract['tables']:
        table = table_read(delivery/'summary'/schema['file'], schema)
        assert len(table) == schema['expected_rows']
        tables.append(table)
    reference_lookup, origins, event_ref = {}, {}, {}
    for seed in (0,1,2):
        for split, group in contract['groups']:
            path = delivery/f'seed{seed}/evaluation/{split}/predictions.csv'
            items = prediction_read(path, fixture)
            selected = items if group == 'overall' else [r for r in items if r['scene'] == group]
            origins[seed,split,group] = (selected[0],path)
            for route in ('M0','M1','R1'):
                reference_lookup[seed,split,group,route] = reference(selected,route)
            event_ref[seed,split,group] = {
                'recovered_positive':[r['image_id'] for r in selected if r['label']==1 and not r['M0'] and r['R1']],
                'added_false_positive':[r['image_id'] for r in selected if r['label']==0 and not r['M0'] and r['R1']],
                'lost_baseline_positive':[r['image_id'] for r in selected if r['M0'] and not r['R1']]}
    for row in tables[0]:
        key = row['seed'],row['数据集'],row['分组'],row['路线']
        ref = reference_lookup[key]
        origin,path = origins[key[:3]]
        for metric in METRICS:
            same(row[metric],ref[metric])
        assert row['来源文件'] == path.relative_to(delivery).as_posix() and row['来源SHA256'] == sha(path)
        assert row['M0阈值'] == origin['m0_threshold'] and row['M1阈值'] == origin['m1_threshold']
        assert row['所选模块epoch'] == origin['module_epoch']
        assert row['AP状态'] == ('undefined_binary_or' if key[3]=='R1' else 'defined_noninterpolated')
    for row in tables[1]:
        key = row['seed'],row['数据集'],row['分组']
        a,b = reference_lookup[(*key,'M0')],reference_lookup[(*key,'R1')]
        for metric in METRICS:
            same(row[metric+'_M0'],a[metric])
            same(row[metric+'_R1'],b[metric])
            delta = None if b[metric] is None else (b[metric]-a[metric])*(100 if metric in RATES else 1)
            same(row[metric+('_变化' if metric in COUNTS else '_提升(pp)')],delta)
        assert row['补回正样本'] == len(event_ref[key]['recovered_positive']) and row['新增误报'] == len(event_ref[key]['added_false_positive'])
        origin,_ = origins[key]
        assert row['M0阈值'] == origin['m0_threshold'] and row['M1阈值'] == origin['m1_threshold']
    for row in tables[2]:
        assert row['seed数'] == 3
        for metric in METRICS:
            values = [reference_lookup[s,row['数据集'],row['分组'],row['路线']][metric] for s in (0,1,2)]
            mean,sd = stat(values)
            same(row[metric+'_均值'],mean)
            same(row[metric+'_样本SD'],sd)
    for row in tables[3]:
        key,metric = (row['数据集'],row['分组']),row['指标']
        assert row['seed数'] == 3 and metric in METRICS
        a = [reference_lookup[(s,*key,'M0')][metric] for s in (0,1,2)]
        b = [reference_lookup[(s,*key,'R1')][metric] for s in (0,1,2)]
        delta = [None]*3 if b[0] is None else [(v-u)*(100 if metric in RATES else 1) for u,v in zip(a,b)]
        for names,values in ((('M0均值','M0样本SD'),a),(('R1均值','R1样本SD'),b),(('配对提升均值','配对提升样本SD'),delta)):
            mean,sd = stat(values)
            same(row[names[0]],mean)
            same(row[names[1]],sd)
        if metric == 'image_AP':
            assert 'undefined_binary_or' in row['备注']
    for row in tables[4]:
        key = row['seed'],row['split'],row['group'],row['route']
        origin,_ = origins[key[:3]]
        for metric in METRICS:
            same(row[metric],reference_lookup[key][metric])
        assert row['detector_sha256'] == origin['detector_sha256'] and row['module_sha256'] == origin['module_sha256']
        assert row['selected_epoch'] == origin['module_epoch'] and row['dataset'] == origin['dataset']
        assert row['threshold'] == origin['m0_threshold' if key[3]=='M0' else 'm1_threshold']
        assert row['proposal_sha256'] == row['geometry_amendment_sha256'] == sha(ASSETS/'APPROVED_PROPOSAL.md')
        assert row['geometry_policy'] == 'native_boxes_nominal_gain_actual_integer_padding_v1' and row['sklearn_version'] == sklearn.__version__
    for row in tables[5]:
        seeds = (0,1,2) if row['统计/seed']=='三seed均值' else (int(row['统计/seed'].removeprefix('seed')),)
        assert row['seed数'] == len(seeds)
        for metric,prefix,suffix in (('F1','图像级F1','(pp)'),('FN','FN','(个)'),('FP','FP','(个)')):
            a = [reference_lookup[s,row['数据集'],row['分组'],'M0'][metric] for s in seeds]
            b = [reference_lookup[s,row['数据集'],row['分组'],'R1'][metric] for s in seeds]
            delta = [(v-u)*(100 if metric=='F1' else 1) for u,v in zip(a,b)]
            for names,values in (((prefix+'_加入前',prefix+'_前样本SD'),a),((prefix+'_加入后',prefix+'_后样本SD'),b),
                                 ((prefix+'_变化'+suffix,prefix+'_变化样本SD'),delta)):
                mean,sd = stat(values)
                same(row[names[0]],mean)
                same(row[names[1]],sd)
    events = read(delivery/'summary/changes.json')
    assert len(events) == 21
    for row in events:
        key = row['seed'],row['split'],row['group']
        for name,ids in event_ref[key].items():
            assert row[name+'_ids'] == ids and row[name] == len(ids)
            assert not ids if name=='lost_baseline_positive' else True
        _,path = origins[key]
        assert row['source_sha256'] == sha(path)
    event_summary = read(delivery/'summary/changes_summary.json')
    assert len(event_summary) == 7
    for row in event_summary:
        for name in ('recovered_positive','added_false_positive','lost_baseline_positive'):
            counts = [len(event_ref[s,row['split'],row['group']][name]) for s in (0,1,2)]
            assert row[name]['counts'] == {f'seed{s}':c for s,c in enumerate(counts)}
            mean,sd = stat(counts)
            same(row[name]['mean'],mean)
            same(row[name]['sample_sd_ddof1'],sd)
            for source in row[name]['sources']:
                assert sha(delivery/source['prediction_path']) == source['prediction_sha256']
                assert sha(delivery/source['changes_path']) == source['changes_sha256']
    # Execute the existing project's CSV reader with its original UTF-8-sig/DictReader convention.
    historical = ASSETS/'summary_reader_reference.py'
    if historical.exists():
        module = ast.parse(historical.read_text(encoding='utf-8-sig'))
        subset = ast.Module(body=[n for n in module.body if isinstance(n,ast.FunctionDef) and n.name in ('track','read_csv')],type_ignores=[])
        import hashlib
        env = {'csv':csv,'hashlib':hashlib,'SOURCES':{}}
        exec(compile(subset,str(historical),'exec'),env)
        for schema,table in zip(contract['tables'],tables):
            raw = env['read_csv'](delivery/'summary'/schema['file'])
            assert len(raw) == len(table) and list(raw[0]) == [c['name'] for c in schema['columns']]
    else:
        raise AssertionError('Existing project CSV reader reference missing')
    result = {'status':'PASS','time':now(),'fixture':fixture,'table_rows':[len(t) for t in tables],
              'prediction_level_independent_recomputation':True,'existing_reader_sha256':sha(historical),
              'source_contract_sha256':sha(ASSETS/'OUTPUT_CONTRACT.json'),'changes_groups':21,'changes_summary_groups':7}
    write(delivery/'verification/SUMMARY_ACCEPTANCE.json',result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--delivery',type=Path)
    p.add_argument('--evaluation',type=Path)
    p.add_argument('--seed',type=int)
    p.add_argument('--fixture',action='store_true')
    a = p.parse_args()
    if a.delivery:
        print(verify_summary(a.delivery.resolve(),a.fixture))
    else:
        result = verify_evaluation(a.evaluation.resolve(),a.seed,a.fixture)
        write(a.evaluation.parent/'verification/EVALUATION_ACCEPTANCE.json',result)
        print(result)
