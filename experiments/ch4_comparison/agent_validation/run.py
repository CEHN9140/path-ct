"""Offline audit of completed chapter 4 reviews. Run with the agent environment."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run import (AGENT, CAND, CC, CFG, MAIN, ROOT, collect_usable_runs, hash_file,
                 labels_from_sets, matrix, read_json, source_data)
from metrics import feature_tests, structure
from agents.subtype_review.graph import partition_signature, evidence_request_ref, evidence_report_ref
from agents.subtype_review.schemas import EvidenceRequest


def audit():
    runs, _ = collect_usable_runs(str(MAIN))
    manifest = read_json(AGENT/'multi_k/aggregation_manifest.json')
    expected = {(x['initial_k'], x['repeat']): x for x in manifest['agent_runs']}
    assert len(runs) == len(expected) == 19
    for run in runs:
        k, repeat = run['initial_k'], run['repeat']
        path = Path(run['run_root'])/'runtime_trace.jsonl'
        signature = partition_signature(read_json(CC/f'consensus_hierarchical_K{k}.json')['candidate_sets'])
        requests, tools, reports = {}, {}, {}
        for line, raw in enumerate(path.open(), 1):
            event = json.loads(raw)
            kind, t = event['event'], event.get('round')
            if kind == 'run_started':
                assert event['input_signature'] == expected[k, repeat]['agent_input_signature']
                assert event['candidate_signature'] == manifest['candidate_signature']
            elif kind == 'router_context':
                assert signature == partition_signature(event['partition']['sets'])
                visible = event['evidence_reports']
            elif kind == 'router_plan':
                plan = event['plan']
                for q in plan['evidence_requests']:
                    rq = evidence_request_ref(signature, EvidenceRequest(**q))
                    requests[rq] = dict(round=t, source=event['plan_source'], question=q['question'],
                                        focus=q['focus'], request_line=line)
            elif kind == 'tool_result':
                z = event['result']
                assert z['partition_signature'] == signature
                rq = event['request_ref']
                assert requests[rq]['round'] == t and z['request_ref'] == rq
                ref = evidence_report_ref(signature,z['dimension'],z['aspect'],z['scope'],tuple(z['target_ids']))
                tools[ref] = (line,z)
            elif kind == 'evidence_reports':
                for r in event['reports']:
                    ref = r['report_ref']
                    source, z = tools[ref]
                    assert ref not in reports and requests[z['request_ref']]['round'] == t
                    assert all(r[key] == z[key] for key in ['dimension','aspect','scope','target_ids'])
                    reports[ref] = dict(**requests[z['request_ref']],tool_line=source,report_line=line,
                                        report=r, result=z)
            elif kind == 'reviser_context':
                action = event['router_action']
                assert action in plan['actions']
                refs = action['evidence_report_refs']
                assert set(refs) == {r['report_ref'] for r in event['referenced_reports']}
                assert set(refs) <= {r['report_ref'] for r in visible}
                assert set(reports)=={r['report_ref'] for r in visible}
                for r in visible:
                    if r['report_ref'] in refs:
                        assert r['dimension_interpretation'] == reports[r['report_ref']]['report']['dimension_interpretation']
            elif kind == 'revision_plan':
                revision = event['plan']
            elif kind == 'revision_applied':
                result = event['revision_result']
                op = result['operation']
                targets = result['target_ids']
                assert signature == result['old_partition_signature']
                assert op == action['action'] and targets == action['target_ids']
                rp, = revision[op+'_plans']
                assert rp.get('target_ids',[rp.get('target_id')]) == targets and rp['metric_refs'] == result['metric_refs']
                key = f'K{k}{repeat}-{t}'
                yield key, dict(k=k, repeat=repeat, round=t, operation=op, trace=str(path.relative_to(ROOT)),
                                sha256=hash_file(path), applied_line=line, router=action, reviser=rp,
                                result=result), reports
                signature = result['new_partition_signature']
                requests, tools, reports = {}, {}, {}


def comparisons(events):
    ids = read_json(CAND/'affinity_patient_order.json')
    assert len(set(ids)) == len(ids) == 103
    assert ids == read_json(CC/'resampling_manifest.json')['patient_ids']
    pos = {p:i for i,p in enumerate(ids)}
    distances = {m:matrix(CAND/f'{m}_distance.npy',103) for m in CFG['modalities']}
    for d in distances.values():
        np.maximum(d,0,out=d)
        np.fill_diagonal(d,0)
    data, known, *_ = source_data(ids)
    biology = {f:data[f] for f in ('driver','hallmark')}
    families = dict(biology, technical=data['technical'], echo=(pd.DataFrame(known),'categorical'))
    effects, groups, rows, cache = [], [], [], {}
    for key, event in events.items():
        res = event['result']
        cc = matrix(CC/f"consensus_matrix_K{event['k']}.npy",103)
        parts = {}
        for stage in ['old','new']:
            labels = labels_from_sets(json.loads(res[stage+'_partition_signature']),ids)
            assert set(labels.index) == set(ids)
            parts[stage] = labels
        old, new = parts.values()
        mask = old.isin(res['target_ids'])
        assert mask.equals(new.isin(res['new_set_ids'])) and old[~mask].equals(new[~mask])
        pair = old[mask] if event['operation']=='merge' else new[mask]
        assert pair.nunique()==2 and abs(old.nunique()-new.nunique())==1
        parts['boundary'] = pair
        metrics = {}
        for stage,y in parts.items():
            token = (stage=='boundary',tuple(y.items()))
            if token not in cache:
                cache[token] = feature_tests({'fixed':y},biology if stage=='boundary' else families,
                                             CFG['permutations'],CFG['seed'])
            tests, summary = cache[token]
            effects.append(tests.assign(method=stage,id=key))
            if stage=='boundary':
                groups.append(summary.assign(id=key))
                continue
            m = structure(y,pos,cc,distances)[0]
            metrics[stage] = {a:b for a,b in m.items() if a not in ['n','k','coverage']}
            for family, frame in tests.groupby('family'):
                if family in biology:
                    metrics[stage][family] = frame.effect.mean()
                else:
                    metrics[stage].update(dict(zip(frame.feature,frame.effect)))
        for metric, before in metrics['old'].items():
            after = metrics['new'][metric]
            diff = after-before
            direction = 0 if metric in known else -1 if metric=="consensus_inter" or "negative" in metric or metric in CFG['technical_factors'] else 1
            trend = 'NA' if pd.isna(diff) else 'tie' if abs(diff)<1e-12 else 'up' if diff>0 else 'down'
            rows.append(dict(id=key,operation=event['operation'],metric=metric,before=before,after=after,
                             delta=diff,trend=trend,direction=direction))
    tests = pd.concat(effects)
    tests.to_csv(HERE/'effects.csv',index=False)
    pd.concat(groups).to_csv(HERE/'boundary_groups.csv',index=False)
    retained = []
    for (key,family),frame in tests[tests.family.isin(biology)].groupby(['id','family']):
        q = frame.pivot(index='feature',columns='method',values='q')
        old, new = q.old.lt(.05), q.new.lt(.05)
        assert q.old.notna().equals(q.new.notna())
        retained.append(dict(id=key,operation=events[key]['operation'],family=family,
                             estimable=q.old.count(),before=old.sum(),after=new.sum(),
                             retained=(old & new).sum(),lost=(old & ~new).sum(),gained=(~old & new).sum(),
                             boundary_valid=q.boundary.count(),boundary_hits=q.boundary.lt(.05).sum(),
                             boundary_features='|'.join(q.index[q.boundary.lt(.05)])))
    pd.DataFrame(retained).to_csv(HERE/'retention.csv',index=False)
    df = pd.DataFrame(rows)
    df.to_csv(HERE/'changes.csv',index=False)
    result = []
    for (op,name),x in df.groupby(['operation','metric'],sort=False):
        valid = x.dropna()
        sign = x.direction.iloc[0]
        result.append(dict(operation=op,metric=name,before=valid.before.mean(),after=valid.after.mean(),
                           delta=valid.delta.mean(),valid=len(valid),missing=len(x)-len(valid),
                           tie=sum(x.trend=='tie'),up=sum(x.trend=='up'),down=sum(x.trend=='down'),
                           improved=sum(x.delta*sign>1e-12) if sign else None,
                           worsened=sum(x.delta*sign< -1e-12) if sign else None))
    pd.DataFrame(result).to_csv(HERE/'summary.csv',index=False)


# Field order transcribed from the frozen Router reasons. L/R denote the two set reports.
FIELDS = {
    'K32-4':'wxs wxs_neg cut k gap ari',
    'K33-6':'ct wsi rna wxs min_neg% max_neg% ari within between cut k gap',
    'K41-8':'cut k gap ct ct_neg Lct Lct_neg',
    'K41-14':'between cut k gap Lct Lrna Lwsi Lwxs Rrna Rct Rwsi Rwxs ct',
    'K43-5':'k gap gap2 skip cut wxs ct left_volume right_volume',
    'K43-9':'between k gap gap1 skip cut ct rna wsi wxs Lrna Lwsi Lwxs Rwsi Rwxs',
    'K43-12':'k gap skip gap1 skip consensus negative cut small large skip ct wsi rna wxs skip skip',
    'K51-4':'ari cut between k gap',
    'K51-9':'ct rna wsi wxs min_neg max_neg k gap cut ari within between',
    'K51-13':'between k gap cut ct ct_neg% wsi wsi_neg% rna wxs Lct Lwsi Lwxs Lrna Rct Rwsi Rwxs Rrna',
    'K52-4':'ari cut between within k gap wsi Rn',
    'K52-8':'between ct nonct_min_neg nonct_max_neg k gap ari within between cut',
    'K53-4':'ari between within cut k gap wsi wxs Rn',
    'K61-4':'min3 max3 min3_neg max3_neg wxs k gap second cut ari',
    'K62-4':'cut k gap',
    'K62-8':'ari between within cut k gap min max max_neg',
    'K63-4':'ct rna wsi min3_neg% max3_neg% wxs ari within between cut k gap second',
    'K63-8':'ct rna wxs wsi min_neg max_neg cut k gap ari within between',
    'K71-7':'min max min_neg max_neg cut k gap Lct Lrna Lwsi Lwxs Lmax_neg Rrna_neg Rwxs_neg LVHL Ln Rdriver Rglobal',
    'K71-11':'ari cut k Lall',
    'K81-4':'cut k gap min max',
    'K82-4':'wxs ct rna wsi rna_neg cut ari k gap between',
    'K82-8':'min max cut k gap within between ari Lglobal',
    'K82-12':'ari cut between within k gap wxs ct rna wsi',
    'K83-4':'ari within between cut k gap second wxs ct rna rna_neg wsi',
    'K83-8':'cut between k gap',
}


def check_claims(key, action, reports):
    values, claims = {}, []
    for ref in action['evidence_report_refs']:
        record = reports[ref]
        z, report = record['result'], record['report']
        scope = z['scope']
        name = '|'.join(z['target_ids'])
        detail = z['metrics'][scope][name]
        prefix = '' if scope=='pair' else 'LR'[action['target_ids'].index(name)]
        fields = {}
        if z['tool_name']=='structural_diagnostics':
            if scope=='pair':
                g = detail['union_eigengap']
                fields.update(k=g['candidate_k'], cut=detail['current_boundary_normalized_cut'],
                              ari=detail['independent_two_way_spectral_ari'],within=detail['mean_within_affinity'],
                              between=detail['mean_between_affinity'],left_volume=detail['left_volume'],
                              right_volume=detail['right_volume'])
            else:
                g = detail
                sol = g['solutions']['2']
                c = sol['candidate_consensus_separation']
                fields.update(k=g['screen_candidate_k'],cut=sol['normalized_cut'],consensus=c['silhouette'],
                              negative=c['negative_fraction'],small=min(sol['child_sizes']),large=max(sol['child_sizes']))
                fields.update({m:v['mean_silhouette'] for m,v in sol['native_view_separation'].items()})
            fields.update(gap=g['candidate_eigengap'],second=sorted(g['eigengaps'].values())[-2])
            fields.update({'gap'+n:v for n,v in g['eigengaps'].items()})
        if z['tool_name']=='representation_concordance':
            native = detail['native_view_membership_alignment']
            for suffix, field in [('', 'silhouette'),('_neg','negative_fraction')]:
                fields.update({prefix+m+suffix:v[field] for m,v in native.items()})
                if suffix:
                    other = [native[m][field] for m in ('wsi','rna','wxs')]
                    fields[prefix+'nonct_min_neg'],fields[prefix+'nonct_max_neg'] = min(other),max(other)
                for tag,mods in [('',native),('3',['ct','rna','wsi'])]:
                    vals = [native[m][field] for m in mods]
                    fields[prefix+'min'+tag+suffix] = min(vals)
                    fields[prefix+'max'+tag+suffix] = max(vals)
        if z['tool_name']=='wxs_mutation_enrichment':
            panel = detail['driver_panel']['results']
            vhl = next(row for row in panel if row['gene']=='VHL')
            fields.update({prefix+'n':detail['set_n'],prefix+'VHL':vhl['set_mutated_n'],
                           prefix+'driver':vhl['q_driver'],prefix+'global':vhl['q_global'],
                           prefix+'all':min(row['q_driver'] for row in panel if row['q_driver'] is not None)})
        values.update({m:(ref,v) for m,v in fields.items()})
        for obs in report['observations']:
            # Restrict verifier checks to exact scalar paths, no fuzzy value search.
            raw = detail
            for part in obs['metric'].split('.'):
                raw = raw.get(part) if isinstance(raw,dict) else None
            match = re.fullmatch(r'(ct|wsi|rna|wxs)[ ._]+(silhouette|negative_fraction)',obs['metric'].lower())
            if match and z['tool_name']=='representation_concordance':
                raw = native[match[1]][match[2]]
            literal = str(obs['value'])
            if isinstance(raw,(float,int)) and re.fullmatch(r'-?\d+(?:\.\d+)?',literal):
                claims.append(('Verifier',ref,obs['metric'],literal,raw))
    reason = re.sub(r'ER:[^ )\],;]+|K\d_C\d+(?:_M_K\d_C\d+)?|PBRM1|TP53|mTORC1|BAP1','',action['reason'])
    numbers = re.findall(r'-?\d+(?:\.\d+)?',re.sub(r'(?<=\d)-(?=\d)',' ',reason))
    fields = FIELDS[key].split()
    assert len(numbers)==len(fields),(key,numbers,fields)
    for field, literal in zip(fields,numbers):
        if field=='skip':
            continue
        ref, raw = values[field.rstrip('%')]
        claims.append(('Router',ref,field,literal,raw*100 if field.endswith('%') else raw))
    for role,ref,field,literal,actual in claims:
        tolerance = 0.5*10**-len(literal.partition('.')[2])
        yield dict(id=key,role=role,ref=ref,field=field,literal=literal,actual=actual,
                   matched=abs(float(literal)-actual)<=tolerance+1e-12)


def review():
    decisions, evidence, claims, events = [], [], [], {}
    for key,d,rs in audit():
        action = d['router']
        refs = action['evidence_report_refs']
        targets = set(action['target_ids'])
        claims.extend(check_claims(key,action,rs))
        available, cited, valid, exact = set(), set(), [], {}
        for ref,a in rs.items():
            z,r = a['result'],a['report']
            dim = z['dimension']
            target = set(z['target_ids'])
            relation = ('partition' if not target else 'exact' if target==targets else
                        'side' if target<targets else 'neighbor' if target & targets else 'other')
            linked = (z['status']=='success' and a['round']<d['round'] and z['tool_name'] in r['tool_refs']
                      and bool(r['metric_refs']) and set(r['metric_refs'])<=set(z['metric_refs']))
            if relation in ('side','exact'):
                available.add(dim)
            if relation=='exact':
                exact[a['focus']] = a
            if ref in refs:
                cited.add(dim)
                valid.append(linked and relation in ('side','exact'))
            evidence.append(dict(id=key,ref=ref,relation=relation,linked=linked,cited=ref in refs,
                                 dimension=dim,tool=z['tool_name'],request_ref=z['request_ref'],
                                 targets='|'.join(z['target_ids']),interpretation=r['dimension_interpretation'],
                                 limitations=json.dumps(r['limitations'],ensure_ascii=False),
                                 **{k:v for k,v in a.items() if k not in ('result','report')}))
        assert len(valid)==len(refs)
        assert set(d['result']['metric_refs'])<=set().union(*(set(rs[r]['result']['metric_refs']) for r in refs))
        row = dict(id=key,operation=d['operation'],n_reports=len(rs),n_cited=len(refs),n_valid=sum(valid),
                   traceable=bool(valid) and all(valid),available='|'.join(sorted(available)),
                   cited='|'.join(sorted(cited)),uncited='|'.join(sorted(available-cited)))
        if d['operation']=='merge':
            first,second = exact['boundary_representation'],exact['boundary_structure']
            assert first['round']<second['round'] and first['source']==second['source']=='llm_router'
            native,structure_raw = [next(iter(a['result']['metrics']['pair'].values())) for a in (first,second)]
            views = {m:x['silhouette'] for m,x in native['native_view_membership_alignment'].items()}
            question = second['question'].lower()
            row.update(**views, mixed_sign=min(views.values())<0<max(views.values()),
                       first=first['round'],followup=second['round'],
                       explicit_conflict=bool(re.search('conflict|disagreement|discordant',question)),
                       eigengap_k=structure_raw['union_eigengap']['candidate_k'],
                       ari=structure_raw['independent_two_way_spectral_ari'],
                       mentions_ari=bool(re.search(r'\bARI\b|spectral agreement',action['reason'])))
        else:
            row.update(first=exact['internal_subdivision']['round'])
        for dimension in ['cross_modal_consistency','biological_support','confounder_exclusion','known_label_echo']:
            row[dimension] = 'cited' if dimension in cited else 'uncited' if dimension in available else 'not_obtained'
        decisions.append(row)
        events[key]=d
    assert len(events)==26
    (HERE/'decisions.json').write_text(json.dumps(events,indent=2,ensure_ascii=False)+'\n')
    for name,rows in [('review',decisions),('evidence',evidence),('claims',claims)]:
        pd.DataFrame(rows).to_csv(HERE/f'{name}.csv',index=False)
    return events


if __name__ == '__main__':
    comparisons(review())
