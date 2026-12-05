"""固定种子的重复分组、多标签启发式分层；整图分配，禁止跨组泄漏。"""
import csv,json,hashlib
import numpy as np
from .common import settings,sha,save

def allocate(records,duplicates,near_candidates,targets,seed):
    ids=sorted(r['id'] for r in records);parent={key:key for key in ids}
    def find(key):
        while parent[key]!=key:parent[key]=parent[parent[key]];key=parent[key]
        return key
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    # 精确重复、解码后重复和保守近重复候选均不跨集合；不删除样本。
    for edge in duplicates+near_candidates:
        members=edge['ids']
        for key in members[1:]:union(members[0],key)
    groups={};by_id={r['id']:r for r in records}
    for key in ids:groups.setdefault(find(key),[]).append(key)
    features={g:np.array([sum(by_id[i]['pixel_counts'][c]>0 for i in members) for c in range(8)],dtype=float) for g,members in groups.items()}
    frequency=np.sum(list(features.values()),axis=0);rng=np.random.default_rng(seed)
    # 同稀有度用种子打散，排序与字典输入顺序无关。
    tie={g:float(rng.random()) for g in sorted(groups)}
    order=sorted(groups,key=lambda g:(-float(np.sum(features[g]/np.maximum(frequency,1))),-len(groups[g]),tie[g]))
    roles=list(targets);sizes=np.zeros(len(roles));counts=np.zeros((len(roles),8))
    desired=np.array([targets[k] for k in roles],dtype=float)
    expected=desired[:,None]/sum(desired)*frequency
    assignment={}
    for group in order:
        n=len(groups[group]);f=features[group];allowed=[i for i in range(len(roles)) if sizes[i]+n<=desired[i]]
        if not allowed:allowed=list(range(len(roles)))
        costs=[]
        for i in allowed:
            delta=np.sum(((counts[i]+f-expected[i])**2-(counts[i]-expected[i])**2)/(expected[i]+1))
            delta+=2*((sizes[i]+n-desired[i])**2-(sizes[i]-desired[i])**2)/(desired[i]+1)
            # 组放不下时允许小幅偏离，但强烈惩罚超额；实际数量必须报告。
            delta+=1000*max(0,sizes[i]+n-desired[i])
            costs.append((float(delta),i))
        chosen=min(costs)[1];sizes[chosen]+=n;counts[chosen]+=f
        for key in groups[group]:assignment[key]={'split':roles[chosen],'group':group}
    return assignment

def check_split(records,assignment):
    ids={r['id'] for r in records}
    if ids!=set(assignment):raise ValueError('划分遗漏或多出样本')
    if any(v['split'] not in {'train','validation','test'} for v in assignment.values()):raise ValueError('非法划分名称')
    for field in ['group','image_sha256','decoded_rgb_sha256']:
        seen={}
        for r in records:
            entry=assignment[r['id']];key=entry['group'] if field=='group' else r[field]
            if key in seen and seen[key]!=entry['split']:raise ValueError(f'{field}跨集合')
            seen[key]=entry['split']
    return True

def main():
    cfg,paths=settings();out=paths['results_root'];audit_path=out/'audit/audit.json'
    audit=json.loads(audit_path.read_text(encoding='utf-8'))
    if audit['errors']:raise ValueError('审计存在错误，拒绝划分')
    if audit['audit_config']!=cfg:raise ValueError('配置已变化，请先重跑audit')
    for r in audit['records']:
        if sha(paths['dataset_root']/r['image'])!=r['image_sha256'] or sha(paths['dataset_root']/r['mask'])!=r['mask_sha256']:
            raise ValueError('数据在审计后变化，拒绝划分')
    records=audit['records'];assignment=allocate(records,audit['duplicates'],audit['near_candidates'],cfg['targets'],cfg['seed'])
    check_split(records,assignment)
    summary={}
    for role in cfg['targets']:
        subset=[r for r in records if assignment[r['id']]['split']==role]
        summary[role]={'images':len(subset),'target':cfg['targets'][role],
            'class_image_presence':[sum(r['pixel_counts'][c]>0 for r in subset) for c in range(8)],
            'class_pixels':[sum(r['pixel_counts'][c] for r in subset) for c in range(8)]}
    result={'seed':cfg['seed'],'method':'rare-label-first grouped multilabel greedy objective; not guaranteed optimal',
        'audit_sha256':sha(audit_path),'assignments':assignment,'summary':summary,'group_count':len({r['group'] for r in assignment.values()}),
        'corpus_fingerprint':hashlib.sha256(json.dumps([(r['id'],r['image_sha256'],r['mask_sha256']) for r in records],sort_keys=True).encode()).hexdigest(),
        'mapping_confirmed_at_creation':(out/'audit/classes_frozen.json').exists(),
        'training_requires':'audit/classes_frozen.json must exist and match audit before training',
        'test_policy':'whole images held out until all model/prompt rules frozen',
        'notes':'Near candidates conservatively grouped, not deleted. Group size may cause target deviations.',
        'missing_class_warnings':[f'{role}: class {c}' for role in summary for c,n in enumerate(summary[role]['class_image_presence']) if n==0]}
    destination=out/'splits/split.json'
    # 映射的确认状态可在后续改变，但划分本身不因此重采样。
    if destination.exists():
        old=json.loads(destination.read_text(encoding='utf-8'))
        if old['assignments']!=assignment or old['corpus_fingerprint']!=result['corpus_fingerprint']:raise ValueError('已有固定划分或原始数据不同，拒绝覆盖')
        # 仅颜色/名称确认等审计元信息变化时，更新绑定；固定ID集合不变。
    save(destination,result)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with (destination.parent/'split.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['id','split','group','image','semantic_mask'])
        for r in records:writer.writerow([r['id'],assignment[r['id']]['split'],assignment[r['id']]['group'],r['image'],r['mask']])
    save(destination.parent/'boundary_checks.json',{'passed':True,'images':len(records),'whole_image_split':True,
        'group_overlap':0,'sha256_overlap':0,'decoded_pixel_hash_overlap':0,'summary':summary,
        'missing_class_warnings':result['missing_class_warnings']})
    print(json.dumps(summary,ensure_ascii=True,indent=2))
if __name__=='__main__':main()
