"""Tabulate existing canonical evaluation and paired bootstrap artifacts."""
import csv
import json
from pathlib import Path

ROOT = Path('runs/20261219_sampling')
METRICS = ('frame_ROC_AUC', 'frame_PR_AUC', 'within_video_macro_ROC_AUC')
ARMS = ['g10', 'default', 'g40', 'l025', 'l1']
DATASETS = ['HateMM', 'HateClipSeg', 'DeHate']


def read(p):
    return json.loads(p.read_text())


def results(ds, arm):
    d = ROOT/'scores'/arm/ds
    config = read(d/'config.json')
    metrics = d/'results/full/metrics.json'
    ci = ROOT/'ci'/arm/ds/'full.json'
    m = read(metrics)['per_dataset'][0]
    ref = read(ROOT/'scores/default'/ds/'results/full/metrics.json')['per_dataset'][0]
    assert m['dataset'] == ds and m['n_videos_overlap'] == ref['n_videos_overlap']
    row = dict(dataset=ds, global_frames=config['global_frames'], local_fps=config['local_fps'],
               videos=m['n_videos_overlap'], arm=arm)
    if arm != 'default':
        diffs = read(ci)
        assert diffs['n_boot_valid']==2000 and diffs['n_videos']==row['videos']
    for key,name in zip(METRICS,('roc','ap','w')):
        row[name] = 100*m[key]
        if arm != 'default':
            delta = diffs[name+'_diff_pp']
            assert abs(delta['point']-100*(m[key]-ref[key])) < 1e-8
            row[name+'_delta_pp'] = delta['point']
            row[name+'_lo'],row[name+'_hi'] = delta['ci95']
            for variant in ['fixed_weights','weights_only']:
                path = d/'results'/variant/'metrics.json'
                control = read(path)['per_dataset'][0]
                row[name+'_'+variant] = 100*control[key]
                if name == 'w':
                    assert abs(control[key]-(m if variant=='fixed_weights' else ref)[key]) < 1e-10
    row['source'] = str(metrics)
    row['paired'] = str(ci) if arm!='default' else ''
    return row


def main():
    rows = [results(ds,a) for ds in DATASETS for a in ARMS]
    with (ROOT/'sensitivity.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (ROOT/'sensitivity.md').open('w') as f:
        print('# HateSpan 抽帧敏感性实验\n',file=f)
        print('Development-selected。固定 Qwen3-VL-8B、8 秒窗口和 4 FPS 评测网格。改变 Reader 采样时同步更新融合预算。默认配置为 20 帧、0.5 FPS。各项以百分数报告，括号内为相对默认配置的百分点差值及视频配对 bootstrap 95% 区间，2,000 次重采样，未做多重比较校正。\n',file=f)
        print('每套数据前 3 行比较全局帧数，后 2 行与默认行比较局部采样率。DeHate 使用 1,341 条视频推理，1,151 条与评测标注匹配。\n',file=f)
        for ds in DATASETS:
            print('## '+ds+'\n',file=f)
            print('|全局帧|局部 FPS|ROC|AP|W-AUC|\n|---:|---:|---:|---:|---:|',file=f)
            for r in rows:
                if r['dataset']!=ds:
                    continue
                vals=[]
                for m in ['roc','ap','w']:
                    val=f'{r[m]:.2f}'
                    if r['arm']!='default':
                        val+=f" ({r[m+'_delta_pp']:+.2f} [{r[m+'_lo']:+.2f}, {r[m+'_hi']:+.2f}])"
                    vals.append(val)
                print('|',r['global_frames'],'|',r['local_fps'],'|',' | '.join(vals),'|',file=f)
            print('',file=f)
        print('## 复核路径\n',file=f)
        print('数值来自 `runs/20261219_sampling/scores/<arm>/<dataset>/results/full/metrics.json`，区间来自 `runs/20261219_sampling/ci/<arm>/<dataset>/full.json`。逐行路径及对照见 [CSV](sensitivity.csv)。`fixed_weights` 仅改变输入，`weights_only` 只改变融合预算。二者的 W-AUC 分别与完整变体和默认配置一致。\n',file=f)
        print('全局帧数为采样预算，沿用原始末尾解码失败时少取帧的规则。10、20、40 帧分别有 2、3、6 条视频未取满，未删视频。',file=f)
    print('DONE',len(rows))

if __name__=='__main__':
    main()
