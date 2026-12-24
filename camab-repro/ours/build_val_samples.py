"""
实验 B 数据准备：在 HotpotQA fullwiki validation split 上采样带 gold answer / supporting facts 的样本。

背景：复现用的 output/test_data/samples_hotpot_*_max40.json 采自 hotpot_qa 的 test split，
HF 版的 test split 中 answer / supporting_facts 全为空（匿名化），validation split（7405 条）才有 gold，
且 validation 与 test 的问题完全不重叠，所以实验 B 用同一套采样协议在 validation 上重新采样。

采样协议与原 pipeline (llmexp/utils/evaluation.py::load_and_sample_data) 一致：
  random.seed(42) -> indices = list(range(len(dataset))); random.shuffle(indices)
  -> 顺序遍历，跳过 len(sentences) > max_segments，收集前 n_sample 条。

输出：
  output/ours/samples_hotpot_val_100_max40.json
  output/ours/samples_hotpot_val_20_max40.json   (前 20 条，idx 0..19，前缀一致，便于 pilot)
"""
import argparse
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

SYSTEM_HOTPOT = ("You are a helpful assistant that can answer questions concisely "
                 "based only on the context provided.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_sample', type=int, default=100)
    ap.add_argument('--max_segments', type=int, default=40)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out_dir', type=str, default='output/ours')
    args = ap.parse_args()

    from llmexp.data.hotpot import HotpotDataset

    ds = HotpotDataset(split='validation')
    raw = ds.dataset
    total = len(raw)
    indices = list(range(total))
    random.seed(args.seed)
    random.shuffle(indices)

    samples = []
    checked = 0
    n_unmatched_sf = 0
    n_sf_missing = 0
    for i in indices:
        checked += 1
        item = raw[i]
        contexts = item['context']['sentences']
        titles = item['context']['title']
        segs = [s for ctx in contexts for s in ctx]
        if len(segs) > args.max_segments:
            continue
        # 与 HotpotSample.flatten_supporting_facts_indices 等价，但对缺失 title 容错
        title_to_ti = {}
        for ti, t in enumerate(titles):
            title_to_ti.setdefault(t, ti)
        flat_idx = {}
        fi = 0
        for ti, ctx in enumerate(contexts):
            for si in range(len(ctx)):
                flat_idx[(ti, si)] = fi
                fi += 1
        sf = []
        for t, sid in zip(item['supporting_facts']['title'], item['supporting_facts']['sent_id']):
            ti = title_to_ti.get(t)
            if ti is None or (ti, int(sid)) not in flat_idx:
                n_unmatched_sf += 1
                continue
            sf.append(flat_idx[(ti, int(sid))])
        sf = sorted(set(sf))
        if not sf:
            n_sf_missing += 1
            continue
        samples.append({
            'segment': segs,
            'system': SYSTEM_HOTPOT,
            'question': item['question'],
            'supporting_facts_indices': sf,
            'answer': item['answer'],
            'idx': len(samples),
        })
        if len(samples) == args.n_sample:
            break
    if n_unmatched_sf or n_sf_missing:
        print(f'warning: unmatched sf entries={n_unmatched_sf}, samples skipped due to empty sf={n_sf_missing}')

    os.makedirs(args.out_dir, exist_ok=True)
    p_main = os.path.join(args.out_dir, f'samples_hotpot_val_{args.n_sample}_max{args.max_segments}.json')
    with open(p_main, 'w') as f:
        json.dump(samples, f)
    print(f'saved {p_main}: n={len(samples)}, checked={checked}/{total}')

    if args.n_sample >= 20:
        p20 = os.path.join(args.out_dir, f'samples_hotpot_val_20_max{args.max_segments}.json')
        with open(p20, 'w') as f:
            json.dump(samples[:20], f)
        print(f'saved {p20}: first 20 of {p_main}')

    lens = [len(s['segment']) for s in samples]
    n_sf = [len(s['supporting_facts_indices']) for s in samples]
    n_ans = sum(1 for s in samples if s['answer'])
    print(f'n_segments min/med/max = {min(lens)}/{int(statistics.median(lens))}/{max(lens)}')
    print(f'non-empty answer: {n_ans}/{len(samples)}')
    print(f'supporting_facts count min/med/max = {min(n_sf)}/{int(statistics.median(n_sf))}/{max(n_sf)}')
    print(f'first sample: answer={samples[0]["answer"]!r} sf_idx={samples[0]["supporting_facts_indices"]}')
    # sanity: answer appears inside some segment?
    import re
    def norm(s):
        return re.sub(r'[^a-z0-9 ]', '', s.lower())
    in_ctx = sum(1 for s in samples if norm(s['answer']) and any(norm(s['answer']) in norm(seg) for seg in s['segment']))
    print(f'answer string appears in context: {in_ctx}/{len(samples)}')


if __name__ == '__main__':
    main()
