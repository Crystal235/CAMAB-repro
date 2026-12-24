"""
实验 B：CAMAB 引导的上下文压缩（RAG 上下文裁剪）——生成脚本。

对每个 validation 样本、每个条件（选择器 × 预算），用同一本地 Qwen2.5-7B-Instruct
（同一模板/贪婪解码）在裁剪后的上下文上重新回答。

条件（18 个）：
  full                         不裁剪（参照，同时作为 BERTScore 的 reference 回答）
  oracle                       只保留 gold supporting-facts 句子（上界参照）
  mab_p25 / mab_p50 / mab_p75  CAMAB θ 取 top-p 比例
  mab_pos                      CAMAB θ>0 自适应保留（全 <=0 取 top-1）
  loo_p25 / loo_p50 / loo_p75  LOO θ top-p（若 attr 存在）
  shap_p50                     SHAP θ top-p（若 attr 存在，可省略）
  bm25_p25 / bm25_p50 / bm25_p75  BM25（question 为 query）top-p，无 LLM 成本基线
  random_p25 / random_p50 / random_p75  random seed 0
  random_s1_p50 / random_s2_p50         random seed 1, 2（p50 的多种子方差）

输出：JSONL，一行一个 (idx, condition)：
  idx, condition, selector, p, kept_indices, n_kept, n_segments,
  n_sf, n_sf_kept, input_tokens, input_chars, gen_tokens, answer, elapsed
按 (idx, condition) 断点续跑；按 prompt 长度排序后以 batch 方式 generate。

用法：
  CAMAB_LOAD_IN_4BIT=1 python ours/run_compression.py --n_sample 20 --cuda_id 1
"""
import argparse
import json
import logging
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("transformers").setLevel(logging.ERROR)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.dirname(__file__))

from compression_selectors import (bm25_scores, top_p_indices, positive_indices,
                       random_indices, oracle_indices)

ALL_CONDITIONS = [
    'full', 'oracle',
    'mab_p25', 'mab_p50', 'mab_p75', 'mab_pos',
    'loo_p25', 'loo_p50', 'loo_p75',
    'shap_p50',
    'bm25_p25', 'bm25_p50', 'bm25_p75',
    'random_p25', 'random_p50', 'random_p75', 'random_s1_p50', 'random_s2_p50',
]


def load_attr(path):
    """读 attr jsonl，返回 {idx: {'theta': [...], 'response': str}}（若文件不存在返回 {}）。"""
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            d = item.get('data', {})
            if 'idx' in d and 'theta' in item:
                out[d['idx']] = item
    return out


def resolve_kept_indices(cond, sample, theta_map):
    """给定条件名和样本，返回保留的段 index 列表（原文顺序）。若依赖的 attr 不存在返回 None。"""
    segs = sample['segment']
    n = len(segs)
    if cond == 'full':
        return list(range(n))
    if cond == 'oracle':
        return oracle_indices(sample.get('supporting_facts_indices', []), n)

    selector, suffix = cond.split('_', 1)
    if selector in ('mab', 'loo', 'shap'):
        if sample['idx'] not in theta_map:
            return None
        theta = theta_map[sample['idx']]['theta']
        if len(theta) != n:
            return None
        if suffix == 'pos':
            return positive_indices(theta)
        p = int(suffix[1:]) / 100.0
        return top_p_indices(theta, p)
    if selector == 'bm25':
        p = int(suffix[1:]) / 100.0
        return top_p_indices(bm25_scores(segs, sample['question']), p)
    if selector == 'random':
        # 形如 p25 / p50 / s1_p50 / s2_p50
        if suffix.startswith('s'):
            seed_str, p_str = suffix.split('_', 1)
            seed = int(seed_str[1:])
            p = int(p_str[1:]) / 100.0
        else:
            seed = 0
            p = int(suffix[1:]) / 100.0
        return random_indices(n, p, seed)
    raise ValueError(f'unknown condition: {cond}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_sample', type=int, default=100)
    ap.add_argument('--max_segments', type=int, default=40)
    ap.add_argument('--samples_path', type=str, default=None)
    ap.add_argument('--attr_dir', type=str, default='output/ours/attr')
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--conditions', nargs='+', default=None,
                    help='默认 ALL_CONDITIONS；可指定子集（如 full mab_p50 random_p50）')
    ap.add_argument('--local_model_path', type=str, default=os.environ.get('CAMAB_MODEL_PATH', 'Qwen/Qwen2.5-7B-Instruct'))
    ap.add_argument('--cuda_id', type=str, default=None)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--max_new_tokens', type=int, default=256)
    ap.add_argument('--max_jobs', type=int, default=0, help='>0 时只跑前 N 个未完成 job（冒烟用）')
    args = ap.parse_args()

    from llmexp.utils.config import setup_environment
    setup_environment(cuda_visible_devices=args.cuda_id)

    import torch
    from llmexp.llm.qwen import QwenWrapper
    from llmexp.utils.evaluation import load_test_data

    samples_path = args.samples_path or f'output/ours/samples_hotpot_val_{args.n_sample}_max{args.max_segments}.json'
    samples = load_test_data(samples_path)[:args.n_sample]
    # 统一按 idx 0..n-1 排序
    samples = sorted(samples, key=lambda s: s['idx'])
    print(f'Loaded {len(samples)} validation samples from {samples_path}', flush=True)

    # 归因 θ（缺失则对应条件自动跳过）
    n = len(samples)
    attr_paths = {
        'mab': os.path.join(args.attr_dir, f'local_qwen_hotpot_val_mab_iter_40_n{n}_max{args.max_segments}.jsonl'),
        'loo': os.path.join(args.attr_dir, f'local_qwen_hotpot_val_loo_n{n}_max{args.max_segments}.jsonl'),
        'shap': os.path.join(args.attr_dir, f'local_qwen_hotpot_val_shap_niter_40_n{n}_max{args.max_segments}.jsonl'),
    }
    theta_maps = {k: load_attr(p) for k, p in attr_paths.items()}
    for k, m in theta_maps.items():
        print(f'attr[{k}]: {len(m)}/{n} samples ({attr_paths[k]})', flush=True)

    conditions = args.conditions or ALL_CONDITIONS
    out_path = args.out or f'output/ours/compression/compression_val_n{n}_max{args.max_segments}.jsonl'
    if os.path.dirname(out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    try:
                        o = json.loads(line)
                        done.add((o['idx'], o['condition']))
                    except (json.JSONDecodeError, KeyError):
                        continue
    print(f'resume: {len(done)} existing (idx, condition) results in {out_path}', flush=True)

    # 加载模型
    wrapper = QwenWrapper(checkpoint=args.local_model_path, device='cuda')
    tok = wrapper.tokenizer
    model = wrapper.model
    template = wrapper.template
    device = model.device

    # 左 padding 以便 batch generate
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if getattr(tok, 'pad_token', None) is None:
        tok.add_special_tokens({'pad_token': tok.eos_token})

    # 构造 jobs（prompt 在生成前一次性构建）
    jobs = []
    skipped = 0
    cond_cache = {}
    for s in samples:
        nseg = len(s['segment'])
        sf = set(int(i) for i in s.get('supporting_facts_indices', []))
        for cond in conditions:
            if (s['idx'], cond) in done:
                continue
            sel_name = cond.split('_', 1)[0]
            kept = resolve_kept_indices(cond, s, theta_maps.get(sel_name, {}))
            if kept is None:
                skipped += 1
                continue
            kept_segs = [s['segment'][i] for i in kept]
            prompt = template(kept_segs, s['question'])
            tok_ids = tok(prompt, add_special_tokens=False)['input_ids']
            jobs.append({
                'idx': s['idx'],
                'condition': cond,
                'kept_indices': kept,
                'n_kept': len(kept),
                'n_segments': nseg,
                'n_sf': len(sf),
                'n_sf_kept': len(sf.intersection(kept)),
                'input_tokens': len(tok_ids),
                'input_chars': sum(len(s['segment'][i]) for i in kept),
                'prompt': prompt,
            })
    if skipped:
        print(f'skipped {skipped} jobs (missing attr)', flush=True)
    if args.max_jobs and len(jobs) > args.max_jobs:
        # 冒烟：按顺序取前 max_jobs（只取 idx 最小的样本，便于检查）
        jobs = jobs[:args.max_jobs]

    total = len(jobs)
    print(f'jobs to run: {total} (batch_size={args.batch_size}, max_new_tokens={args.max_new_tokens})', flush=True)
    if total == 0:
        print('nothing to do.')
        return

    # 按 prompt 长度排序后分批，减少 padding 浪费
    jobs.sort(key=lambda j: j['input_tokens'])
    t_start = time.time()
    write_mode = 'a' if os.path.exists(out_path) else 'w'
    fout = open(out_path, write_mode)

    processed = 0
    for b0 in range(0, total, args.batch_size):
        batch = jobs[b0:b0 + args.batch_size]
        prompts = [j['prompt'] for j in batch]
        enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids=enc['input_ids'],
                attention_mask=enc['attention_mask'],
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        gen_ids = out[:, enc['input_ids'].shape[1]:]
        for j, row in zip(batch, gen_ids):
            row_list = row.tolist()
            # 有效生成 token 数（去掉 batch padding 的 pad token）
            gen_tokens = int(sum(1 for t in row_list if t != tok.pad_token_id))
            text = tok.decode(row, skip_special_tokens=True).strip()
            rec = {k: j[k] for k in ('idx', 'condition', 'kept_indices', 'n_kept', 'n_segments',
                                      'n_sf', 'n_sf_kept', 'input_tokens', 'input_chars')}
            sel, _, suf = j['condition'].partition('_')
            rec['selector'] = sel
            rec['answer'] = text
            rec['gen_tokens'] = gen_tokens
            fout.write(json.dumps(rec) + '\n')
        fout.flush()
        processed += len(batch)
        el = time.time() - t_start
        rate = processed / max(el, 1e-6)
        eta = (total - processed) / max(rate, 1e-6)
        print(f'[{processed}/{total}] batch {len(batch)} | {el:.1f}s elapsed | {rate:.2f} jobs/s | eta {eta/60:.1f} min', flush=True)
    fout.close()
    print(f'all done -> {out_path} ({processed} new results, {time.time()-t_start:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
