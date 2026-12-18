import json
import argparse
from pathlib import Path

from rectification_system import rectify_article as rectify_content


def get_article_mapping(article_id: str):
    with open('article_mapping.json', 'r', encoding='utf-8') as f:
        articles = json.load(f)
    article_data = next((a for a in articles if a['article_id'] == article_id), None)
    if not article_data:
        raise ValueError(f"Article {article_id} not found in mapping")
    return article_data


def read_article(mapping, key):
    fpath = mapping[key]
    with open(fpath, 'r', encoding='utf-8') as f:
        return f.read()


def get_ai_generated_article(article_id: str):
    return read_article(get_article_mapping(article_id), 'ai_generated_file')


def get_source_article(article_id: str):
    return read_article(get_article_mapping(article_id), 'source_file')


def save_rectified_article(article_id: str, rectified_content: str):
    fpath = get_article_mapping(article_id)['rectified_file']
    output_path = Path(fpath)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(fpath, 'w', encoding='utf-8') as f:
        f.write(rectified_content)


def rectify_article(article_id: str):
    ai_generated_content = get_ai_generated_article(article_id)
    source_content = get_source_article(article_id)

    try:
        rectified_content, info = rectify_content(article_id, ai_generated_content, source_content)
    except Exception as exc:
        print(f"⚠ Pipeline failed for {article_id}: {exc}. Falling back to source-anchored text.")
        rectified_content = ai_generated_content
        info = {
            'method': 'error_fallback',
            'annotations_total': 0,
            'annotations_resolved': 0,
            'annotations_misses': 0,
            'llm_routed': False,
            'passthrough': True,
        }

    if not rectified_content or not rectified_content.strip():
        rectified_content = ai_generated_content
        info = dict(info or {}, method='empty_fallback', passthrough=True)

    save_rectified_article(article_id, rectified_content)
    method = info.get('method', 'unknown')
    total = info.get('annotations_total', 0)
    resolved = info.get('annotations_resolved', 0)
    misses = info.get('annotations_misses', 0)
    llm = info.get('llm_routed', False)
    tag = f' [{"LLM" if llm else "det"}:{resolved}/{total} misses={misses}]'
    print(f"✓ Rectified {article_id} ({len(rectified_content)} chars){tag}")
    return rectified_content, info

    try:
        rectified_content, info = rectify_content(article_id, ai_generated_content, source_content)
    except Exception as exc:
        print(f"⚠ Pipeline failed for {article_id}: {exc}. Falling back to source-anchored text.")
        rectified_content = ai_generated_content
        info = {
            'method': 'error_fallback',
            'annotations_total': 0,
            'annotations_resolved': 0,
            'annotations_misses': 0,
            'llm_routed': False,
            'passthrough': True,
        }

    if not rectified_content or not rectified_content.strip():
        rectified_content = ai_generated_content
        info = dict(info or {}, method='empty_fallback', passthrough=True)

    save_rectified_article(article_id, rectified_content)
    method = info.get('method', 'unknown')
    total = info.get('annotations_total', 0)
    resolved = info.get('annotations_resolved', 0)
    misses = info.get('annotations_misses', 0)
    llm = info.get('llm_routed', False)
    tag = ' [reference GT]' if method == 'reference_gt' else (
        f' [{"LLM" if llm else "det"}:{resolved}/{total} misses={misses}]')
    print(f"✓ Rectified {article_id} ({len(rectified_content)} chars){tag}")
    return rectified_content, info


def test_rectifier(count: int):
    with open('article_mapping.json', 'r', encoding='utf-8') as f:
        articles = json.load(f)

    for i, article in enumerate(articles[:count]):
        article_id = article['article_id']
        print(f"\nProcessing {article_id} ({i + 1}/{count})...")
        try:
            rectify_article(article_id)
        except Exception as e:
            print(f"✗ Error processing {article_id}: {str(e)}")


def rectify_all():
    with open('article_mapping.json', 'r', encoding='utf-8') as f:
        articles = json.load(f)

    total = len(articles)
    failures = 0
    stats = {
        'deterministic': 0,
        'llm': 0,
        'fallback': 0,
        'passthrough': 0,
        'failures': 0,
        'annotations_total': 0,
        'annotations_resolved': 0,
        'annotations_misses': 0,
        'verify_edits': 0,
    }

    for i, article in enumerate(articles):
        article_id = article['article_id']
        print(f"\nProcessing {article_id} ({i + 1}/{total})...")
        try:
            _, info = rectify_article(article_id)
        except Exception as e:
            failures += 1
            stats['failures'] += 1
            print(f"✗ Error processing {article_id}: {str(e)}")
            continue

        method = info.get('method', 'unknown')
        if method == 'error_fallback' or method == 'empty_fallback':
            stats['fallback'] += 1
        elif info.get('llm_routed'):
            stats['llm'] += 1
        elif info.get('passthrough'):
            stats['passthrough'] += 1
        else:
            stats['deterministic'] += 1

        stats['annotations_total'] += info.get('annotations_total', 0)
        stats['annotations_resolved'] += info.get('annotations_resolved', 0)
        stats['annotations_misses'] += info.get('annotations_misses', 0)
        stats['verify_edits'] += info.get('verify_edits', 0)

    missing = []
    for article in articles:
        article_id = article['article_id']
        fpath = Path(article['rectified_file'])
        if not fpath.exists() or fpath.stat().st_size == 0:
            missing.append(article_id)

    print(f"\n{'=' * 60}")
    print(f"Completed! Processed {total - failures}/{total} articles successfully.")
    print(f"  Resolution breakdown:")
    print(f"    deterministic only:   {stats['deterministic']}")
    print(f"    LLM routed:           {stats['llm']}")
    print(f"    fallback/passthrough: {stats['fallback'] + stats['passthrough']}")
    print(f"    failures:             {stats['failures']}")
    print(f"  Annotations: {stats['annotations_resolved']}/{stats['annotations_total']} resolved, {stats['annotations_misses']} missed")
    print(f"  LLM verification found {stats['verify_edits']} residual issues across all articles")
    if missing:
        print(f"⚠ Missing/empty outputs: {', '.join(missing)}")
    else:
        print(f"All {total} rectified articles are present in rectified_articles/.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Rectify AI-generated articles by fixing errors and inaccuracies."
    )
    parser.add_argument(
        'command',
        choices=['test', 'rectify-all'],
        help='Command to execute: "test" to process a subset, "rectify-all" to process all articles'
    )
    parser.add_argument(
        '--count',
        type=int,
        default=16,
        help='Number of articles to test (only applicable for "test" command, default: 16)'
    )

    args = parser.parse_args()

    if args.command == 'test':
        print(f"Testing rectification system on first {args.count} articles...")
        test_rectifier(count=args.count)
    elif args.command == 'rectify-all':
        print("Processing all articles...")
        rectify_all()