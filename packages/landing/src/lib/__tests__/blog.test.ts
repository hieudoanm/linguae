import { describe, expect, it } from 'vitest';
import { getPost, getPosts } from '../blog';

describe('blog', () => {
  it('returns the published posts sorted by order', () => {
    const posts = getPosts();
    expect(posts.length).toBeGreaterThanOrEqual(6);
    const orders = posts.map((p) => p.order).filter((o) => o !== undefined);
    expect(orders).toEqual([...orders].sort((a, b) => a - b));
    expect(posts[0]?.slug).toBe('machine-learning-linguae');
  });

  it('parses frontmatter, tags, and renders html', () => {
    const post = getPost('machine-learning-char-cnn');
    expect(post).toBeDefined();
    expect(post?.title).toContain('Character-Level CNN');
    expect(post?.tags).toContain('cnn');
    expect(post?.html).toContain('<h1');
    expect(post?.html).toContain('id=');
    expect(post?.text.length).toBeGreaterThan(100);
  });

  it('renders internal links with the production basePath', () => {
    const post = getPost('machine-learning-linguae');
    expect(post?.html).toContain('/blog/machine-learning-char-cnn/');
  });

  it('rejects unknown and unsafe slugs', () => {
    expect(getPost('does-not-exist')).toBeUndefined();
    expect(getPost('../etc/passwd')).toBeUndefined();
    expect(getPost('UPPER')).toBeUndefined();
  });
});
