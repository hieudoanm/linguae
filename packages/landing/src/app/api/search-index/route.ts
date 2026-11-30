import { getPosts } from '@/lib/blog';
import { getDocPages } from '@/lib/docs';

export const dynamic = 'force-static';

export function GET() {
  const docs = getDocPages().map(({ slug, title, section, toc, text }) => ({
    kind: 'doc',
    slug,
    title,
    section,
    href: slug ? `/docs/${slug}/` : '/docs/',
    headings: toc.map((h) => h.text),
    text,
  }));
  const posts = getPosts().map(({ slug, title, description, tags, text }) => ({
    kind: 'post',
    slug,
    title,
    section: 'blog',
    href: `/blog/${slug}/`,
    headings: [],
    text: `${description ?? ''} ${tags.join(' ')} ${text}`,
  }));
  return Response.json([...docs, ...posts]);
}
