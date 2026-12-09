import type { MetadataRoute } from 'next';
import { getPosts } from '@/lib/blog';
import { getDocPages } from '@/lib/docs';

export const dynamic = 'force-static';

const SITE_URL = 'https://hieudoanm.github.io/open.voice/';

const sitemap = (): MetadataRoute.Sitemap => {
  const docs = getDocPages().map((p) => ({
    url: p.slug ? `${SITE_URL}docs/${p.slug}/` : `${SITE_URL}docs/`,
    changeFrequency: 'monthly' as const,
    priority: 0.7,
  }));
  const posts = getPosts().map((p) => ({
    url: `${SITE_URL}blog/${p.slug}/`,
    changeFrequency: 'monthly' as const,
    priority: 0.6,
  }));
  return [
    { url: `${SITE_URL}`, changeFrequency: 'weekly', priority: 1 },
    { url: `${SITE_URL}docs/`, changeFrequency: 'weekly', priority: 0.9 },
    { url: `${SITE_URL}blog/`, changeFrequency: 'weekly', priority: 0.8 },
    ...docs.filter((d) => d.url !== `${SITE_URL}docs/`),
    ...posts,
  ];
};

export default sitemap;
