import type { Metadata } from 'next';
import Link from 'next/link';
import type { FC } from 'react';
import { getPosts } from '@/lib/blog';

export const metadata: Metadata = {
  title: 'Series',
  description:
    'Curated series on language identification, character-level CNNs, Candle training in Rust, and machine learning.',
  alternates: { canonical: '/blog/series/' },
};

const series = [
  {
    slug: 'machine-learning',
    title: 'Machine Learning with OpenVoice',
    description:
      'A deep dive into the character-level CNN at the heart of OpenVoice: architecture, Candle training loop, dataset curation, evaluation, and the artifact format.',
    posts: [
      'machine-learning-voice',
      'machine-learning-char-cnn',
      'machine-learning-training-loop',
      'machine-learning-language-data',
      'machine-learning-evaluation',
      'machine-learning-artifact',
      'machine-learning-dataset-explorer',
      'machine-learning-char-encoding',
      'machine-learning-language-id',
      'machine-learning-char-lm',
      'machine-learning-word-alignment',
      'machine-learning-language-distance',
      'machine-learning-script-readability',
      'machine-learning-stopword-detection',
      'machine-learning-spelling-correction',
      'machine-learning-word-ngram-lid',
      'machine-learning-bilingual-sentiment',
      'machine-learning-romance-stemming',
      'machine-learning-fake-word-detection',
      'machine-learning-named-entities',
      'machine-learning-translation-shift',
      'machine-learning-typo-channel-model',
      'machine-learning-word-order',
      'machine-learning-cross-lingual-lexicon',
      'machine-learning-subword-lid',
      'machine-learning-ne-linking',
      'machine-learning-readability',
      'machine-learning-adjective-position',
      'machine-learning-numerals',
      'machine-learning-cognates',
    ],
  },
];

const SeriesPage: FC = () => {
  const posts = getPosts();
  const postMap = new Map(posts.map((post) => [post.slug, post]));

  return (
    <main>
      <section className="py-20">
        <div className="mx-auto w-full max-w-3xl px-5">
          <h1 className="m-0 text-4xl leading-tight tracking-normal text-balance">
            Series
          </h1>
          <p className="text-base-content/60 mt-3 text-lg">
            Curated collections of posts exploring language identification and
            machine learning in Rust.
          </p>

          <div className="mt-10 space-y-8">
            {series.map((item) => (
              <div
                key={item.slug}
                className="card border-base-300 bg-base-100 border p-6">
                <h2 className="text-base-content m-0 text-xl leading-tight">
                  {item.title}
                </h2>
                <p className="text-base-content/60 mt-2 text-sm">
                  {item.description}
                </p>
                <div className="mt-4 space-y-2">
                  {item.posts.map((slug) => {
                    const post = postMap.get(slug);
                    if (!post) return null;
                    return (
                      <Link
                        key={slug}
                        href={`/blog/${slug}/`}
                        className="border-base-content/10 group bg-base-200/40 hover:border-primary/50 flex items-center justify-between rounded-lg border px-4 py-3 text-sm no-underline">
                        <span className="text-base-content group-hover:text-primary font-medium">
                          {post.title}
                        </span>
                        <span className="text-primary">→</span>
                      </Link>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>
    </main>
  );
};

export default SeriesPage;
