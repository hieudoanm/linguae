import type { Metadata } from 'next';
import { Inter } from 'next/font/google';
import type { FC, ReactNode } from 'react';
import Footer from '@/components/molecules/Footer';
import Navbar from '@/components/molecules/Navbar';
import './globals.css';

const THEME_INIT_SCRIPT = `(function(){try{var t=localStorage.getItem('voice-theme');if(!t){t='voice-dark';}document.documentElement.setAttribute('data-theme',t);}catch(e){}})();`;

const inter = Inter({ subsets: ['latin'] });

const GITHUB = 'https://github.com/hieudoanm/open.voice';
const BASE = process.env.NODE_ENV === 'production' ? '/open.voice' : '';
const LOGO =
  process.env.NODE_ENV === 'production' ? '/open.voice/logo.svg' : '/logo.svg';

const NAV_LINKS = [
  { label: 'Features', href: '#features' },
  { label: 'Demo', href: '#demo' },
  { label: 'How it works', href: '#how-it-works' },
  { label: 'Install', href: '#install' },
  { label: 'Docs', href: '/docs/' },
  { label: 'Blog', href: '/blog/' },
  { label: 'Downloads', href: '/downloads/' },
];

const DESCRIPTION =
  'OpenVoice is a local-first voice toolkit: identify text language with a character-level CNN trained from scratch, transcribe media with whisper.cpp, and dictate from your microphone — no cloud calls, no pretrained weights, nothing leaves your machine.';

export const metadata: Metadata = {
  metadataBase: new URL('https://hieudoanm.github.io/open.voice/'),
  title: {
    default: 'OpenVoice — Local-first voice tools',
    template: '%s — OpenVoice',
  },
  description: DESCRIPTION,
  keywords: [
    'language identification',
    'langdetect',
    'local-first',
    'Rust',
    'CLI',
    'HTTP server',
    'MCP server',
    'privacy',
  ],
  authors: [
    { name: 'hieudoan', url: 'https://github.com/hieudoanm/open.voice' },
  ],
  category: 'software',
  openGraph: {
    siteName: 'OpenVoice',
    type: 'website',
    title: 'OpenVoice — Local-first voice tools',
    description: DESCRIPTION,
    url: 'https://hieudoanm.github.io/open.voice/',
    images: ['/og.png'],
  },
  twitter: { card: 'summary_large_image', images: ['/og.png'] },
  icons: {
    icon: [
      { url: `${BASE}/favicon.ico`, sizes: 'any' },
      { url: `${BASE}/favicon.svg`, type: 'image/svg+xml' },
    ],
  },
};

const JSON_LD = {
  '@context': 'https://schema.org',
  '@graph': [
    {
      '@type': 'WebSite',
      name: 'OpenVoice',
      url: 'https://hieudoanm.github.io/open.voice/',
      description:
        'OpenVoice is a local-first voice toolkit: identify text language with a character-level CNN trained from scratch, transcribe media with whisper.cpp, and dictate from your microphone — no cloud calls, no pretrained weights, nothing leaves your machine.',
    },
    {
      '@type': 'SoftwareApplication',
      name: 'OpenVoice',
      applicationCategory: 'UtilitiesApplication',
      description:
        'OpenVoice is a local-first voice toolkit: identify text language with a character-level CNN trained from scratch, transcribe media with whisper.cpp, and dictate from your microphone — no cloud calls, no pretrained weights, nothing leaves your machine.',
      url: 'https://hieudoanm.github.io/open.voice/',
      codeRepository: 'https://github.com/hieudoanm/open.voice',
      offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
    },
  ],
};

interface RootLayoutProps {
  children: ReactNode;
}

const RootLayout: FC<RootLayoutProps> = ({ children }) => (
  <html
    lang="en"
    data-theme="voice-dark"
    suppressHydrationWarning
    className={`scroll-smooth antialiased motion-reduce:scroll-auto ${inter.className}`}>
    <body className="bg-base-100 text-base-content m-0 leading-relaxed">
      <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(JSON_LD) }}
      />
      <Navbar
        name="OpenVoice"
        logoSrc={LOGO}
        links={NAV_LINKS}
        githubUrl={GITHUB}
      />
      {children}
      <Footer
        name="open-voice"
        tagline="Local-first voice tools · GPL-3.0"
        githubUrl={GITHUB}
      />
    </body>
  </html>
);

export default RootLayout;
