import type { Metadata } from 'next';
import type { FC } from 'react';

import {
  PiAppleLogo,
  PiPackage,
  PiBrain,
  PiLinuxLogo,
  PiTerminal,
  PiWindowsLogo,
} from 'react-icons/pi';
import DownloadsTemplate from '@/components/templates/DownloadsTemplate';
import type { DownloadCell } from '@/components/templates/DownloadsTemplate';

export const metadata: Metadata = {
  title: 'Downloads',
  description:
    'Download Linguae — local-first language identification — as a desktop app or CLI for macOS, Windows, and Linux.',
  alternates: { canonical: '/downloads/' },
};

const GITHUB = 'https://github.com/hieudoanm/linguae';
const RELEASES = `${GITHUB}/releases/latest/download`;
const RELEASE_PAGE = `${GITHUB}/releases/latest`;
const INSTALL_SH = `curl -fsSL ${GITHUB}/raw/master/scripts/install.sh`;

const CLI: DownloadCell[] = [
  {
    name: 'macOS (Silicon)',
    icon: PiAppleLogo,
    desc: 'Apple Silicon Macs — M1 and later.',
    assets: [
      {
        label: 'Apple Silicon',
        href: `${RELEASES}/cli-linguae-aarch64-apple-darwin`,
      },
    ],
  },
  {
    name: 'macOS (Intel)',
    icon: PiAppleLogo,
    desc: 'Intel-based Macs.',
    assets: [
      { label: 'Intel', href: `${RELEASES}/cli-linguae-x86_64-apple-darwin` },
    ],
  },
  {
    name: 'Linux',
    icon: PiLinuxLogo,
    desc: 'x86_64 GNU/Linux distributions.',
    assets: [
      {
        label: 'x86_64',
        href: `${RELEASES}/cli-linguae-x86_64-unknown-linux-gnu`,
      },
    ],
  },
  {
    name: 'Windows',
    icon: PiWindowsLogo,
    desc: 'Windows 10/11, x86_64.',
    assets: [
      {
        label: '.exe',
        href: `${RELEASES}/cli-linguae-x86_64-pc-windows-msvc.exe`,
      },
    ],
  },
];

const DESKTOP: DownloadCell[] = [
  {
    name: 'macOS (Silicon)',
    icon: PiAppleLogo,
    desc: 'Apple Silicon Macs — M1 and later.',
    assets: [
      {
        label: '.dmg',
        href: `${RELEASES}/desktop-linguae-aarch64-apple-darwin.dmg`,
      },
      {
        label: '.app.zip',
        href: `${RELEASES}/desktop-linguae-aarch64-apple-darwin.app.zip`,
      },
    ],
  },
  {
    name: 'macOS (Intel)',
    icon: PiAppleLogo,
    desc: 'Intel-based Macs.',
    assets: [
      {
        label: '.dmg',
        href: `${RELEASES}/desktop-linguae-x86_64-apple-darwin.dmg`,
      },
      {
        label: '.app.zip',
        href: `${RELEASES}/desktop-linguae-x86_64-apple-darwin.app.zip`,
      },
    ],
  },
  {
    name: 'Linux',
    icon: PiLinuxLogo,
    desc: 'x86_64 GNU/Linux distributions.',
    assets: [
      {
        label: '.deb',
        href: `${RELEASES}/desktop-linguae-x86_64-unknown-linux-gnu.deb`,
      },
      {
        label: '.rpm',
        href: `${RELEASES}/desktop-linguae-x86_64-unknown-linux-gnu.rpm`,
      },
      {
        label: '.AppImage',
        href: `${RELEASES}/desktop-linguae-x86_64-unknown-linux-gnu.AppImage`,
      },
    ],
  },
  {
    name: 'Windows',
    icon: PiWindowsLogo,
    desc: 'Windows 10/11, x86_64.',
    assets: [
      {
        label: 'MSI',
        href: `${RELEASES}/desktop-linguae-x86_64-pc-windows-msvc.msi`,
      },
      {
        label: 'Setup (.exe)',
        href: `${RELEASES}/desktop-linguae-x86_64-pc-windows-msvc-setup.exe`,
      },
    ],
  },
];

const MODELS: DownloadCell[] = [
  {
    name: 'joblib (scikit-learn)',
    icon: PiBrain,
    desc: 'scikit-learn joblib export of the CharCNN weights.',
    assets: [{ label: 'joblib', href: `${RELEASES}/model-linguae.joblib` }],
  },
  {
    name: 'pkl (pickle)',
    icon: PiBrain,
    desc: 'Python pickle — config, numpy weights, vocab, labels.',
    assets: [{ label: 'pickle', href: `${RELEASES}/model-linguae.pkl` }],
  },
  {
    name: 'pt (PyTorch)',
    icon: PiBrain,
    desc: 'PyTorch checkpoint — config and state_dict.',
    assets: [{ label: 'PyTorch', href: `${RELEASES}/model-linguae.pt` }],
  },
  {
    name: 'CLI artifact',
    icon: PiPackage,
    desc: 'Full artifact bundle the linguae CLI loads at runtime.',
    assets: [
      { label: 'Artifact (.zip)', href: `${RELEASES}/cli-linguae-model.zip` },
    ],
  },
];

const Downloads: FC = () => (
  <DownloadsTemplate
    title="Download Linguae"
    tagline="Desktop app or command-line tool — language identification that runs entirely on your machine."
    releaseUrl={RELEASE_PAGE}
    sections={[
      { icon: PiTerminal, title: 'CLI', cells: CLI, dropdown: true },
      { icon: PiPackage, title: 'Desktop', cells: DESKTOP, dropdown: true },
      ...(MODELS.length > 0
        ? [{ icon: PiBrain, title: 'Models', cells: MODELS }]
        : []),
    ]}
    panels={[
      {
        icon: PiAppleLogo,
        title: 'macOS: unsigned app workaround',
        body: (
          <>
            The macOS builds are not signed or notarized, so Gatekeeper will
            block the first launch. Either right-click the app and choose{' '}
            <strong>Open</strong>, or remove the quarantine attribute:
          </>
        ),
        command: 'xattr -dr com.apple.quarantine /Applications/Linguae.app',
      },
      {
        icon: PiTerminal,
        title: 'Install script',
        body: (
          <>
            Downloads the right prebuilt binary, or builds from source if no
            release matches your platform. Installs to <code>~/.local/bin</code>
            .
          </>
        ),
        command: INSTALL_SH,
      },
    ]}
  />
);

export default Downloads;
