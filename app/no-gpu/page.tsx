'use client';

import { useEffect } from 'react';
import Link from 'next/link';

export default function PersonalVideoGeneratorPage() {
  useEffect(() => {
    // The old No-GPU page depended on the Agnes video API.
    // Video Studio now uses its own browser-based motion and export engine.
    window.location.replace('/studio/index.html');
  }, []);

  return (
    <main className="min-h-screen bg-[#090b12] text-white flex items-center justify-center p-6">
      <section className="max-w-md text-center">
        <h1 className="text-xl font-semibold">Opening the native Video Studio…</h1>
        <p className="mt-3 text-sm text-slate-400">
          The old Agnes-powered generator has been retired. Continue in the native creator,
          which uses the storyboard and scene-image workflow with the built-in motion editor.
        </p>
        <Link
          href="/studio/index.html"
          className="mt-6 inline-flex rounded-xl bg-[#67ddc2] px-5 py-3 text-sm font-semibold text-[#06130f]"
        >
          Open native Video Studio
        </Link>
      </section>
    </main>
  );
}
