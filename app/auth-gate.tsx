"use client";

import { FormEvent, useEffect, useState } from "react";
import type { Session } from "@supabase/supabase-js";
import { getSupabaseBrowserClient } from "../lib/supabase/client";

export default function AuthGate({ children }: { children: React.ReactNode }) {
  const [session, setSession] = useState<Session | null>(null);
  const [loading, setLoading] = useState(true);
  const [mode, setMode] = useState<"signin" | "signup">("signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    let alive = true;
    let supabase;
    try {
      supabase = getSupabaseBrowserClient();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Supabase is not configured.");
      setLoading(false);
      return;
    }

    supabase.auth.getSession().then(({ data, error: sessionError }) => {
      if (!alive) return;
      if (sessionError) setError(sessionError.message);
      setSession(data.session);
      setLoading(false);
    });

    const { data: listener } = supabase.auth.onAuthStateChange((_event, nextSession) => {
      if (alive) setSession(nextSession);
    });

    return () => {
      alive = false;
      listener.subscription.unsubscribe();
    };
  }, []);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    setMessage("");
    try {
      const supabase = getSupabaseBrowserClient();
      if (mode === "signup") {
        const { data, error: authError } = await supabase.auth.signUp({ email: email.trim(), password });
        if (authError) throw authError;
        if (!data.session) {
          setMessage("Account created. Check your email for the confirmation link, then return here to sign in.");
        } else {
          setMessage("Your account is ready.");
        }
      } else {
        const { error: authError } = await supabase.auth.signInWithPassword({ email: email.trim(), password });
        if (authError) throw authError;
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Authentication failed. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  async function signOut() {
    setError("");
    const { error: signOutError } = await getSupabaseBrowserClient().auth.signOut();
    if (signOutError) setError(signOutError.message);
  }

  if (loading) {
    return <main className="min-h-screen grid place-items-center bg-[#090b12] text-white"><p className="text-sm text-[#9ba5b8]">Connecting securely to your workspace…</p></main>;
  }

  if (session) {
    return <div className="min-h-screen bg-[#090b12]">
      <div className="fixed right-4 top-4 z-50 flex items-center gap-3 rounded-full border border-white/10 bg-[#121927] px-3 py-2 text-xs text-[#cbd5e1] shadow-xl">
        <span className="max-w-[180px] truncate">{session.user.email}</span>
        <button onClick={signOut} className="rounded-full bg-white/10 px-3 py-1.5 font-semibold text-white hover:bg-white/15">Sign out</button>
      </div>
      {children}
      {error && <p role="alert" className="fixed bottom-4 left-4 z-50 rounded-lg bg-red-950 px-4 py-3 text-sm text-red-100">{error}</p>}
    </div>;
  }

  return <main className="min-h-screen bg-[#090b12] px-4 py-10 text-white">
    <div className="mx-auto flex min-h-[80vh] max-w-md flex-col justify-center">
      <div className="mb-8 text-center">
        <div className="mx-auto mb-4 grid h-14 w-14 place-items-center rounded-2xl bg-gradient-to-br from-[#35d6c1] to-[#604e91] text-xl font-black text-[#07120f]">VS</div>
        <p className="text-xs font-semibold uppercase tracking-[.2em] text-[#35d6c1]">Your creative workspace</p>
        <h1 className="mt-3 text-3xl font-semibold tracking-tight">{mode === "signin" ? "Welcome back" : "Create your account"}</h1>
        <p className="mt-2 text-sm leading-6 text-[#9ba5b8]">Sign in to save projects and access your private video workspace.</p>
      </div>
      <form onSubmit={submit} className="rounded-2xl border border-white/10 bg-[#121927] p-6 shadow-2xl">
        <label className="mb-2 block text-sm text-[#cbd5e1]" htmlFor="auth-email">Email address</label>
        <input id="auth-email" type="email" autoComplete="email" required value={email} onChange={e => setEmail(e.target.value)} className="mb-4 w-full rounded-xl border border-white/10 bg-[#090f18] px-4 py-3 text-sm outline-none focus:border-[#35d6c1]" placeholder="you@example.com" />
        <label className="mb-2 block text-sm text-[#cbd5e1]" htmlFor="auth-password">Password</label>
        <input id="auth-password" type="password" autoComplete={mode === "signin" ? "current-password" : "new-password"} minLength={6} required value={password} onChange={e => setPassword(e.target.value)} className="w-full rounded-xl border border-white/10 bg-[#090f18] px-4 py-3 text-sm outline-none focus:border-[#35d6c1]" placeholder="At least 6 characters" />
        {error && <p role="alert" className="mt-4 rounded-lg border border-red-400/20 bg-red-950/40 p-3 text-sm text-red-200">{error}</p>}
        {message && <p role="status" className="mt-4 rounded-lg border border-[#35d6c1]/20 bg-[#35d6c1]/10 p-3 text-sm text-[#9ce9df]">{message}</p>}
        <button disabled={busy} className="mt-6 w-full rounded-xl bg-[#35d6c1] px-4 py-3 text-sm font-bold text-[#07120f] transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-60">{busy ? "Please wait…" : mode === "signin" ? "Sign in" : "Create account"}</button>
        <p className="mt-5 text-center text-sm text-[#9ba5b8]">
          {mode === "signin" ? "New to Video Studio?" : "Already have an account?"}{" "}
          <button type="button" onClick={() => { setMode(mode === "signin" ? "signup" : "signin"); setError(""); setMessage(""); }} className="font-semibold text-[#35d6c1] hover:underline">{mode === "signin" ? "Create account" : "Sign in"}</button>
        </p>
      </form>
      <p className="mt-6 text-center text-xs text-[#64748b]">Your account is secured by Supabase Authentication.</p>
    </div>
  </main>;
}
