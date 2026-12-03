"use client";

import { useState } from "react";
import {
  Activity, ArrowDownToLine, ArrowRight, AudioLines, Bell, BookOpen,
  Check, ChevronDown, CircleHelp, Clapperboard, Clock3, Film, FolderOpen,
  Gauge, Image as ImageIcon, Layers3, LayoutDashboard, Menu, MessageSquareText,
  MoreHorizontal, Play, Plus, Search, Settings2, ShieldCheck, Sparkles,
  WandSparkles, X, Zap, Send
} from "lucide-react";

type Mode = "Text to video" | "Image to video" | "Video restyle";
type NavItem = "Overview" | "Create video" | "Auto Edit" | "Social Media" | "My projects" | "AI assistant" | "Model hub" | "Settings";

const navItems: { label: NavItem; icon: typeof LayoutDashboard }[] = [
  { label: "Overview", icon: LayoutDashboard },
  { label: "Create video", icon: Clapperboard },
  { label: "Auto Edit", icon: Film },
  { label: "Social Media", icon: Send },
  { label: "My projects", icon: FolderOpen },
  { label: "AI assistant", icon: WandSparkles },
  { label: "Model hub", icon: Layers3 },
  { label: "Settings", icon: Settings2 }
];

export default function Home() {
  const [activeNav, setActiveNav] = useState<NavItem>("Overview");
  const [mode, setMode] = useState<Mode>("Text to video");
  const [prompt, setPrompt] = useState("");
  const [aspect, setAspect] = useState("16:9");
  const [duration, setDuration] = useState("5 seconds");
  const [showMobileNav, setShowMobileNav] = useState(false);
  const [notice, setNotice] = useState("");

  const chooseNav = (item: NavItem) => {
    setActiveNav(item);
    setShowMobileNav(false);
    if (item === "Auto Edit") { window.location.href = "/editor"; return; }
    if (item === "Social Media") { window.location.href = "/social"; return; }
    if (item === "Create video") { window.location.href = "/generate"; return; }
    else if (item !== "Overview") setNotice(item + " workspace is being prepared for the next build phase.");
    else setNotice("");
  };

  const startDraft = () => {
    if (!prompt.trim()) {
      setNotice("Add a video idea first.");
      return;
    }
    const targetDuration = duration === "5 seconds" ? "5" : duration === "10 seconds" ? "10" : "12";
    const targetAspect = aspect === "4:5" ? "3:4" : aspect;
    const params = new URLSearchParams({ prompt: prompt.trim(), aspect: targetAspect, duration: targetDuration });
    window.location.href = `/generate?${params.toString()}`;
  };

  return (
    <main className="min-h-screen bg-studio-bg">
      <div className="flex min-h-screen">
        <aside className={`fixed inset-y-0 left-0 z-40 flex w-[250px] flex-col border-r border-studio-line bg-[#0d1019] px-5 py-6 transition-transform lg:static lg:translate-x-0 ${showMobileNav ? "translate-x-0" : "-translate-x-full"}`}>
          <div className="mb-10 flex items-center gap-3 px-1">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-studio-teal to-studio-violet text-[#08110f] shadow-glow"><Clapperboard size={21}/></div>
            <div><div className="font-semibold tracking-tight">Video Studio</div><div className="text-[11px] text-studio-muted">YOUR CREATIVE WORKSPACE</div></div>
            <button className="ml-auto text-studio-muted lg:hidden" onClick={() => setShowMobileNav(false)} aria-label="Close navigation"><X size={18}/></button>
          </div>
          <div className="mb-3 px-2 text-[10px] font-semibold uppercase tracking-[.18em] text-[#69738b]">Workspace</div>
          <nav className="space-y-1">
            {navItems.map(({ label, icon: Icon }) => (
              <button key={label} onClick={() => chooseNav(label)} className={`flex w-full items-center gap-3 rounded-xl px-3 py-3 text-left text-sm transition ${activeNav === label ? "bg-[#1a2630] text-studio-teal ring-1 ring-studio-teal/15" : "text-[#a0a8ba] hover:bg-white/[.04] hover:text-white"}`}>
                <Icon size={17}/><span>{label}</span>{label === "Model hub" && <span className="ml-auto h-1.5 w-1.5 rounded-full bg-studio-teal"/>}
              </button>
            ))}
          </nav>
          <div className="mt-auto">
            <div className="rounded-2xl border border-studio-line bg-[#121927] p-4">
              <div className="mb-2 flex items-center gap-2 text-sm font-medium"><Zap size={15} className="text-studio-teal"/> Studio status</div>
              <div className="mb-3 flex items-center gap-2 text-xs text-[#9ba5b8]"><span className="h-2 w-2 rounded-full bg-amber-400"/> Provider setup pending</div>
              <p className="text-[11px] leading-5 text-[#7e899e]">Connect and test generation services before creating live videos.</p>
            </div>
            <div className="mt-5 flex items-center gap-3 border-t border-studio-line pt-5">
              <div className="flex h-9 w-9 items-center justify-center rounded-full bg-gradient-to-br from-[#315d61] to-[#604e91] text-xs font-bold">VS</div>
              <div className="min-w-0 flex-1"><div className="text-sm font-medium">My workspace</div><div className="text-xs text-studio-muted">Personal studio</div></div>
              <MoreHorizontal size={18} className="text-studio-muted"/>
            </div>
          </div>
        </aside>

        {showMobileNav && <button aria-label="Close menu overlay" onClick={() => setShowMobileNav(false)} className="fixed inset-0 z-30 bg-black/60 lg:hidden"/>}

        <section className="min-w-0 flex-1">
          <header className="sticky top-0 z-20 flex h-[72px] items-center justify-between border-b border-studio-line bg-[#090b12]/90 px-5 backdrop-blur-xl sm:px-8">
            <div className="flex items-center gap-3">
              <button onClick={() => setShowMobileNav(true)} className="text-studio-muted lg:hidden" aria-label="Open menu"><Menu size={21}/></button>
              <div><div className="text-sm text-studio-muted">Workspace / <span className="text-white">{activeNav}</span></div></div>
            </div>
            <div className="flex items-center gap-3">
              <div className="hidden items-center gap-2 rounded-full border border-studio-line px-3 py-2 text-xs text-[#a3acc0] sm:flex"><span className="h-2 w-2 rounded-full bg-amber-400"/> Setup in progress</div>
              <button className="rounded-full border border-studio-line p-2 text-studio-muted hover:text-white" aria-label="Notifications"><Bell size={17}/></button>
              <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#273d43] text-xs font-semibold text-studio-teal">J</div>
            </div>
          </header>

          <div className="mx-auto max-w-[1450px] px-5 py-8 sm:px-8 lg:px-10">
            <div className="mb-8 flex flex-col justify-between gap-5 md:flex-row md:items-end">
              <div>
                <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-studio-teal/20 bg-studio-teal/[.07] px-3 py-1.5 text-[11px] font-medium text-studio-teal"><Sparkles size={13}/> THE CREATOR WORKSPACE</div>
                <h1 className="text-3xl font-semibold tracking-tight sm:text-[38px]">Make something <span className="bg-gradient-to-r from-studio-teal to-studio-violet bg-clip-text text-transparent">remarkable.</span></h1>
                <p className="mt-2 max-w-xl text-sm leading-6 text-[#929caf]">Turn ideas into videos with AI-assisted planning, generation and editingâall in one studio.</p>
              </div>
              <button onClick={() => chooseNav("Create video")} className="inline-flex items-center justify-center gap-2 rounded-xl bg-studio-teal px-4 py-3 text-sm font-semibold text-[#07120f] transition hover:brightness-110"><Plus size={17}/> New project</button>
            </div>

            <div className="mb-8 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              {[
                { label: "Projects created", value: "0", note: "Your workspace is fresh", icon: Film },
                { label: "Videos generated", value: "0", note: "No generation jobs yet", icon: Play },
                { label: "Provider status", value: "Setup", note: "API connection required", icon: Activity },
                { label: "Available models", value: "0 active", note: "Waiting for model checks", icon: Layers3 }
              ].map(({ label, value, note, icon: Icon }) => (
                <div key={label} className="rounded-2xl border border-studio-line bg-studio-panel p-5">
                  <div className="mb-5 flex items-center justify-between"><span className="text-xs text-[#929caf]">{label}</span><Icon size={17} className="text-studio-teal"/></div>
                  <div className="text-2xl font-semibold">{value}</div><div className="mt-1 text-[11px] text-[#6f7a90]">{note}</div>
                </div>
              ))}
            </div>

            <div className="grid gap-6 xl:grid-cols-[minmax(0,1.55fr)_minmax(300px,.8fr)]">
              <div id="create" className="overflow-hidden rounded-2xl border border-studio-line bg-studio-panel">
                <div className="flex items-center justify-between border-b border-studio-line px-5 py-4 sm:px-6">
                  <div><div className="flex items-center gap-2 font-medium"><WandSparkles size={17} className="text-studio-teal"/> Create a video</div><div className="mt-1 text-xs text-studio-muted">Start with a prompt or your own media.</div></div>
                  <span className="rounded-full border border-studio-line px-2.5 py-1 text-[10px] text-[#9ba5b8]">DRAFT WORKSPACE</span>
                </div>
                <div className="p-5 sm:p-6">
                  <div className="mb-3 text-xs font-medium text-[#aab3c5]">Choose creation mode</div>
                  <div className="mb-6 grid grid-cols-3 gap-2">
                    {(["Text to video", "Image to video", "Video restyle"] as Mode[]).map((item) => (
                      <button key={item} onClick={() => setMode(item)} className={`rounded-xl border px-2 py-3 text-center text-[11px] transition sm:text-xs ${mode === item ? "border-studio-teal/50 bg-studio-teal/[.08] text-studio-teal" : "border-studio-line bg-[#0d111b] text-[#8994a9] hover:border-[#46516a]"}`}>
                        {item === "Text to video" ? <MessageSquareText className="mx-auto mb-2" size={17}/> : item === "Image to video" ? <ImageIcon className="mx-auto mb-2" size={17}/> : <Film className="mx-auto mb-2" size={17}/>}
                        {item}
                      </button>
                    ))}
                  </div>
                  <div className="mb-2 flex items-center justify-between"><label htmlFor="prompt" className="text-xs font-medium text-[#aab3c5]">Describe your video</label><button onClick={() => setNotice("AI prompt enhancement will be available when the text assistant API is connected.")} className="flex items-center gap-1 text-[11px] text-studio-teal"><Sparkles size={12}/> Enhance prompt</button></div>
                  <textarea id="prompt" value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder={mode === "Text to video" ? "A cinematic shot of a lone astronaut walking across a glowing alien desert at sunset..." : mode === "Image to video" ? "Describe how you want your uploaded image to move..." : "Describe the new visual style and changes for your video..."} className="min-h-[145px] w-full resize-y rounded-xl border border-studio-line bg-[#0b0f18] p-4 text-sm leading-6 text-white outline-none placeholder:text-[#59647a] focus:border-studio-teal/50"/>
                  <div className="mt-4 grid gap-3 sm:grid-cols-2">
                    <div><label className="mb-2 block text-[11px] text-[#8994a9]">Aspect ratio</label><div className="relative"><select value={aspect} onChange={(e) => setAspect(e.target.value)} className="w-full appearance-none rounded-xl border border-studio-line bg-[#0b0f18] px-3 py-3 text-xs outline-none focus:border-studio-teal/50"><option>16:9</option><option>9:16</option><option>1:1</option><option>4:5</option></select><ChevronDown size={14} className="pointer-events-none absolute right-3 top-3.5 text-studio-muted"/></div></div>
                    <div><label className="mb-2 block text-[11px] text-[#8994a9]">Target duration</label><div className="relative"><select value={duration} onChange={(e) => setDuration(e.target.value)} className="w-full appearance-none rounded-xl border border-studio-line bg-[#0b0f18] px-3 py-3 text-xs outline-none focus:border-studio-teal/50"><option>5 seconds</option><option>10 seconds</option><option>15 seconds</option><option>30 seconds</option></select><ChevronDown size={14} className="pointer-events-none absolute right-3 top-3.5 text-studio-muted"/></div></div>
                  </div>
                  <div className="mt-5 flex flex-col justify-between gap-3 border-t border-studio-line pt-5 sm:flex-row sm:items-center">
                    <div className="flex items-center gap-2 text-[11px] text-[#78849a]"><ShieldCheck size={14} className="text-studio-teal"/> No generation charge until a provider is selected.</div>
                    <button onClick={startDraft} className="inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-studio-teal to-[#8de9cf] px-5 py-3 text-xs font-bold text-[#07120f] hover:brightness-110">Prepare generation <ArrowRight size={15}/></button>
                  </div>
                  {notice && <div className="mt-4 flex items-start gap-2 rounded-xl border border-studio-teal/20 bg-studio-teal/[.06] p-3 text-xs leading-5 text-[#b8d7d0]"><CircleHelp size={15} className="mt-0.5 shrink-0 text-studio-teal"/><span>{notice}</span><button onClick={() => setNotice("")} className="ml-auto text-[#8ea69f]" aria-label="Dismiss"><X size={14}/></button></div>}
                </div>
              </div>

              <div className="space-y-6">
                <div className="overflow-hidden rounded-2xl border border-studio-line bg-studio-panel">
                  <div className="flex items-center justify-between border-b border-studio-line px-5 py-4"><div className="font-medium">Preview canvas</div><MoreHorizontal size={18} className="text-studio-muted"/></div>
                  <div className="studio-grid p-5">
                    <div className="relative flex aspect-video items-center justify-center overflow-hidden rounded-xl border border-white/10 bg-[radial-gradient(ellipse_at_50%_80%,rgba(81,224,193,.16),transparent_55%),linear-gradient(135deg,#171c2d,#0b101b_70%)]">
                      <div className="absolute left-5 top-5 rounded-md border border-white/10 bg-black/20 px-2 py-1 text-[9px] tracking-widest text-[#9da8bd]">LIVE PREVIEW</div>
                      <div className="text-center"><div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border border-studio-teal/20 bg-studio-teal/10 text-studio-teal"><Play size={20}/></div><div className="text-xs font-medium text-[#d5dbea]">Your video will appear here</div><div className="mt-1 text-[10px] text-[#768198]">Create a project to get started</div></div>
                    </div>
                    <div className="mt-4 flex items-center justify-between text-[10px] text-[#758198]"><span>{aspect} Â· {duration}</span><span className="flex items-center gap-1"><Clock3 size={12}/> No preview yet</span></div>
                  </div>
                </div>

                <div className="rounded-2xl border border-studio-line bg-studio-panel p-5">
                  <div className="mb-4 flex items-center justify-between"><div className="font-medium">Connected providers</div><button onClick={() => chooseNav("Model hub")} className="text-[11px] text-studio-teal">Manage</button></div>
                  {[
                    { name: "Agnes AI", detail: "Video generation", icon: AudioLines },
                    { name: "Hugging Face", detail: "Inference providers", icon: Layers3 },
                    { name: "BytePlus", detail: "ModelArk services", icon: Zap }
                  ].map(({name,detail,icon:Icon}) => <div key={name} className="flex items-center gap-3 border-t border-studio-line py-3 first:border-0"><div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#1b2432] text-studio-teal"><Icon size={15}/></div><div className="min-w-0 flex-1"><div className="text-xs font-medium">{name}</div><div className="text-[10px] text-[#768198]">{detail}</div></div><span className="rounded-full bg-amber-400/10 px-2 py-1 text-[9px] text-amber-300">Not tested</span></div>)}
                  <div className="mt-2 rounded-lg bg-[#0c111b] p-3 text-[10px] leading-5 text-[#7e899e]">API credentials are not stored in this interface. Secure server-side setup is the next step.</div>
                </div>
              </div>
            </div>

            <div className="mt-7 rounded-2xl border border-studio-line bg-studio-panel p-5 sm:p-6">
              <div className="mb-4 flex items-center justify-between"><div><div className="font-medium">Recent projects</div><div className="mt-1 text-xs text-studio-muted">Your latest creative work will show up here.</div></div><button onClick={() => chooseNav("My projects")} className="text-xs text-studio-teal">View all <ArrowRight size={13} className="ml-1 inline"/></button></div>
              <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-studio-line bg-[#0c1019] py-9 text-center"><div className="mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-[#1a2231] text-[#8b97ac]"><FolderOpen size={19}/></div><div className="text-xs font-medium text-[#c4ccda]">No projects yet</div><div className="mt-1 text-[11px] text-[#778399]">Your saved projects and generated videos will appear here.</div></div>
            </div>
            <footer className="mt-8 flex flex-col justify-between gap-2 border-t border-studio-line pt-5 text-[10px] text-[#69758b] sm:flex-row"><span>AI Video Studio Â· Early build</span><span className="flex items-center gap-1"><ShieldCheck size={12}/> Provider integrations are not active until tested.</span></footer>
          </div>
        </section>
      </div>
    </main>
  );
}
