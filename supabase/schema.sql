-- Video Studio database schema.
-- This schema has already been applied to the dedicated Video Studio project.
-- All user-owned tables use Row Level Security (RLS).

create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  display_name text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.projects (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  title text not null default 'Untitled project',
  description text,
  status text not null default 'draft' check (status in ('draft','queued','processing','completed','failed')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.generation_jobs (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  project_id uuid references public.projects(id) on delete set null,
  provider text,
  model text,
  mode text not null check (mode in ('text_to_video','image_to_video','video_restyle')),
  prompt text not null,
  aspect_ratio text not null default '16:9',
  duration_seconds integer,
  status text not null default 'draft' check (status in ('draft','queued','processing','completed','failed','cancelled')),
  output_path text,
  error_message text,
  provider_task_id text,
  progress integer not null default 0,
  provider_metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.media_assets (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  project_id uuid references public.projects(id) on delete set null,
  storage_path text not null,
  media_type text not null check (media_type in ('image','video','audio','other')),
  created_at timestamptz not null default now()
);

alter table public.profiles enable row level security;
alter table public.projects enable row level security;
alter table public.generation_jobs enable row level security;
alter table public.media_assets enable row level security;

-- RLS policies ensure each signed-in user can only access their own records.
create policy "Users can view own profile" on public.profiles
  for select to authenticated using ((select auth.uid()) = id);
create policy "Users can create own profile" on public.profiles
  for insert to authenticated with check ((select auth.uid()) = id);
create policy "Users can update own profile" on public.profiles
  for update to authenticated using ((select auth.uid()) = id) with check ((select auth.uid()) = id);
create policy "Users can manage own projects" on public.projects
  for all to authenticated using ((select auth.uid()) = user_id) with check ((select auth.uid()) = user_id);
create policy "Users can manage own generation jobs" on public.generation_jobs
  for all to authenticated using ((select auth.uid()) = user_id) with check ((select auth.uid()) = user_id);
create policy "Users can manage own media assets" on public.media_assets
  for all to authenticated using ((select auth.uid()) = user_id) with check ((select auth.uid()) = user_id);

-- Private Storage bucket: uploaded media is stored under <auth.uid()>/<file>.
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('video-studio-media', 'video-studio-media', false, 524288000,
  array['image/jpeg','image/png','image/webp','video/mp4','video/webm','audio/mpeg','audio/wav'])
on conflict (id) do nothing;

create policy "Users can view own studio media" on storage.objects
  for select to authenticated
  using (bucket_id = 'video-studio-media' and (storage.foldername(name))[1] = (select auth.uid())::text);
create policy "Users can upload own studio media" on storage.objects
  for insert to authenticated
  with check (bucket_id = 'video-studio-media' and (storage.foldername(name))[1] = (select auth.uid())::text);
create policy "Users can update own studio media" on storage.objects
  for update to authenticated
  using (bucket_id = 'video-studio-media' and (storage.foldername(name))[1] = (select auth.uid())::text)
  with check (bucket_id = 'video-studio-media' and (storage.foldername(name))[1] = (select auth.uid())::text);
create policy "Users can delete own studio media" on storage.objects
  for delete to authenticated
  using (bucket_id = 'video-studio-media' and (storage.foldername(name))[1] = (select auth.uid())::text);

create index if not exists generation_jobs_provider_status_created_idx
 on public.generation_jobs (provider,status,created_at desc);
