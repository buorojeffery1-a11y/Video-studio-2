-- Personal AI video provider support. Safe for existing deployments.
alter table public.generation_jobs
 add column if not exists provider_task_id text,
 add column if not exists progress integer not null default 0,
 add column if not exists provider_metadata jsonb not null default '{}'::jsonb;
create index if not exists generation_jobs_provider_status_created_idx
 on public.generation_jobs (provider,status,created_at desc);
