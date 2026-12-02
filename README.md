

## Auto Edit workspace

The `/editor` route provides a local editing workspace for adding video clips, arranging scene order, selecting trim points, choosing a transition, previewing a manual caption overlay, and adding a local audio track. The edit-plan action summarizes the selected settings.

**Rendering is not active yet.** The Export control remains disabled until a trusted server-side rendering worker (for example, a dedicated FFmpeg worker) is deployed and connected. Supabase Edge Functions can create and track render jobs, but long-running video encoding should run in a worker rather than in the browser or a short-lived Edge Function. The current editor keeps selected media in browser memory only; it does not upload files or persist projects to Supabase.
