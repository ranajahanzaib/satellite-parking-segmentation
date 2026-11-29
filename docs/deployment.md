# Deployment

## Local development

Install with `make setup`, start `make api` in one terminal and `pnpm dev` in another. The development script uses Next.js Webpack. Local data, caches, checkpoints and metrics are ignored by Git.

There is no production Docker Compose deployment, job worker, authentication, hosted artifact service or static data publishing workflow yet. Do not expose this local API publicly as-is.
