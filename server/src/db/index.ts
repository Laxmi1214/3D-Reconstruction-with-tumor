import 'dotenv/config';
import { drizzle } from 'drizzle-orm/postgres-js';
import postgres from 'postgres';
import * as schema from './schema.js';

const databaseUrl = process.env.DATABASE_URL;
if (!databaseUrl) {
  throw new Error(
    'DATABASE_URL is missing. Copy server/.env.example to server/.env and add your Supabase Postgres connection string.',
  );
}

// prepare: false ensures compatibility with Supabase transaction/session poolers
export const queryClient = postgres(databaseUrl, {
  prepare: false,
  ssl: 'require',
});

export const db = drizzle(queryClient, { schema });
