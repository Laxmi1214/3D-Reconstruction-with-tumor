import 'dotenv/config';
import cors from 'cors';
import express from 'express';
import { authRouter } from './routes/auth.js';
import { casesRouter } from './routes/cases.js';
import { usersRouter } from './routes/users.js';

const app = express();
const port = Number(process.env.PORT) || 4000;
const corsOrigin = process.env.CORS_ORIGIN || 'http://localhost:5173';

app.use(
  cors({
    origin: corsOrigin.split(',').map((s) => s.trim()),
    credentials: true,
  }),
);
app.use(express.json({ limit: '2mb' }));

app.get('/api/health', (_req, res) => {
  res.json({
    status: 'ok',
    service: 'bone-viz-auth-server',
    phase: 'Phase D: Groq LLM Radiology Report Generator',
  });
});

app.use('/api/auth', authRouter);
app.use('/api/users', usersRouter);
app.use('/api/cases', casesRouter);

app.listen(port, () => {
  console.log(`Auth & RBAC server running at http://localhost:${port}`);
});
