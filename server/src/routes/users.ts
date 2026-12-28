import { asc, eq } from 'drizzle-orm';
import { Router, type Request, type Response } from 'express';
import { db } from '../db/index.js';
import { users, type UserRole } from '../db/schema.js';
import { requireAuth, requireRole } from '../middleware/auth.js';

export const usersRouter = Router();

/**
 * GET /api/users?role=patient|doctor|radiologist
 * Radiologist-only directory for assigning uploaded scans to a Patient / Doctor.
 */
usersRouter.get(
  '/',
  requireAuth,
  requireRole('radiologist'),
  async (req: Request, res: Response): Promise<void> => {
    const roleParam = typeof req.query.role === 'string' ? req.query.role.toLowerCase() : undefined;
    const allowed: UserRole[] = ['patient', 'doctor', 'radiologist'];

    if (roleParam && !allowed.includes(roleParam as UserRole)) {
      res.status(400).json({ error: "Invalid role filter. Use 'patient', 'doctor', or 'radiologist'." });
      return;
    }

    try {
      const rows = roleParam
        ? await db
            .select({ id: users.id, name: users.name, email: users.email, role: users.role })
            .from(users)
            .where(eq(users.role, roleParam as UserRole))
            .orderBy(asc(users.name))
        : await db
            .select({ id: users.id, name: users.name, email: users.email, role: users.role })
            .from(users)
            .orderBy(asc(users.role), asc(users.name));

      res.json({ users: rows });
    } catch (err) {
      console.error('List users error:', err);
      res.status(500).json({ error: 'Failed to load users.' });
    }
  },
);
