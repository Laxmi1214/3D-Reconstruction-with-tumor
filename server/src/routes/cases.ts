import { and, desc, eq, isNull, or } from 'drizzle-orm';
import { Router, type Request, type Response } from 'express';
import { z } from 'zod';
import { db } from '../db/index.js';
import {
  cases,
  doctorSuggestions,
  radiologistReports,
  users,
} from '../db/schema.js';
import { requireAuth, requireRole } from '../middleware/auth.js';
import {
  generateGroqRadiologyReport,
  type StructuredScanFindings,
} from '../services/groqReport.js';

export const casesRouter = Router();

const createCaseSchema = z.object({
  patientId: z.string().uuid('Please select a valid patient.'),
  assignedDoctorId: z.string().uuid().nullable().optional(),
  fileId: z.string().min(1),
  originalFilename: z.string().max(255).nullable().optional(),
  originalUrl: z.string().min(1),
  highlightedOverlayUrl: z.string().nullable().optional(),
  gradcamOverlayUrl: z.string().nullable().optional(),
  segmentedUrl: z.string().nullable().optional(),
  depthMapUrl: z.string().nullable().optional(),
  glbUrl: z.string().nullable().optional(),
  objUrl: z.string().nullable().optional(),
  classification: z.enum(['normal', 'abnormal']),
  abnormalityScore: z.number().min(0).max(1),
  highlightSource: z.string().nullable().optional(),
  lengthMm: z.number().nonnegative().nullable().optional(),
  widthMm: z.number().nonnegative().nullable().optional(),
  breadthEstMm: z.number().nonnegative().nullable().optional(),
  areaMm2: z.number().nonnegative().nullable().optional(),
});

const updateHighlightSchema = z.object({
  highlightedOverlayUrl: z.string().nullable().optional(),
  glbUrl: z.string().nullable().optional(),
  objUrl: z.string().nullable().optional(),
  highlightSource: z.string().nullable().optional(),
  lengthMm: z.number().nonnegative().nullable().optional(),
  widthMm: z.number().nonnegative().nullable().optional(),
  breadthEstMm: z.number().nonnegative().nullable().optional(),
  areaMm2: z.number().nonnegative().nullable().optional(),
});

const radiologistReportSchema = z.object({
  structuredFindingsJson: z.record(z.unknown()).nullable().optional(),
  llmNarrativeReport: z.string().max(10000).nullable().optional(),
  radiologistNotes: z.string().max(5000).nullable().optional(),
  status: z.enum(['draft', 'shared']).default('shared'),
});

const doctorSuggestionSchema = z.object({
  suggestionText: z
    .string()
    .trim()
    .min(3, 'Suggestion must be at least 3 characters.')
    .max(5000),
  recommendedNextSteps: z.string().trim().max(3000).nullable().optional(),
});

const generateReportSchema = z.object({
  radiologistNotes: z.string().trim().max(4000).nullable().optional(),
  autoSaveAs: z.enum(['draft', 'shared']).default('draft'),
});

function canViewCase(
  user: { id: string; role: string },
  caseRow: { patientId: string; radiologistId: string; assignedDoctorId: string | null },
): boolean {
  if (user.role === 'radiologist') return caseRow.radiologistId === user.id;
  if (user.role === 'doctor') {
    return caseRow.assignedDoctorId === null || caseRow.assignedDoctorId === user.id;
  }
  return caseRow.patientId === user.id;
}

/**
 * POST /api/cases
 * Radiologist-only: Save a completed AI/2.5D X-ray scan case for a Patient.
 */
casesRouter.post(
  '/',
  requireAuth,
  requireRole('radiologist'),
  async (req: Request, res: Response): Promise<void> => {
    const parsed = createCaseSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({
        error: parsed.error.issues[0]?.message ?? 'Invalid case payload.',
      });
      return;
    }

    const data = parsed.data;
    try {
      const [patient] = await db
        .select({ id: users.id, role: users.role })
        .from(users)
        .where(eq(users.id, data.patientId))
        .limit(1);

      if (!patient || patient.role !== 'patient') {
        res.status(400).json({ error: 'Selected patient account was not found.' });
        return;
      }

      if (data.assignedDoctorId) {
        const [doctor] = await db
          .select({ id: users.id, role: users.role })
          .from(users)
          .where(eq(users.id, data.assignedDoctorId))
          .limit(1);

        if (!doctor || doctor.role !== 'doctor') {
          res.status(400).json({ error: 'Selected doctor account was not found.' });
          return;
        }
      }

      const [created] = await db
        .insert(cases)
        .values({
          patientId: data.patientId,
          radiologistId: req.user!.id,
          assignedDoctorId: data.assignedDoctorId ?? null,
          fileId: data.fileId,
          originalFilename: data.originalFilename ?? null,
          originalUrl: data.originalUrl,
          highlightedOverlayUrl: data.highlightedOverlayUrl ?? null,
          gradcamOverlayUrl: data.gradcamOverlayUrl ?? null,
          segmentedUrl: data.segmentedUrl ?? null,
          depthMapUrl: data.depthMapUrl ?? null,
          glbUrl: data.glbUrl ?? null,
          objUrl: data.objUrl ?? null,
          classification: data.classification,
          abnormalityScore: data.abnormalityScore,
          highlightSource: data.highlightSource ?? null,
          lengthMm: data.lengthMm ?? null,
          widthMm: data.widthMm ?? null,
          breadthEstMm: data.breadthEstMm ?? null,
          areaMm2: data.areaMm2 ?? null,
        })
        .returning();

      res.status(201).json({ status: 'success', case: created });
    } catch (err) {
      console.error('Create case error:', err);
      res.status(500).json({ error: 'Failed to save scan case.' });
    }
  },
);

/**
 * GET /api/cases
 * Returns cases strictly filtered by the authenticated user's role.
 */
casesRouter.get('/', requireAuth, async (req: Request, res: Response): Promise<void> => {
  try {
    const user = req.user!;
    const whereClause =
      user.role === 'radiologist'
        ? eq(cases.radiologistId, user.id)
        : user.role === 'doctor'
          ? or(eq(cases.assignedDoctorId, user.id), isNull(cases.assignedDoctorId))
          : eq(cases.patientId, user.id);

    const rows = await db
      .select()
      .from(cases)
      .where(whereClause)
      .orderBy(desc(cases.createdAt));

    // Attach lightweight user name lookup map + report status
    const allUsers = await db
      .select({ id: users.id, name: users.name, email: users.email, role: users.role })
      .from(users);
    const userMap = new Map(allUsers.map((u) => [u.id, u]));

    const allReports = await db
      .select({ caseId: radiologistReports.caseId, status: radiologistReports.status })
      .from(radiologistReports);
    const reportMap = new Map(allReports.map((r) => [r.caseId, r.status]));

    const enriched = rows.map((row) => ({
      ...row,
      patient: userMap.get(row.patientId) ?? null,
      radiologist: userMap.get(row.radiologistId) ?? null,
      assignedDoctor: row.assignedDoctorId ? (userMap.get(row.assignedDoctorId) ?? null) : null,
      reportStatus: reportMap.get(row.id) ?? null,
    }));

    res.json({ cases: enriched });
  } catch (err) {
    console.error('List cases error:', err);
    res.status(500).json({ error: 'Failed to load cases.' });
  }
});

/**
 * GET /api/cases/:id
 * Returns full case detail, radiologist report, and doctor suggestions.
 */
casesRouter.get('/:id', requireAuth, async (req: Request, res: Response): Promise<void> => {
  const caseId = String(req.params.id);
  const idParsed = z.string().uuid().safeParse(caseId);
  if (!idParsed.success) {
    res.status(400).json({ error: 'Invalid case ID.' });
    return;
  }

  try {
    const [caseRow] = await db.select().from(cases).where(eq(cases.id, caseId)).limit(1);
    if (!caseRow) {
      res.status(404).json({ error: 'Case not found.' });
      return;
    }

    if (!canViewCase(req.user!, caseRow)) {
      res.status(403).json({ error: 'You do not have permission to view this case.' });
      return;
    }

    const [report] = await db
      .select()
      .from(radiologistReports)
      .where(eq(radiologistReports.caseId, caseId))
      .limit(1);

    const suggestions = await db
      .select()
      .from(doctorSuggestions)
      .where(eq(doctorSuggestions.caseId, caseId))
      .orderBy(desc(doctorSuggestions.createdAt));

    const allUsers = await db
      .select({ id: users.id, name: users.name, email: users.email, role: users.role })
      .from(users);
    const userMap = new Map(allUsers.map((u) => [u.id, u]));

    // Patients only see shared radiologist reports (hide drafts)
    const visibleReport =
      req.user!.role === 'patient' && report?.status !== 'shared' ? null : (report ?? null);

    res.json({
      case: {
        ...caseRow,
        patient: userMap.get(caseRow.patientId) ?? null,
        radiologist: userMap.get(caseRow.radiologistId) ?? null,
        assignedDoctor: caseRow.assignedDoctorId
          ? (userMap.get(caseRow.assignedDoctorId) ?? null)
          : null,
      },
      radiologistReport: visibleReport
        ? {
            ...visibleReport,
            radiologist: userMap.get(visibleReport.radiologistId) ?? null,
          }
        : null,
      doctorSuggestions: suggestions.map((s) => ({
        ...s,
        doctor: userMap.get(s.doctorId) ?? null,
      })),
    });
  } catch (err) {
    console.error('Get case error:', err);
    res.status(500).json({ error: 'Failed to load case details.' });
  }
});

/**
 * PATCH /api/cases/:id/highlight
 * Radiologist or Doctor only (Patients are strictly read-only).
 */
casesRouter.patch(
  '/:id/highlight',
  requireAuth,
  requireRole('radiologist', 'doctor'),
  async (req: Request, res: Response): Promise<void> => {
    const caseId = String(req.params.id);
    if (!z.string().uuid().safeParse(caseId).success) {
      res.status(400).json({ error: 'Invalid case ID.' });
      return;
    }

    const parsed = updateHighlightSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message ?? 'Invalid highlight data.' });
      return;
    }

    try {
      const [existing] = await db.select().from(cases).where(eq(cases.id, caseId)).limit(1);
      if (!existing) {
        res.status(404).json({ error: 'Case not found.' });
        return;
      }
      if (!canViewCase(req.user!, existing)) {
        res.status(403).json({ error: 'You do not have permission to update this case.' });
        return;
      }

      const d = parsed.data;
      const [updated] = await db
        .update(cases)
        .set({
          highlightedOverlayUrl: d.highlightedOverlayUrl ?? existing.highlightedOverlayUrl,
          glbUrl: d.glbUrl ?? existing.glbUrl,
          objUrl: d.objUrl ?? existing.objUrl,
          highlightSource: d.highlightSource ?? existing.highlightSource,
          lengthMm: d.lengthMm ?? existing.lengthMm,
          widthMm: d.widthMm ?? existing.widthMm,
          breadthEstMm: d.breadthEstMm ?? existing.breadthEstMm,
          areaMm2: d.areaMm2 ?? existing.areaMm2,
        })
        .where(eq(cases.id, caseId))
        .returning();

      res.json({ status: 'success', case: updated });
    } catch (err) {
      console.error('Update highlight error:', err);
      res.status(500).json({ error: 'Failed to update case highlight.' });
    }
  },
);

/**
 * POST /api/cases/:id/radiologist-report
 * Radiologist-only: Create or update the radiologist's findings & report.
 */
casesRouter.post(
  '/:id/radiologist-report',
  requireAuth,
  requireRole('radiologist'),
  async (req: Request, res: Response): Promise<void> => {
    const caseId = String(req.params.id);
    if (!z.string().uuid().safeParse(caseId).success) {
      res.status(400).json({ error: 'Invalid case ID.' });
      return;
    }

    const parsed = radiologistReportSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message ?? 'Invalid report data.' });
      return;
    }

    try {
      const [caseRow] = await db
        .select()
        .from(cases)
        .where(and(eq(cases.id, caseId), eq(cases.radiologistId, req.user!.id)))
        .limit(1);

      if (!caseRow) {
        res.status(404).json({ error: 'Case not found or not owned by this radiologist.' });
        return;
      }

      const [existing] = await db
        .select()
        .from(radiologistReports)
        .where(eq(radiologistReports.caseId, caseId))
        .limit(1);

      const d = parsed.data;
      if (existing) {
        const [updated] = await db
          .update(radiologistReports)
          .set({
            structuredFindingsJson: d.structuredFindingsJson ?? existing.structuredFindingsJson,
            llmNarrativeReport: d.llmNarrativeReport ?? existing.llmNarrativeReport,
            radiologistNotes: d.radiologistNotes ?? existing.radiologistNotes,
            status: d.status,
            updatedAt: new Date(),
          })
          .where(eq(radiologistReports.id, existing.id))
          .returning();
        res.json({ status: 'success', report: updated });
        return;
      }

      const [created] = await db
        .insert(radiologistReports)
        .values({
          caseId,
          radiologistId: req.user!.id,
          structuredFindingsJson: d.structuredFindingsJson ?? null,
          llmNarrativeReport: d.llmNarrativeReport ?? null,
          radiologistNotes: d.radiologistNotes ?? null,
          status: d.status,
        })
        .returning();

      res.status(201).json({ status: 'success', report: created });
    } catch (err) {
      console.error('Save radiologist report error:', err);
      res.status(500).json({ error: 'Failed to save radiologist report.' });
    }
  },
);

/**
 * POST /api/cases/:id/generate-report
 * Radiologist-only: Send structured scan findings to Groq LLM and save the
 * non-definitive natural-language draft report into radiologist_reports.
 */
casesRouter.post(
  '/:id/generate-report',
  requireAuth,
  requireRole('radiologist'),
  async (req: Request, res: Response): Promise<void> => {
    const caseId = String(req.params.id);
    if (!z.string().uuid().safeParse(caseId).success) {
      res.status(400).json({ error: 'Invalid case ID.' });
      return;
    }

    const parsed = generateReportSchema.safeParse(req.body ?? {});
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message ?? 'Invalid request payload.' });
      return;
    }

    try {
      const [caseRow] = await db
        .select()
        .from(cases)
        .where(and(eq(cases.id, caseId), eq(cases.radiologistId, req.user!.id)))
        .limit(1);

      if (!caseRow) {
        res.status(404).json({ error: 'Case not found or not owned by this radiologist.' });
        return;
      }

      const hasMeasurements =
        caseRow.lengthMm !== null &&
        caseRow.widthMm !== null &&
        caseRow.breadthEstMm !== null;

      const findings: StructuredScanFindings = {
        classification: caseRow.classification,
        abnormality_score: Number(caseRow.abnormalityScore.toFixed(4)),
        highlight_source: caseRow.highlightSource,
        highlighted_region_mm: hasMeasurements
          ? {
              length_mm: caseRow.lengthMm!,
              width_mm: caseRow.widthMm!,
              breadth_est_mm: caseRow.breadthEstMm!,
              area_mm2: caseRow.areaMm2,
            }
          : null,
        radiologist_notes: parsed.data.radiologistNotes ?? null,
        measurement_disclaimer:
          'Approximate mm estimated from a standard 180 mm hand reference (not DICOM-calibrated).',
      };

      const groqResult = await generateGroqRadiologyReport(findings);

      const [existing] = await db
        .select()
        .from(radiologistReports)
        .where(eq(radiologistReports.caseId, caseId))
        .limit(1);

      const reportPayload = {
        structuredFindingsJson: groqResult.structuredFindings as unknown as Record<string, unknown>,
        llmNarrativeReport: groqResult.narrativeReport,
        radiologistNotes: parsed.data.radiologistNotes ?? existing?.radiologistNotes ?? null,
        status: parsed.data.autoSaveAs,
        updatedAt: new Date(),
      };

      const [savedReport] = existing
        ? await db
            .update(radiologistReports)
            .set(reportPayload)
            .where(eq(radiologistReports.id, existing.id))
            .returning()
        : await db
            .insert(radiologistReports)
            .values({
              caseId,
              radiologistId: req.user!.id,
              structuredFindingsJson: reportPayload.structuredFindingsJson,
              llmNarrativeReport: reportPayload.llmNarrativeReport,
              radiologistNotes: reportPayload.radiologistNotes,
              status: reportPayload.status,
            })
            .returning();

      res.json({
        status: 'success',
        model: groqResult.model,
        structuredFindings: groqResult.structuredFindings,
        llmNarrativeReport: groqResult.narrativeReport,
        report: savedReport,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to generate Groq LLM report.';
      console.error('Generate report error:', err);
      const statusCode = msg.includes('GROQ_API_KEY') ? 503 : 500;
      res.status(statusCode).json({ error: msg });
    }
  },
);

/**
 * POST /api/cases/:id/doctor-suggestions
 * Doctor-only: Add suggested clinical recommendations (non-definitive wording).
 */
casesRouter.post(
  '/:id/doctor-suggestions',
  requireAuth,
  requireRole('doctor'),
  async (req: Request, res: Response): Promise<void> => {
    const caseId = String(req.params.id);
    if (!z.string().uuid().safeParse(caseId).success) {
      res.status(400).json({ error: 'Invalid case ID.' });
      return;
    }

    const parsed = doctorSuggestionSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message ?? 'Invalid suggestion data.' });
      return;
    }

    try {
      const [caseRow] = await db.select().from(cases).where(eq(cases.id, caseId)).limit(1);
      if (!caseRow) {
        res.status(404).json({ error: 'Case not found.' });
        return;
      }
      if (!canViewCase(req.user!, caseRow)) {
        res.status(403).json({ error: 'This case is not assigned to you.' });
        return;
      }

      const [created] = await db
        .insert(doctorSuggestions)
        .values({
          caseId,
          doctorId: req.user!.id,
          suggestionText: parsed.data.suggestionText,
          recommendedNextSteps: parsed.data.recommendedNextSteps ?? null,
        })
        .returning();

      res.status(201).json({
        status: 'success',
        suggestion: {
          ...created,
          doctor: {
            id: req.user!.id,
            name: req.user!.name,
            email: req.user!.email,
            role: req.user!.role,
          },
        },
      });
    } catch (err) {
      console.error('Create doctor suggestion error:', err);
      res.status(500).json({ error: 'Failed to save doctor suggestion.' });
    }
  },
);
