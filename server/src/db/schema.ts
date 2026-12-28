import {
  doublePrecision,
  jsonb,
  pgEnum,
  pgTable,
  text,
  timestamp,
  uuid,
} from 'drizzle-orm/pg-core';

// Role-based access control enum
export const userRoleEnum = pgEnum('user_role', [
  'radiologist',
  'doctor',
  'patient',
]);

// Radiologist report lifecycle enum
export const reportStatusEnum = pgEnum('report_status', [
  'draft',
  'shared',
]);

/**
 * Users table (Radiologists, Doctors, Patients)
 */
export const users = pgTable('users', {
  id: uuid('id').defaultRandom().primaryKey(),
  name: text('name').notNull(),
  email: text('email').notNull().unique(),
  passwordHash: text('password_hash').notNull(),
  role: userRoleEnum('role').notNull(),
  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
});

/**
 * Uploaded X-ray scan cases linked to Patient, Radiologist, and optional Doctor.
 * Stores artifact URLs returned by the Python FastAPI AI/2.5D backend.
 */
export const cases = pgTable('cases', {
  id: uuid('id').defaultRandom().primaryKey(),
  patientId: uuid('patient_id')
    .notNull()
    .references(() => users.id, { onDelete: 'cascade' }),
  radiologistId: uuid('radiologist_id')
    .notNull()
    .references(() => users.id, { onDelete: 'cascade' }),
  assignedDoctorId: uuid('assigned_doctor_id').references(() => users.id, {
    onDelete: 'set null',
  }),

  // Reference to FastAPI file-based artifacts
  fileId: text('file_id').notNull(),
  originalFilename: text('original_filename'),

  // 2D & 3D artifact URLs (relative to FastAPI backend)
  originalUrl: text('original_url').notNull(),
  highlightedOverlayUrl: text('highlighted_overlay_url'),
  gradcamOverlayUrl: text('gradcam_overlay_url'),
  segmentedUrl: text('segmented_url'),
  depthMapUrl: text('depth_map_url'),
  glbUrl: text('glb_url'),
  objUrl: text('obj_url'),

  // AI classification metadata
  classification: text('classification').notNull(), // 'normal' | 'abnormal'
  abnormalityScore: doublePrecision('abnormality_score').notNull(),

  // Highlighted region metadata (approx. mm estimates, NOT DICOM-calibrated)
  highlightSource: text('highlight_source'), // 'auto_attention_proposal' | 'manual_user_selection'
  lengthMm: doublePrecision('length_mm'),
  widthMm: doublePrecision('width_mm'),
  breadthEstMm: doublePrecision('breadth_est_mm'),
  areaMm2: doublePrecision('area_mm2'),

  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
});

/**
 * Radiologist findings + Groq LLM-generated natural-language draft report.
 * Always framed as suggested/recommended observations (never 100% diagnosis).
 */
export const radiologistReports = pgTable('radiologist_reports', {
  id: uuid('id').defaultRandom().primaryKey(),
  caseId: uuid('case_id')
    .notNull()
    .unique()
    .references(() => cases.id, { onDelete: 'cascade' }),
  radiologistId: uuid('radiologist_id')
    .notNull()
    .references(() => users.id, { onDelete: 'cascade' }),

  structuredFindingsJson: jsonb('structured_findings_json'),
  llmNarrativeReport: text('llm_narrative_report'),
  radiologistNotes: text('radiologist_notes'),
  status: reportStatusEnum('status').default('draft').notNull(),

  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
  updatedAt: timestamp('updated_at', { withTimezone: true }).defaultNow().notNull(),
});

/**
 * Doctor's suggested observations and recommended next steps.
 * Multiple suggestions per case are allowed (or updated by assigned doctor).
 */
export const doctorSuggestions = pgTable('doctor_suggestions', {
  id: uuid('id').defaultRandom().primaryKey(),
  caseId: uuid('case_id')
    .notNull()
    .references(() => cases.id, { onDelete: 'cascade' }),
  doctorId: uuid('doctor_id')
    .notNull()
    .references(() => users.id, { onDelete: 'cascade' }),

  suggestionText: text('suggestion_text').notNull(),
  recommendedNextSteps: text('recommended_next_steps'),

  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
  updatedAt: timestamp('updated_at', { withTimezone: true }).defaultNow().notNull(),
});

export type UserRole = (typeof userRoleEnum.enumValues)[number];
export type User = typeof users.$inferSelect;
export type NewUser = typeof users.$inferInsert;
export type CaseRecord = typeof cases.$inferSelect;
export type RadiologistReport = typeof radiologistReports.$inferSelect;
export type DoctorSuggestion = typeof doctorSuggestions.$inferSelect;
